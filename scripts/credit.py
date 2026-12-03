"""Per-defender lane-denial credit.

For every covered option inside the overlap region, the cross-fitted outcome
models give the probability the option is targeted / received with and without
lane coverage. The difference is split equally among the defenders inside the
lane. The models exclude the pressure features: removing a defender from the lane
while holding "distance to nearest defender" fixed is not a coherent counterfactual.

Intervals resample each player's own matches; they capture match-to-match
variation, not uncertainty in the fitted models.

Usage: python scripts/credit.py   (after scripts/estimate.py has built the cache)
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from acup.causal import COVARIATES, aipw, design_matrix
from acup.data import data_root, load_match, match_ids
from acup.geometry import defender_features

RADIUS = 2.0
LANE_SPAN = (0.1, 0.9)  # must match build_option_table's default
FRAME_OFFSET = -5       # must match build_option_table's default
PREDICTIONS = Path("outputs/predictions.parquet")
LANE_DEFENDERS = Path("outputs/lane_defenders.parquet")
NO_PRESSURE = [c for c in COVARIATES if c not in ("nearest_to_carrier", "nearest_to_receiver")]
MIN_DEFENDING_MINUTES = 60
N_BOOT = 1000


def predictions() -> pd.DataFrame:
    if PREDICTIONS.exists():
        return pd.read_parquet(PREDICTIONS)

    table = pd.read_parquet("outputs/options.parquet").reset_index()
    table = table[~table["fully_extrapolated"].astype(bool)].reset_index(drop=True)
    treated = table["nearest_lane_distance"].lt(RADIUS).to_numpy()
    groups = table["match_id"].to_numpy()

    table["covered"] = treated
    table["e_main"] = aipw(design_matrix(table), treated, table["targeted"].to_numpy(), groups)["propensity"]
    for outcome in ("targeted", "received"):
        fit = aipw(design_matrix(table, NO_PRESSURE), treated, table[outcome].to_numpy(), groups)
        table["e"] = fit["propensity"]
        table[f"mu0_{outcome}"], table[f"mu1_{outcome}"] = fit["mu0"], fit["mu1"]
        print(f"fitted {outcome}", flush=True)

    table.to_parquet(PREDICTIONS)
    return table


def lane_defenders() -> pd.DataFrame:
    """Every defender inside each option's lane, with an equal share of its credit."""
    if LANE_DEFENDERS.exists():
        return pd.read_parquet(LANE_DEFENDERS)

    frames = []
    for match_id in match_ids():
        geometry = defender_features(load_match(match_id), match_id, frame_offset=FRAME_OFFSET)
        inside = geometry["lane_t"].between(*LANE_SPAN) & geometry["lane_distance"].lt(RADIUS)
        frames.append(geometry.loc[inside, ["match_id", "event_id", "defender_id"]])

    lanes = pd.concat(frames, ignore_index=True)
    lanes["share"] = 1.0 / lanes.groupby(["match_id", "event_id"])["defender_id"].transform("size")
    lanes.to_parquet(LANE_DEFENDERS)
    return lanes


def player_matches() -> pd.DataFrame:
    """One row per (player, match) with defending minutes and starting role."""
    rows = []
    for path in sorted(data_root().glob("matches/*/*_match.json")):
        raw = json.loads(path.read_text())
        teams = {raw["home_team"]["id"]: raw["home_team"]["short_name"],
                 raw["away_team"]["id"]: raw["away_team"]["short_name"]}
        for p in raw["players"]:
            playing = (p.get("playing_time") or {}).get("total") or {}
            rows.append({
                "defender_id": p["id"], "match_id": raw["id"],
                "name": p.get("short_name") or p["last_name"], "team": teams[p["team_id"]],
                "position": (p.get("player_role") or {}).get("acronym"),
                "minutes_otip": playing.get("minutes_otip") or 0.0,
            })
    return pd.DataFrame(rows)


def usual_position(positions: pd.Series) -> str:
    started = positions[positions.ne("SUB") & positions.notna()]
    return started.mode().iloc[0] if not started.empty else "SUB"


def bootstrap_rate(credit: np.ndarray, minutes: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """Percentile interval for 10 * sum(credit) / sum(minutes), resampling matches."""
    draws = rng.integers(0, len(credit), size=(N_BOOT, len(credit)))
    rates = 10 * credit[draws].sum(axis=1) / np.maximum(minutes[draws].sum(axis=1), 1e-9)
    return tuple(np.percentile(rates, [5, 95]))


def main() -> None:
    table = predictions()
    credited = table[table["covered"] & table["e"].between(0.05, 0.95)].copy()
    credited["completions_denied"] = credited["mu0_received"] - credited["mu1_received"]
    credited["passes_denied"] = credited["mu0_targeted"] - credited["mu1_targeted"]

    shares = credited[["match_id", "event_id", "completions_denied", "passes_denied"]].merge(
        lane_defenders(), on=["match_id", "event_id"])
    for column in ("completions_denied", "passes_denied"):
        shares[column] *= shares["share"]

    players = player_matches()
    per_match = (shares.groupby(["defender_id", "match_id"])
                 .agg(lanes=("share", "sum"), completions_denied=("completions_denied", "sum"),
                      passes_denied=("passes_denied", "sum"))
                 .reset_index()
                 .merge(players[["defender_id", "match_id", "minutes_otip"]],
                        on=["defender_id", "match_id"], how="right")
                 .fillna({"lanes": 0.0, "completions_denied": 0.0, "passes_denied": 0.0}))

    info = players.groupby("defender_id").agg(
        name=("name", "first"), team=("team", "first"), position=("position", usual_position))
    totals = per_match.groupby("defender_id").agg(
        matches=("match_id", "size"), minutes_otip=("minutes_otip", "sum"),
        lanes=("lanes", "sum"), completions_denied=("completions_denied", "sum"),
        passes_denied=("passes_denied", "sum")).join(info)
    totals = totals[totals["minutes_otip"] >= MIN_DEFENDING_MINUTES]

    totals["lanes_per10"] = 10 * totals["lanes"] / totals["minutes_otip"]
    totals["denied_per10"] = 10 * totals["completions_denied"] / totals["minutes_otip"]
    totals["denied_per_lane"] = totals["completions_denied"] / totals["lanes"]

    rng = np.random.default_rng(0)
    intervals = {
        pid: bootstrap_rate(g["completions_denied"].to_numpy(), g["minutes_otip"].to_numpy(), rng)
        for pid, g in per_match[per_match["defender_id"].isin(totals.index)].groupby("defender_id")
    }
    totals["denied_per10_lo"] = [intervals[p][0] for p in totals.index]
    totals["denied_per10_hi"] = [intervals[p][1] for p in totals.index]

    # Split-half stability: alternate matches (by match id) for players with >= 4 matches.
    ordered = per_match.sort_values(["defender_id", "match_id"])
    ordered["half"] = ordered.groupby("defender_id").cumcount() % 2
    halves = ordered[ordered["defender_id"].isin(totals.index[totals["matches"] >= 4])]
    halves = halves.groupby(["defender_id", "half"])[["completions_denied", "minutes_otip", "lanes"]].sum()
    halves["rate"] = 10 * halves["completions_denied"] / halves["minutes_otip"]
    halves["per_lane"] = halves["completions_denied"] / halves["lanes"]
    split = halves.unstack("half")

    pd.set_option("display.width", 220)
    columns = ["name", "team", "position", "matches", "minutes_otip", "lanes_per10",
               "denied_per_lane", "denied_per10", "denied_per10_lo", "denied_per10_hi"]
    print(f"{len(credited)} credited options, {len(totals)} defenders >= {MIN_DEFENDING_MINUTES} defending minutes\n")
    print("Top 15 by completions denied per 10 defending minutes (90% match-bootstrap interval):")
    print(totals.sort_values("denied_per10", ascending=False)[columns].head(15).round(3).to_string())
    print("\nTop 10 by completions denied per lane covered (>= 50 lanes):")
    print(totals[totals["lanes"] >= 50].sort_values("denied_per_lane", ascending=False)[columns]
          .head(10).round(3).to_string())
    print("\nMedian by usual position:")
    print(totals.groupby("position")[["lanes_per10", "denied_per_lane", "denied_per10"]].median()
          .round(3).sort_values("denied_per10", ascending=False).to_string())
    print(f"\nSplit-half stability ({len(split)} players with >= 4 matches), Spearman rho:")
    for metric in ("rate", "per_lane"):
        rho = split[(metric, 0)].corr(split[(metric, 1)], method="spearman")
        print(f"  {metric}: {rho:.2f}")


if __name__ == "__main__":
    main()
