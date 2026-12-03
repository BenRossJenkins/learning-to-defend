"""Player credit from the reactive simulator: one-player counterfactuals, cross-fitted.

At each held-out moment, for each of the 5 defenders nearest the ball:
  A  everyone makes their real move
  B  only this defender makes the imitation (average A-League defender) move
  C  only this defender makes MAPPO's move
with identical random draws for the pass model in every arm.
  value added = danger(B) - danger(A)   better than an average defender in his place
  regret      = danger(A) - danger(C)   danger the learned advice says he could have prevented
Danger is P(dangerous pass within 3 s) in percentage points, summed over the horizon.
Each match is scored by the fold whose models never saw it.

Requires scripts/pass_model.py --fold K and scripts/train_reactive.py --fold K for K = 0..4.

Usage: python scripts/player_credit.py [--bc-weight 0.3]
"""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).parent))
from credit import player_matches, usual_position  # noqa: E402
from train_reactive import CACHE, pass_model_path, split  # noqa: E402

from acup import history  # noqa: E402
from acup.reactive import AGENTS, ReactiveEnv, ReactiveEpisodes  # noqa: E402
from acup.seqpolicy import CausalPolicy  # noqa: E402
from acup.sim import DT, ProbaModel, load_match_arrays, split_teams  # noqa: E402

HORIZONS = {"0.5 s": 1, "2 s": 4}
MIN_MINUTES = 60
SEED = 7


def defender_ids(eps: ReactiveEpisodes, match_of: np.ndarray) -> np.ndarray:
    """(E, AGENTS) player ids of the controlled defenders, recovered from tracking."""
    out = np.zeros((len(eps), AGENTS), dtype=np.int64)
    for match_id in np.unique(match_of):
        m = load_match_arrays(match_id)
        for i in np.flatnonzero(match_of == match_id):
            team = int(eps.phase_key[i].split("_")[0])
            _, dfn = split_teams(m, int(eps.start_f[i]), team)
            out[i] = m.player_ids[dfn][eps.ctrl_def[i]]
    return out


def danger_sum(env: ReactiveEnv, steps: int, slot: int | None = None, policy: CausalPolicy | None = None) -> np.ndarray:
    """Danger (pts, summed over steps) with every defender's real move except ``slot``, which follows ``policy``."""
    env.reset(np.arange(len(env.all)))
    env.rng = np.random.default_rng(SEED)                       # common random numbers across arms
    rows = np.arange(len(env.all))[:, None]
    total = np.zeros(len(env.all))
    for _ in range(steps):
        j = env.cur
        action = ((env.ep.dfn[:, j + 1] - env.ep.dfn[:, j]) / DT)[rows, env.ep.ctrl_def]
        if policy is not None:
            obs, act = env.defender_windows()
            o, a = torch.from_numpy(obs).to(env.device), torch.from_numpy(act).to(env.device)
            with torch.no_grad():
                pred = torch.cat([policy.mean_last(o[i:i + 8192], a[i:i + 8192]) for i in range(0, len(o), 8192)])
            action[:, slot] = pred.cpu().numpy().reshape(len(env.all), AGENTS, 2)[:, slot]
        total -= env.step(action)
    return total


def fold_credit(k: int, bc_weight: float, cache: dict, device) -> pd.DataFrame:
    train_ids, held = split(k)
    eps = ReactiveEpisodes.concat([cache[m]["episodes"] for m in held])
    match_of = np.concatenate([np.full(len(cache[m]["episodes"]), m) for m in held])

    raw = {key: np.concatenate([cache[m]["danger_raw"][key] for m in train_ids]) for key in cache[train_ids[0]]["danger_raw"]}
    D = history.build(raw)
    danger = ProbaModel(HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=100,
                                                       l2_regularization=1.0, random_state=0)
                        .fit(np.column_stack([D["snap"], D["hist"]]), D["label"]))
    state = torch.load(Path("outputs") / f"reactive_fold{k}_bc{bc_weight:g}" / "models.pt")
    nets = {}
    for key in ("actor", "def", "att"):
        nets[key] = CausalPolicy().to(device)
        nets[key].load_state_dict(state[key]); nets[key].eval()
    env = ReactiveEnv(eps, danger, history.history_features, nets["att"], device,
                      pickle.loads(pass_model_path(k).read_bytes()))
    ids = defender_ids(eps, match_of)

    rows = []
    for horizon, steps in HORIZONS.items():
        real = danger_sum(env, steps)
        for slot in range(AGENTS):
            imitation = danger_sum(env, steps, slot, nets["def"])
            mappo = danger_sum(env, steps, slot, nets["actor"])
            rows.append(pd.DataFrame({"fold": k, "horizon": horizon, "match_id": match_of, "player_id": ids[:, slot],
                                      "value_added": imitation - real, "regret": real - mappo}))
        print(f"fold {k} {horizon}: done", flush=True)
    return pd.concat(rows, ignore_index=True)


def lane_credit() -> pd.Series:
    """Causal lane-coverage credit from the first analysis: completions denied per 10 defending minutes."""
    pred = pd.read_parquet("outputs/predictions.parquet")
    credited = pred[pred["covered"] & pred["e"].between(0.05, 0.95)].copy()
    credited["denied"] = credited["mu0_received"] - credited["mu1_received"]
    lanes = pd.read_parquet("outputs/lane_defenders.parquet")
    shares = credited[["match_id", "event_id", "denied"]].merge(lanes, on=["match_id", "event_id"])
    return (shares["denied"] * shares["share"]).groupby(shares["defender_id"]).sum()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bc-weight", type=float, default=0.3)
    args = parser.parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cache = pickle.loads(CACHE.read_bytes())
    moments = pd.concat([fold_credit(k, args.bc_weight, cache, device) for k in range(5)], ignore_index=True)
    moments.to_parquet("outputs/player_credit_moments.parquet")

    players = player_matches()
    info = players.groupby("defender_id").agg(name=("name", "first"), team=("team", "first"),
                                              position=("position", usual_position))
    minutes = players.set_index(["defender_id", "match_id"])["minutes_otip"]
    lane = lane_credit()
    rng = np.random.default_rng(0)
    pd.set_option("display.width", 220)

    for horizon in HORIZONS:
        h = moments[moments["horizon"] == horizon]
        per_match = (h.groupby(["player_id", "match_id"])[["value_added", "regret"]].sum()
                     .join(h.groupby(["player_id", "match_id"]).size().rename("moments")))
        per_match["minutes_otip"] = [minutes.get(idx, np.nan) for idx in per_match.index]
        per_match = per_match.dropna(subset=["minutes_otip"]).reset_index()

        totals = per_match.groupby("player_id").agg(matches=("match_id", "size"), minutes=("minutes_otip", "sum"),
                                                     moments=("moments", "sum"), value_added=("value_added", "sum"),
                                                     regret=("regret", "sum")).join(info)
        totals = totals[totals["minutes"] >= MIN_MINUTES]
        totals["value_added_per10"] = 10 * totals["value_added"] / totals["minutes"]
        totals["regret_per10"] = 10 * totals["regret"] / totals["minutes"]
        ci = {}
        for pid, g in per_match[per_match["player_id"].isin(totals.index)].groupby("player_id"):
            draws = rng.integers(0, len(g), size=(1000, len(g)))
            rates = 10 * g["value_added"].to_numpy()[draws].sum(1) / g["minutes_otip"].to_numpy()[draws].sum(1)
            ci[pid] = np.percentile(rates, [5, 95])
        totals["va_lo"] = [ci[p][0] for p in totals.index]
        totals["va_hi"] = [ci[p][1] for p in totals.index]

        print(f"\n=== Horizon {horizon}: {len(totals)} defenders with >= {MIN_MINUTES} defending minutes ===")
        cols = ["name", "team", "position", "matches", "minutes", "value_added_per10", "va_lo", "va_hi", "regret_per10"]
        print("Top 10 by positioning value added (pts of dangerous-pass probability per 10 defending minutes, 90% CI):")
        print(totals.sort_values("value_added_per10", ascending=False)[cols].head(10).round(2).to_string())
        print("Bottom 5:")
        print(totals.sort_values("value_added_per10")[cols].head(5).round(2).to_string())
        print("Median by position:")
        print(totals.groupby("position")[["value_added_per10", "regret_per10"]].median().round(2)
              .sort_values("value_added_per10", ascending=False).to_string())

        ordered = per_match.sort_values(["player_id", "match_id"])
        ordered["half"] = ordered.groupby("player_id").cumcount() % 2
        many = totals.index[totals["matches"] >= 4]
        halves = ordered[ordered["player_id"].isin(many)].groupby(["player_id", "half"])[
            ["value_added", "minutes_otip"]].sum()
        rate = (10 * halves["value_added"] / halves["minutes_otip"]).unstack()
        print(f"Split-half stability ({len(rate)} players, >= 4 matches): "
              f"Spearman {rate[0].corr(rate[1], method='spearman'):.2f}")
        lane_rate = (10 * lane.reindex(totals.index) / totals["minutes"]).dropna()
        print(f"Agreement with causal lane-coverage credit ({len(lane_rate)} players): Spearman "
              f"{totals.loc[lane_rate.index, 'value_added_per10'].corr(lane_rate, method='spearman'):.2f}")
        totals.to_csv(f"outputs/player_credit_{horizon.replace(' ', '').replace('.', 'p')}.csv")


if __name__ == "__main__":
    main()
