"""Robustness checks for the lane-coverage estimate (2 m lane).

1. Overlap: re-estimate only where coverage could plausibly have gone either way.
2. Pressure: drop the carrier/receiver pressure features from the controls.
3. Placebo: outcome is whether the receiver was targeted in their previous
   passing option (earlier possession, <= 15 s before). Coverage now cannot cause
   that, so a non-zero adjusted effect signals residual confounding.

Usage: python scripts/checks.py   (after scripts/estimate.py has built the cache)
"""

import pandas as pd

from acup.causal import COVARIATES, aipw, design_matrix

RADIUS = 2.0
PLACEBO_WINDOW_FRAMES = 150  # 15 s at 10 fps


ROWS: list[dict] = []


def report(label: str, outcome: str, result: dict) -> None:
    keys = ("ate", "se", "ci_low", "ci_high", "naive", "n", "overlap_share")
    row = {"check": label, "outcome": outcome, **{k: float(result[k]) for k in keys}}
    ROWS.append(row)
    print({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}, flush=True)


def estimate(table: pd.DataFrame, outcome: str, covariates=COVARIATES) -> dict:
    treated = table["nearest_lane_distance"].lt(RADIUS).to_numpy()
    return aipw(design_matrix(table, covariates), treated,
                table[outcome].to_numpy(), table["match_id"].to_numpy())


def with_placebo_outcome(table: pd.DataFrame) -> pd.DataFrame:
    ordered = table.sort_values(["match_id", "frame_start"])
    previous = ordered.groupby(["match_id", "player_id"])[
        ["targeted", "frame_start", "possession_key"]].shift(1)
    ordered["previous_targeted"] = previous["targeted"]
    keep = (previous["possession_key"].notna()
            & (previous["possession_key"] != ordered["possession_key"])
            & (ordered["frame_start"] - previous["frame_start"] <= PLACEBO_WINDOW_FRAMES))
    placebo = ordered[keep.to_numpy()].copy()  # event_id repeats across matches
    placebo["previous_targeted"] = placebo["previous_targeted"].astype(int)
    return placebo


def main() -> None:
    table = pd.read_parquet("outputs/options.parquet")
    table = table[~table["fully_extrapolated"].astype(bool)]

    # 1. Overlap: propensity from the full-sample fit, then re-estimate on the overlap region.
    propensity = estimate(table, "targeted")["propensity"]
    overlap = table[(propensity > 0.05) & (propensity < 0.95)]
    for outcome in ("targeted", "received"):
        report("overlap region only", outcome, estimate(overlap, outcome))

    # 2. Without pressure features.
    no_pressure = [c for c in COVARIATES if c not in ("nearest_to_carrier", "nearest_to_receiver")]
    for outcome in ("targeted", "received"):
        report("no pressure controls", outcome, estimate(table, outcome, no_pressure))

    # 3. Placebo outcome.
    placebo = with_placebo_outcome(table)
    report("placebo: previous option targeted", "previous_targeted",
           estimate(placebo, "previous_targeted"))
    pd.DataFrame(ROWS).to_csv("outputs/checks.csv", index=False)


if __name__ == "__main__":
    main()
