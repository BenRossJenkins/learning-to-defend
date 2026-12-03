"""Estimate the effect of passing-lane coverage on passing outcomes.

Usage: python scripts/estimate.py   (set SKILLCORNER_DATA to the opendata `data` dir)
"""

from pathlib import Path

import pandas as pd

from acup.causal import aipw, build_option_table, design_matrix

CACHE = Path("outputs/options.parquet")


def load_table() -> pd.DataFrame:
    if CACHE.exists():
        return pd.read_parquet(CACHE)
    CACHE.parent.mkdir(exist_ok=True)
    table = build_option_table()
    table.to_parquet(CACHE)
    return table


def run(table: pd.DataFrame, label: str, radius: float = 2.0) -> list[dict]:
    treated = table["nearest_lane_distance"].lt(radius).to_numpy()
    X = design_matrix(table)
    rows = []
    for outcome in ("targeted", "received"):
        result = aipw(X, treated, table[outcome].to_numpy(), table["match_id"].to_numpy())
        result.pop("propensity")
        row = {"sample": label, "radius": radius, "outcome": outcome, **result}
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
        rows.append(row)
    return rows


def main() -> None:
    table = load_table()
    table = table[~table["fully_extrapolated"].astype(bool)]
    final_third = table[table["x_start"] > table["x_start"].max() / 3]
    detected = table[table["lane_defender_detected"].astype("boolean").fillna(True).to_numpy(bool)]

    rows = run(table, "all")
    rows += run(final_third, "receiver in final third")
    rows += run(detected, "lane defender detected")
    for radius in (1.0, 3.0):
        rows += run(table, "all", radius)

    results = pd.DataFrame(rows)
    results.to_csv("outputs/estimates.csv", index=False)
    pd.set_option("display.width", 200)
    print(results.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
