"""Does SkillCorner's possession EPV depend on defender positions?

Fits the EPV surrogate on all 20 matches with match-grouped cross-validation and
compares feature sets: ball only, ball + attackers, and everything (+ defenders).

Usage: python scripts/experiments/epv_check.py
"""

from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from acup.data import match_ids
from acup.sim import BALL_ONLY, FEATURES, epv_training_set, load_match_arrays

ATTACK = ["att_ahead", "att_free_ahead", "att_free_final_third", "att_in_box", "top_att_x"]
SETS = {
    "ball only": BALL_ONLY,
    "ball + attackers": BALL_ONLY + ATTACK,
    "all (+ defenders)": FEATURES,
}


def one_match(match_id: int) -> pd.DataFrame:
    frame = epv_training_set(load_match_arrays(match_id))
    frame["match_id"] = match_id
    return frame


def main() -> None:
    with Pool(6) as pool:
        data = pd.concat(pool.map(one_match, match_ids()), ignore_index=True)
    y = data["epv"].to_numpy()
    print(f"{len(data)} labelled states from {data['match_id'].nunique()} matches, mean EPV {y.mean():.4f}")

    for name, cols in SETS.items():
        pred = np.zeros(len(data))
        for a, b in GroupKFold(5).split(data, groups=data["match_id"]):
            model = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, min_samples_leaf=40,
                                                  l2_regularization=1.0, random_state=0)
            model.fit(data.iloc[a][cols].to_numpy(), y[a])
            pred[b] = model.predict(data.iloc[b][cols].to_numpy())
        r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        final_third = data["ball_x"].to_numpy() > data["ball_x"].max() / 3
        r2_ft = 1 - ((y[final_third] - pred[final_third]) ** 2).sum() / (
            (y[final_third] - y[final_third].mean()) ** 2).sum()
        print(f"  {name:20s} match-grouped CV R^2 {r2:.3f}   (final third only: {r2_ft:.3f})")


if __name__ == "__main__":
    main()
