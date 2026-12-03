"""Do defender positions help predict a shot within 10 s?

Builds frame-level shot labels on the 16 training matches (the 4 evaluation
matches are untouched) and compares feature sets with match-grouped CV.

Usage: python scripts/experiments/danger_check.py [shot_10s|danger_pass_3s]
"""

import sys
from functools import partial
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from acup.data import match_ids
from acup.sim import BALL_ONLY, FEATURES, danger_training_set, load_match_arrays

EVAL_MATCHES = (1925299, 1996435, 2007721, 2011166)
ATTACK = ["att_ahead", "att_free_ahead", "att_free_final_third", "att_in_box", "top_att_x"]
SETS = {"ball only": BALL_ONLY, "ball + attackers": BALL_ONLY + ATTACK, "all (+ defenders)": FEATURES}


def one_match(match_id: int, outcome: str) -> pd.DataFrame:
    frame = danger_training_set(load_match_arrays(match_id), outcome)
    frame["match_id"] = match_id
    return frame


def main() -> None:
    outcome = sys.argv[1] if len(sys.argv) > 1 else "shot_10s"
    with Pool(8) as pool:
        data = pd.concat(pool.map(partial(one_match, outcome=outcome),
                                  [m for m in match_ids() if m not in EVAL_MATCHES]), ignore_index=True)
    y = data["label"].to_numpy()
    print(f"{len(data)} labelled frames from {data['match_id'].nunique()} matches, {outcome} rate {y.mean():.3f}")
    base = log_loss(y, np.full(len(y), y.mean()))
    for name, cols in SETS.items():
        pred = np.zeros(len(data))
        for a, b in GroupKFold(4).split(data, groups=data["match_id"]):
            clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=100,
                                                 l2_regularization=1.0, random_state=0)
            pred[b] = clf.fit(data.iloc[a][cols].to_numpy(), y[a]).predict_proba(data.iloc[b][cols].to_numpy())[:, 1]
        ll = log_loss(y, pred)
        print(f"  {name:20s} AUC {roc_auc_score(y, pred):.3f}   log-loss {ll:.4f}   "
              f"(skill vs base rate {1 - ll / base:.3f})")


if __name__ == "__main__":
    main()
