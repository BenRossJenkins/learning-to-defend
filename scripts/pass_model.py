"""Train and check the pass model (receiver choice + completion).

Train on the 16 training matches, test on the 4 evaluation matches:
  * choice: held-out log-loss / top-1 accuracy vs distance-only and no-defender baselines
  * completion: held-out AUC with and without defender features
  * causal benchmark: put the nearest defender in the lane vs 5 m out of it; compare the
    model's effect on choice and completion with the AIPW lane-coverage estimate
    (option played -3.2 pts on a 33% base; completed -5.0 pts on a 27% base).

Usage: python scripts/pass_model.py [--fold K]   (default: the 4 EVAL_MATCHES are held out)
"""

import argparse
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from train_reactive import split  # noqa: E402

from acup.data import match_ids  # noqa: E402
from acup.passing import (NO_DEF, Blended, candidate_features, completion_inputs, fit_choice,  # noqa: E402
                          pass_dataset)
from acup.sim import load_match_arrays  # noqa: E402



def out_path(fold: int | None) -> Path:
    return Path("outputs/pass_model.pkl" if fold is None else f"outputs/pass_model_fold{fold}.pkl")


def one(match_id: int) -> dict:
    return pass_dataset(load_match_arrays(match_id))


def choice_metrics(model, X, mask, y) -> dict:
    p = model.probs(X[..., model.columns], mask)
    true = p[np.arange(len(y)), y]
    return {"log_loss": -np.log(np.maximum(true, 1e-9)).mean(), "top1": (p.argmax(1) == y).mean(),
            "p_true": true.mean()}


COVER_DIST, OPEN_DIST = 1.5, 5.0       # defender distance from the lane midpoint: covered vs open
TARGET = {"choice": -0.10, "complete": -0.19}   # AIPW relative effects (played, completed)


def lane_effects(model: Blended, D: dict) -> dict:
    """Relative effect of a covered (1.5 m) vs open (5 m) lane on each candidate's choice and completion."""
    att, att_prev, dfn, gk_d, gk_a, carrier = (D[k] for k in ("att", "att_prev", "dfn", "gk_d", "gk_a", "carrier"))
    N, rows = len(att), np.arange(len(att))
    c = att[rows, carrier]
    acc = {k: [] for k in ("cov_choice", "open_choice", "cov_complete", "open_complete")}
    for j in range(11):
        ok = carrier != j
        lane = att[:, j] - c
        mid = c + 0.5 * lane
        normal = np.stack([-lane[:, 1], lane[:, 0]], 1) / np.maximum(np.linalg.norm(lane, axis=1, keepdims=True), 1e-6)
        d_mid = np.linalg.norm(dfn - mid[:, None], axis=-1)
        d_mid[gk_d] = np.inf
        nearest = d_mid.argmin(1)
        for name, offset in (("cov", COVER_DIST), ("open", OPEN_DIST)):
            moved = dfn.copy()
            moved[rows, nearest] = mid + offset * normal
            X, mask = candidate_features(att, att_prev, moved, gk_d, gk_a, carrier)
            p_choose = model.choice_probs(X, mask)[:, j]
            p_done = p_choose * model.complete_probs(completion_inputs(X, att, moved, carrier, np.full(N, j)))
            acc[f"{name}_choice"].append(p_choose[ok]); acc[f"{name}_complete"].append(p_done[ok])
    a = {k: np.concatenate(v).mean() for k, v in acc.items()}
    return {"choice_pts": 100 * (a["cov_choice"] - a["open_choice"]),
            "choice_rel": a["cov_choice"] / a["open_choice"] - 1,
            "complete_pts": 100 * (a["cov_complete"] - a["open_complete"]),
            "complete_rel": a["cov_complete"] / a["open_complete"] - 1}


def calibrate(models: tuple, D_train: dict) -> tuple[float, float]:
    """Grid-search blend weights on training passes so lane effects match the AIPW estimate."""
    grid = np.linspace(0, 1, 11)
    best_c = min(grid, key=lambda w: abs(lane_effects(Blended(*models, w, 1.0), D_train)["choice_rel"] - TARGET["choice"]))
    best_k = min(grid, key=lambda w: abs(lane_effects(Blended(*models, best_c, w), D_train)["complete_rel"]
                                         - TARGET["complete"]))
    return float(best_c), float(best_k)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int)
    args = parser.parse_args()
    held_out = split(args.fold)[1]
    with Pool(8) as pool:
        parts = pool.map(one, match_ids())
    D = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    X, mask = candidate_features(D["att"], D["att_prev"], D["dfn"], D["gk_d"], D["gk_a"], D["carrier"])
    y, test = D["receiver"], np.isin(D["match_id"], held_out)
    print(f"held-out matches {held_out}")
    print(f"{len(y)} passes ({(~test).sum()} train / {test.sum()} held-out); completion rate {D['success'].mean():.3f}")

    print("\nReceiver choice (held-out; chance = 10%):")
    models = {}
    for name, cols in (("distance only", [0]), ("no defender features", NO_DEF), ("full", None)):
        models[name] = fit_choice(X[~test], mask[~test], y[~test], columns=cols)
        m = choice_metrics(models[name], X[test], mask[test], y[test])
        print(f"  {name:22s} log-loss {m['log_loss']:.3f}  top-1 {m['top1']:.3f}  mean P(true receiver) {m['p_true']:.3f}")
    choice = models["full"]

    print("\nCompletion (held-out AUC):")
    succ = D["success"]
    Xc = completion_inputs(X, D["att"], D["dfn"], D["carrier"], y)
    for name, cols in (("no defender features", NO_DEF), ("full", list(range(Xc.shape[1])))):
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, min_samples_leaf=50, random_state=0)
        clf.fit(Xc[~test][:, cols], succ[~test])
        print(f"  {name:22s} AUC {roc_auc_score(succ[test], clf.predict_proba(Xc[test][:, cols])[:, 1]):.3f}")
        if name == "no defender features":
            comp_nodef = clf
    comp_full = clf
    parts4 = (choice, models["no defender features"], comp_full, comp_nodef)

    rng = np.random.default_rng(0)
    train_idx = rng.choice(np.flatnonzero(~test), size=3000, replace=False)
    D_train = {k: v[train_idx] for k, v in D.items()}
    held = {k: v[test] for k, v in D.items()}
    w_choice, w_complete = calibrate(parts4, D_train)
    print(f"\nCausal calibration on training passes: defender-effect weight choice {w_choice:.1f}, "
          f"completion {w_complete:.1f}")
    print("Lane benchmark on held-out passes, defender 1.5 m vs 5 m from the lane:")
    print("  AIPW estimate               played -10%, completed -19% (relative)")
    for name, w in (("uncalibrated pass model", (1.0, 1.0)), ("calibrated pass model", (w_choice, w_complete))):
        b = lane_effects(Blended(*parts4, *w), held)
        print(f"  {name:27s} chosen {b['choice_rel']:+.0%} ({b['choice_pts']:+.2f} pts), "
              f"chosen-and-completed {b['complete_rel']:+.0%} ({b['complete_pts']:+.2f} pts)")
    calibrated = Blended(*parts4, w_choice, w_complete)
    p = calibrated.choice_probs(X[test], mask[test])
    true = p[np.arange(test.sum()), y[test]]
    print(f"  calibrated choice accuracy: log-loss {-np.log(np.maximum(true, 1e-9)).mean():.3f}, "
          f"top-1 {(p.argmax(1) == y[test]).mean():.3f}")
    out_path(args.fold).write_bytes(pickle.dumps(calibrated))
    print(f"\nsaved -> {out_path(args.fold)}")


if __name__ == "__main__":
    main()
