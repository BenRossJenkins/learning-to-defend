"""Does history (the last 3 s) matter, beyond the current frame?

Test A (imitation): predict real defenders' next 0.5 s of movement with and
without 3 s of egocentric history. Test B (reward): predict a dangerous pass
within 3 s with and without history features, and measure the defenders' share.

Train on the 16 training matches, test on the 4 evaluation matches.

Usage: python scripts/experiments/history_test.py
"""

from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss, roc_auc_score

from acup.data import match_ids
from acup.evaluation import EVAL_MATCHES
from acup.history import ATTACK, HIST_ATTACK, HIST_DEFENCE, build, danger_samples
from acup.mappo import mlp
from acup.sim import BALL_ONLY, FEATURES


def fit_mlp(X, Y, Xt, Yt, epochs=10, seed=0) -> float:
    torch.manual_seed(seed)
    net = mlp(X.shape[1], 2)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    X, Y, Xt, Yt = map(torch.from_numpy, (X, Y, Xt, Yt))
    for _ in range(epochs):
        for idx in torch.randperm(len(X)).split(1024):
            loss = (net(X[idx]) - Y[idx]).pow(2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return (net(Xt) - Yt).pow(2).mean().item()


def main() -> None:
    torch.set_num_threads(4)
    with Pool(6) as pool:
        parts = pool.map(danger_samples, match_ids())
    raw = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    D = build(raw)
    test = np.isin(D["match_id"], EVAL_MATCHES)
    print(f"{len(test)} moments with 3 s of clean history ({(~test).sum()} train / {test.sum()} test); "
          f"danger rate {D['label'].mean():.3f}\n")

    # ---- Test A: imitation
    flat = lambda a, m: a[m].reshape(-1, a.shape[-1])
    obs, both = D["obs"], np.concatenate([D["obs"], D["ahist"]], axis=-1)
    Y, Yt = flat(D["target"], ~test), flat(D["target"], test)
    keep = ((flat(obs, test)[:, 70:72] * 5.0 - Yt) ** 2).mean()
    mse_now = fit_mlp(flat(obs, ~test), Y, flat(obs, test), Yt)
    mse_hist = fit_mlp(flat(both, ~test), Y, flat(both, test), Yt)
    print("Test A - predicting real defenders' next 0.5 s (held-out MSE, (m/s)^2):")
    print(f"  keep velocity        {keep:.3f}")
    print(f"  current frame only   {mse_now:.3f}")
    print(f"  + 3 s history        {mse_hist:.3f}   ({100 * (1 - mse_hist / mse_now):.1f}% lower error)\n")

    # ---- Test B: reward model
    snap = pd.DataFrame(D["snap"], columns=FEATURES)
    hist = pd.DataFrame(D["hist"], columns=HIST_ATTACK + HIST_DEFENCE)
    X = pd.concat([snap, hist], axis=1)
    y = D["label"]
    sets = {
        "ball + attackers (now)": BALL_ONLY + ATTACK,
        "all (now)": FEATURES,
        "ball + attackers (now + history)": BALL_ONLY + ATTACK + HIST_ATTACK,
        "all (now + history)": FEATURES + HIST_ATTACK + HIST_DEFENCE,
    }
    base = log_loss(y[test], np.full(test.sum(), y[~test].mean()))
    print("Test B - dangerous pass within 3 s (held-out matches):")
    for name, cols in sets.items():
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=100,
                                             l2_regularization=1.0, random_state=0)
        p = clf.fit(X.loc[~test, cols].to_numpy(), y[~test]).predict_proba(X.loc[test, cols].to_numpy())[:, 1]
        print(f"  {name:34s} AUC {roc_auc_score(y[test], p):.3f}   skill {1 - log_loss(y[test], p) / base:.3f}")


if __name__ == "__main__":
    main()
