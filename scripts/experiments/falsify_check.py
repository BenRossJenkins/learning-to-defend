"""Falsification test for the placebo-controlled external check.

Re-runs the joint regression (candidate deviation + the three directional placebos +
situation controls) for the trained MAPPO and for two fakes with no situational
intelligence: MAPPO's corrections applied to shuffled episodes, and a random-direction
shift. Only a candidate that beats the fakes counts as evidence.

Usage: python scripts/experiments/falsify_check.py [--run outputs/reactive_eval_bc0.3]
"""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).parents[1]))
from train_reactive import CACHE, split  # noqa: E402

from acup import history  # noqa: E402
from acup.evaluation import cluster_ols, outcomes  # noqa: E402
from acup.reactive import AGENTS, START, ReactiveEpisodes  # noqa: E402
from acup.seqpolicy import CausalPolicy, windows  # noqa: E402
from acup.sim import DT, ProbaModel, features  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="outputs/reactive_eval_bc0.3")
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cache = pickle.loads(CACHE.read_bytes())
    train_ids, held = split(None)
    eps = ReactiveEpisodes.concat([cache[m]["episodes"] for m in held])
    match_of = np.concatenate([np.full(len(cache[m]["episodes"]), m) for m in held])

    state = torch.load(Path(args.run) / "models.pt")
    nets = {}
    for key in ("actor", "def"):
        nets[key] = CausalPolicy().to(device)
        nets[key].load_state_dict(state[key]); nets[key].eval()

    obs, act = windows(eps.dfn, eps.att, eps.ball, eps.ctrl_def, START)
    o, a = torch.from_numpy(obs).to(device), torch.from_numpy(act).to(device)
    with torch.no_grad():
        pred = {k: torch.cat([n.mean_last(o[i:i + 8192], a[i:i + 8192]) for i in range(0, len(o), 8192)])
                .cpu().numpy().reshape(len(eps), AGENTS, 2) for k, n in nets.items()}
    rows = np.arange(len(eps))[:, None]
    real = ((eps.dfn[:, START + 1] - eps.dfn[:, START]) / DT)[rows, eps.ctrl_def]
    deviation = lambda policy: np.linalg.norm(real - policy, axis=-1).mean(-1)
    correction = pred["actor"] - pred["def"]
    print(f"MAPPO correction vs imitation: mean {correction.reshape(-1, 2).mean(0).round(2)} m/s (x = towards own goal), "
          f"mean size {np.linalg.norm(correction, axis=-1).mean():.2f} m/s")

    placebos = [deviation(pred["def"] + np.array(s)) for s in ([-1.5, 0.0], [1.5, 0.0], [0.0, 1.5])]

    raw = {k: np.concatenate([cache[m]["danger_raw"][k] for m in train_ids]) for k in cache[train_ids[0]]["danger_raw"]}
    D = history.build(raw)
    danger = ProbaModel(HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=100,
                                                       l2_regularization=1.0, random_state=0)
                        .fit(np.column_stack([D["snap"], D["hist"]]), D["label"]))
    snap = features(eps.att[:, START], eps.dfn[:, START], eps.gk, eps.ball[:, START], 105.0)
    hist = history.history_features(eps.att[:, START], eps.dfn[:, START], eps.gk, eps.ball[:, START],
                                         eps.att[:, START - 1], eps.dfn[:, START - 1], eps.ball[:, START - 1],
                                         eps.dfn[:, START - 4], eps.ball[:, START - 4])
    X0 = np.column_stack([snap, hist])
    controls = np.column_stack([X0, danger.predict(X0)])
    controls = (controls - controls.mean(0)) / (controls.std(0) + 1e-9)
    y = outcomes(eps, match_of)
    groups = np.array([f"{m}_{k}" for m, k in zip(match_of, eps.phase_key)])
    z = lambda d: (d - d.mean()) / d.std()

    def joint_t(dev: np.ndarray, outcome: str) -> float:
        ok = y[outcome].notna().to_numpy()
        X = np.column_stack([np.ones(len(dev)), z(dev), *map(z, placebos), controls])[ok]
        beta, se = cluster_ols(y[outcome].to_numpy(float)[ok], X, groups[ok])
        return beta[1] / se[1]

    rng = np.random.default_rng(0)
    outcomes_list = ("danger_pass_3s", "shot", "max_epv", "lost")
    results = [{"candidate": "MAPPO", **{o: joint_t(deviation(pred["actor"]), o) for o in outcomes_list}}]
    for r in range(args.repeats):
        shuffled = pred["def"] + correction[rng.permutation(len(eps))]
        angle = rng.uniform(0, 2 * np.pi, size=(len(eps), AGENTS))
        random_dir = pred["def"] + 1.5 * np.stack([np.cos(angle), np.sin(angle)], -1)
        for name, policy in (("shuffled MAPPO", shuffled), ("random direction", random_dir)):
            results.append({"candidate": name, **{o: joint_t(deviation(policy), o) for o in outcomes_list}})
    table = pd.DataFrame(results)
    summary = table.groupby("candidate").agg(["mean", "std", lambda s: s.abs().max()])
    pd.set_option("display.width", 220)
    print(f"\nJoint-regression t-values with placebos ({args.repeats} draws per fake; columns: mean, sd, max |t|):")
    print(summary.round(2).to_string())
    mappo = table[table["candidate"] == "MAPPO"].iloc[0]
    for name in ("shuffled MAPPO", "random direction"):
        fakes = table[table["candidate"] == name]
        share = {o: (fakes[o].abs() >= abs(mappo[o])).mean() for o in outcomes_list}
        print(f"share of {name} draws with |t| >= MAPPO's: " + ", ".join(f"{o} {v:.2f}" for o, v in share.items()))


if __name__ == "__main__":
    main()
