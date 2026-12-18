"""The agents vs a blanket rule, "every defender drops 1.5 m/s", on held-out matches.

Needs scripts/train_reactive.py --fold K for K = 0..4. For each fold:
  * Simulator table: danger per step when the 5 defenders follow MAPPO or the rule (imitation + 1.5 m/s
    towards own goal), as in train_reactive's table, pooled over folds.
  * One defender at a time: each of the 5 follows the policy alone while the other 4 make their recorded
    moves (every 2nd moment, same random draws). The sum of the 5 solo gains over the recorded defense
    shows whether the advice works when only one player acts on it. Bootstrap CI over possessions.

Usage: python scripts/placebo_check.py
"""

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).parent))
from train_reactive import CACHE, Shifted, evaluate, pass_model_path, split  # noqa: E402

from acup import history  # noqa: E402
from acup.reactive import AGENTS, HORIZON, ReactiveEnv, ReactiveEpisodes, deterministic  # noqa: E402
from acup.seqpolicy import CausalPolicy  # noqa: E402
from acup.sim import DT, ProbaModel  # noqa: E402

DROP = [1.5, 0.0]   # m/s, towards own goal


def danger(env: ReactiveEnv, policy, solo: int | None) -> np.ndarray:
    """Mean danger per step; ``solo`` = the one defender who follows ``policy`` (None: no one)."""
    n = len(env.all)
    env.reset(np.arange(n))
    env.rng = np.random.default_rng(100)
    rows = np.arange(n)[:, None]
    out = []
    for _ in range(HORIZON):
        j = env.cur
        action = ((env.ep.dfn[:, j + 1] - env.ep.dfn[:, j]) / DT)[rows, env.ep.ctrl_def]
        if solo is not None:
            obs, act = env.defender_windows()
            with torch.no_grad():
                o, a = torch.from_numpy(obs).to(env.device), torch.from_numpy(act).to(env.device)
                pred = torch.cat([policy.mean_last(o[i:i + 8190], a[i:i + 8190]) for i in range(0, len(o), 8190)])
            action[:, solo] = pred.cpu().numpy().reshape(n, AGENTS, 2)[:, solo]
        out.append(-env.step(action))
    return np.mean(out, 0)


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cache = pickle.loads(CACHE.read_bytes())
    tables, solo = [], []
    for fold in range(5):
        train_ids, held = split(fold)
        eps = ReactiveEpisodes.concat([cache[m]["episodes"] for m in held])
        match_of = np.concatenate([np.full(len(cache[m]["episodes"]), m) for m in held])
        raw = {k: np.concatenate([cache[m]["danger_raw"][k] for m in train_ids]) for k in cache[train_ids[0]]["danger_raw"]}
        D = history.build(raw)
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=100,
                                             l2_regularization=1.0, random_state=0)
        model = ProbaModel(clf.fit(np.column_stack([D["snap"], D["hist"]]), D["label"]))
        state = torch.load(Path("outputs") / f"reactive_fold{fold}_bc0.3" / "models.pt", map_location=device)
        nets = {}
        for k in ("actor", "def", "att"):
            nets[k] = CausalPolicy().to(device); nets[k].load_state_dict(state[k]); nets[k].eval()
        policies = {"MAPPO": nets["actor"], "rule: every defender drops 1.5 m/s": Shifted(nets["def"], DROP)}
        pass_model = pickle.loads(pass_model_path(fold).read_bytes())

        env = ReactiveEnv(eps, model, history.history_features, nets["att"], device, pass_model)
        t = evaluate(env, eps, {name: deterministic(p) for name, p in policies.items()}, match_of)
        tables.append(t.assign(n=len(eps)))

        half = np.arange(0, len(eps), 2)
        env = ReactiveEnv(eps.subset(half), model, history.history_features, nets["att"], device, pass_model)
        base = danger(env, None, None)
        df = pd.DataFrame({"group": [f"{m}_{k}" for m, k in zip(match_of[half], eps.phase_key[half])]})
        for name, p in policies.items():
            df[name] = sum(base - danger(env, p, i) for i in range(AGENTS))
        solo.append(df)
        print(f"fold {fold}: " + ", ".join(f"{n} solo {df[n].mean():+.3f}" for n in policies), flush=True)

    t = pd.concat(tables)
    pooled = t.groupby("defence").apply(lambda g: pd.Series({"danger_pts_per_step": np.average(g["danger_pts_per_step"], weights=g["n"]),
                                                             "gain_vs_real": np.average(g["gain_vs_real"], weights=g["n"])}),
                                        include_groups=False)
    print("\nSimulator, pooled over held-out folds (danger = P(dangerous pass within 3 s), pts per step):")
    print(pooled.round(3).to_string())

    df = pd.concat(solo, ignore_index=True)
    names = list(policies)
    sums, cnt = df.groupby("group")[names].sum(), df.groupby("group").size()
    rng = np.random.default_rng(0)
    boot = np.array([(lambda s, c: (s[names[0]] - s[names[1]]) / c)(sums.iloc[i].sum(), cnt.iloc[i].sum())
                     for i in (rng.integers(0, len(cnt), len(cnt)) for _ in range(1000))])
    print(f"\nOne defender at a time ({len(df)} moments): sum of the 5 solo gains over the recorded defense, pts per step")
    for n in names:
        print(f"  {n:38s} {df[n].mean():+.3f}")
    print(f"  MAPPO minus rule: {df[names[0]].mean() - df[names[1]].mean():+.3f} "
          f"(95% CI {np.quantile(boot, 0.025):+.3f} to {np.quantile(boot, 0.975):+.3f})")


if __name__ == "__main__":
    main()
