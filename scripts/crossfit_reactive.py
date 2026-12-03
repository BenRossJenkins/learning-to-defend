"""Pool the 5 cross-fitted folds (every match held out exactly once) and test the policy.

For each fold, scripts/pass_model.py --fold K and scripts/train_reactive.py --fold K
must have run. This script:
  * averages the held-out simulator tables across folds;
  * runs the placebo-controlled external check on all 20 matches (fold fixed effects,
    controls standardised within fold, SE clustered by possession);
  * falsifies it against shuffled-MAPPO and random-direction fakes (shuffled within fold),
    reporting permutation p-values.

Usage: python scripts/crossfit_reactive.py [--bc-weight 0.3] [--draws 200]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from acup.evaluation import cluster_ols

OUTCOMES = ("danger_pass_3s", "shot", "max_epv", "lost")
PLACEBO_SHIFTS = ([-1.5, 0.0], [1.5, 0.0], [0.0, 1.5])     # step up, drop off, sideways (m/s)


def load(bc_weight: float) -> tuple[dict, pd.DataFrame]:
    folds, sims = [], []
    for k in range(5):
        run = Path("outputs") / f"reactive_fold{k}_bc{bc_weight:g}"
        z = dict(np.load(run / "episode_level.npz", allow_pickle=True))
        z["fold"] = np.full(len(z["match_id"]), k)
        folds.append(z)
        sims.append(pd.read_csv(run / "simulator.csv").assign(fold=k, n=len(z["match_id"])))
    pooled = {key: np.concatenate([f[key] for f in folds]) for key in folds[0]}
    return pooled, pd.concat(sims, ignore_index=True)


def within_fold_z(x: np.ndarray, fold: np.ndarray) -> np.ndarray:
    out = np.empty_like(x, dtype=float)
    for k in np.unique(fold):
        m = fold == k
        out[m] = (x[m] - x[m].mean(0)) / (x[m].std(0) + 1e-9)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bc-weight", type=float, default=0.3)
    parser.add_argument("--draws", type=int, default=200)
    args = parser.parse_args()
    D, sims = load(args.bc_weight)
    fold, groups = D["fold"], D["groups"]
    real, mappo, imitation = D["real"], D["pred_mappo"], D["pred_imitation"]
    print(f"{len(fold)} held-out episodes, {len(np.unique(D['match_id']))} matches, {len(np.unique(groups))} possessions")

    sim = sims[sims["defence"] != "real (recorded, non-reactive)"]
    pooled_sim = sim.groupby("defence").apply(
        lambda g: pd.Series({c: np.average(g[c], weights=g["n"]) for c in
                             ("danger_pts_per_step", "gain_vs_real", "share_better_than_real", "final_shift_m",
                              "sim_completion")}), include_groups=False)
    real_danger = np.average(sims.loc[sims["defence"].str.startswith("real"), "danger_pts_per_step"],
                             weights=sims.loc[sims["defence"].str.startswith("real"), "n"])
    pd.set_option("display.width", 220)
    print(f"\nSimulator, pooled over 5 held-out folds (real recorded defence: {real_danger:.3f} danger pts per step):")
    print(pooled_sim.round(3).to_string())

    deviation = lambda policy: np.linalg.norm(real - policy, axis=-1).mean(-1)
    placebos = [deviation(imitation + np.array(s)) for s in PLACEBO_SHIFTS]
    controls = within_fold_z(D["controls"], fold)
    dummies = pd.get_dummies(fold, drop_first=True).to_numpy(float)
    Pz = np.column_stack([within_fold_z(p, fold) for p in placebos])

    def fit(dev: np.ndarray, outcome: str, with_placebos: bool) -> tuple[float, float, float]:
        y = D[f"y_{outcome}"]
        ok = ~np.isnan(y)
        cols = [np.ones(len(y)), within_fold_z(dev, fold)] + ([Pz] if with_placebos else []) + [controls, dummies]
        beta, se = cluster_ols(y[ok], np.column_stack(cols)[ok], groups[ok])
        return beta[1], se[1], beta[1] / se[1]

    rows = []
    for outcome in OUTCOMES:
        scale = 100.0
        for name, dev, wp in (("MAPPO alone", deviation(mappo), False), ("imitation alone", deviation(imitation), False),
                              ("placebo step up alone", placebos[0], False), ("MAPPO with placebos", deviation(mappo), True)):
            b, se, t = fit(dev, outcome, wp)
            rows.append({"outcome": outcome, "test": name, "effect_per_sd": b * scale, "se": se * scale, "t": t})
    print("\nExternal check on all 20 matches (+ for danger/shot/EPV, - for lost = the advice is good):")
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    rng = np.random.default_rng(0)
    correction = mappo - imitation
    observed = {o: fit(deviation(mappo), o, True)[2] for o in OUTCOMES}
    fakes = {"shuffled MAPPO": [], "random direction": []}
    for _ in range(args.draws):
        perm = np.empty(len(fold), int)
        for k in np.unique(fold):                                     # shuffle within fold
            idx = np.flatnonzero(fold == k)
            perm[idx] = rng.permutation(idx)
        angle = rng.uniform(0, 2 * np.pi, size=real.shape[:2])
        candidates = {"shuffled MAPPO": imitation + correction[perm],
                      "random direction": imitation + 1.5 * np.stack([np.cos(angle), np.sin(angle)], -1)}
        for name, policy in candidates.items():
            fakes[name].append({o: fit(deviation(policy), o, True)[2] for o in OUTCOMES})
    print(f"\nFalsification ({args.draws} draws per fake; p = share of fakes with |t| >= MAPPO's):")
    out = []
    for name, draws in fakes.items():
        F = pd.DataFrame(draws)
        for o in OUTCOMES:
            p = ((F[o].abs() >= abs(observed[o])).sum() + 1) / (len(F) + 1)
            out.append({"fake": name, "outcome": o, "MAPPO_t": observed[o], "fake_t_mean": F[o].mean(),
                        "fake_t_sd": F[o].std(), "fake_t_max_abs": F[o].abs().max(), "p": p})
    table = pd.DataFrame(out)
    print(table.round(3).to_string(index=False))
    print(f"\nMAPPO correction vs imitation, pooled: mean {correction.reshape(-1, 2).mean(0).round(2)} m/s "
          f"(x = towards own goal), mean size {np.linalg.norm(correction, axis=-1).mean():.2f} m/s")
    table.to_csv(Path("outputs") / f"crossfit_reactive_bc{args.bc_weight:g}.csv", index=False)


if __name__ == "__main__":
    main()
