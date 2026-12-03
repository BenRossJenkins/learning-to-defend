"""Cross-fitted training and external validation over all 20 matches.

The matches are split into 5 folds of 4. For each fold, the danger model, the
imitation policy and MAPPO are trained on the other 16 matches, then every
held-out episode gets its deviation-from-policy and its real outcomes. Pooling
the folds validates each match exactly once with a policy that never saw it.

Usage:
  python scripts/experiments/crossfit_marl.py --prepare
  python scripts/experiments/crossfit_marl.py --fold 0 --bc-weight 0.5     # one process per fold
  python scripts/experiments/crossfit_marl.py --aggregate --bc-weight 0.5
"""

import argparse
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
from train_marl import AGENTS, BC_SUBSAMPLE, HORIZON, STRIDE, evaluate  # noqa: E402
from validate_marl import cluster_ols, deviations, outcomes  # noqa: E402

from acup.data import match_ids  # noqa: E402
from acup.mappo import VEL_SCALE, constant, deterministic, train_bc, train_mappo  # noqa: E402
from acup.sim import (DefendingEnv, Episodes, build_episodes, danger_training_set, features,  # noqa: E402
                      fit_danger, load_match_arrays)

CACHE = Path("outputs/marl_cache_matches.pkl")
N_FOLDS = 5


def one_match(match_id: int) -> tuple:
    m = load_match_arrays(match_id)
    return match_id, {"length": m.length, "danger": danger_training_set(m, "danger_pass_3s"),
                      "episodes": build_episodes(m, HORIZON, AGENTS, stride=STRIDE)}


def folds() -> list[list[int]]:
    ids = sorted(match_ids())
    return [ids[k::N_FOLDS] for k in range(N_FOLDS)]


def run_fold(k: int, bc_weight: float, iterations: int, out: Path) -> None:
    per_match = pickle.loads(CACHE.read_bytes())
    held = folds()[k]
    train_ids = [m for m in per_match if m not in held]
    train_eps = Episodes.concat([per_match[m]["episodes"] for m in train_ids])
    eval_eps = Episodes.concat([per_match[m]["episodes"] for m in held])
    match_of = np.concatenate([np.full(len(per_match[m]["episodes"]), m) for m in held])
    length = float(np.mean([v["length"] for v in per_match.values()]))

    model = fit_danger(pd.concat([per_match[m]["danger"] for m in train_ids], ignore_index=True))
    bc, _ = train_bc(train_eps.subset(np.arange(0, len(train_eps), BC_SUBSAMPLE)),
                     eval_eps.subset(np.arange(0, len(eval_eps), BC_SUBSAMPLE)), epochs=10, batch=1024)
    actor, _, _ = train_mappo(DefendingEnv(train_eps, model, length), np.arange(len(train_eps)), bc,
                              bc_weight, iterations=iterations, batch=1024,
                              log=lambda s: print(f"[fold {k}] {s}", flush=True))

    sigma_bc = bc.log_std.exp().detach()
    table, _ = evaluate(DefendingEnv(eval_eps, model, length), np.arange(len(eval_eps)), {
        "keep velocity": constant(lambda o: o[..., 70:72] * VEL_SCALE),
        "imitation (BC)": deterministic(bc), "MAPPO": deterministic(actor)}, bc, sigma_bc, match_of)
    table["fold"] = k

    X0 = features(eval_eps.att[:, 1], eval_eps.dfn[:, 1], eval_eps.gk, eval_eps.ball[:, 0], length)
    dev = deviations(eval_eps, {"MAPPO": actor, "imitation": bc})
    rows = outcomes(eval_eps, match_of).assign(
        match_id=match_of, phase_key=eval_eps.phase_key, fold=k,
        dev_mappo=dev["MAPPO"], dev_imitation=dev["imitation"], predicted_danger=model.predict(X0))
    rows = pd.concat([rows, pd.DataFrame(X0, columns=[f"x{j}" for j in range(X0.shape[1])])], axis=1)
    rows.to_parquet(out / f"fold{k}_episodes.parquet")
    table.to_csv(out / f"fold{k}_evaluation.csv", index=False)
    torch.save({"actor": actor.state_dict(), "bc": bc.state_dict()}, out / f"fold{k}_models.pt")
    print(f"[fold {k}] done: held-out {held}")
    print(table.round(3).to_string(index=False))


def aggregate(out: Path) -> None:
    data = pd.concat([pd.read_parquet(p) for p in sorted(out.glob("fold*_episodes.parquet"))], ignore_index=True)
    evals = pd.concat([pd.read_csv(p) for p in sorted(out.glob("fold*_evaluation.csv"))], ignore_index=True)
    print(f"{len(data)} episodes, {data['match_id'].nunique()} matches, "
          f"{data[['match_id', 'phase_key']].drop_duplicates().shape[0]} possessions")
    print(evals.groupby("policy")[["epv_gain_pts", "share_better_than_real", "final_shift_m"]].mean().round(3))

    # Controls are standardised within fold (each fold has its own danger model).
    controls = data.filter(regex=r"^x\d+$").assign(predicted_danger=data["predicted_danger"])
    controls = controls.groupby(data["fold"]).transform(lambda c: (c - c.mean()) / (c.std() + 1e-9)).to_numpy()
    fold_dummies = pd.get_dummies(data["fold"], drop_first=True).to_numpy(float)
    groups = (data["match_id"].astype(str) + "_" + data["phase_key"]).to_numpy()
    rows = []
    for outcome in ("danger_pass_3s", "shot", "max_epv", "lost"):
        ok = data[outcome].notna().to_numpy()
        for spec in (["dev_mappo"], ["dev_imitation"], ["dev_mappo", "dev_imitation"]):
            Z = np.column_stack([data.groupby("fold")[s].transform(lambda d: (d - d.mean()) / d.std()) for s in spec])
            X = np.column_stack([np.ones(len(data)), Z, controls, fold_dummies])[ok]
            beta, se = cluster_ols(data[outcome].to_numpy(float)[ok], X, groups[ok])
            for j, s in enumerate(spec, start=1):
                rows.append({"outcome": outcome, "model": " + ".join(spec), "deviation_from": s,
                             "effect_per_sd_pts": beta[j] * 100, "se": se[j] * 100, "t": beta[j] / se[j]})
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(table.round(3).to_string(index=False))
    table.to_csv(out / "validation.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--fold", type=int)
    parser.add_argument("--aggregate", action="store_true")
    parser.add_argument("--bc-weight", type=float, default=0.5)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    out = Path("outputs") / f"crossfit_danger_bc{args.bc_weight:g}"
    out.mkdir(parents=True, exist_ok=True)

    if args.prepare:
        with Pool(8) as pool:
            CACHE.write_bytes(pickle.dumps(dict(pool.map(one_match, match_ids()))))
        print(f"cached 20 matches -> {CACHE}; folds {folds()}")
    elif args.fold is not None:
        run_fold(args.fold, args.bc_weight, args.iterations, out)
    elif args.aggregate:
        aggregate(out)


if __name__ == "__main__":
    main()
