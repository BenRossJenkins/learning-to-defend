"""Train multi-agent defenders and evaluate them on held-out matches.

Steps: fit the EPV surrogate on the training matches, build episodes, behaviour-
clone real defenders, train MAPPO with a BC penalty, then compare policies on
matches never used for the surrogate, the imitation policy or RL.

Usage:
  python scripts/experiments/train_marl.py --prepare                 # build the shared data cache once
  python scripts/experiments/train_marl.py --reward danger --bc-weight 0.1 --iterations 500
"""

import argparse
import json
import pickle
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acup.data import match_ids
from acup.evaluation import EVAL_MATCHES
from acup.mappo import constant, deterministic, rollout, train_bc, train_mappo, VEL_SCALE
from acup.sim import (DefendingEnv, Episodes, build_episodes, danger_training_set, epv_training_set, fit_danger,
                      fit_epv, load_match_arrays)

HORIZON, AGENTS, STRIDE, BC_SUBSAMPLE = 6, 5, 5, 3
CACHE = Path("outputs/marl_cache.pkl")


def one_match(match_id: int) -> tuple:
    m = load_match_arrays(match_id)
    return (match_id, m.length, epv_training_set(m), build_episodes(m, HORIZON, AGENTS, stride=STRIDE),
            danger_training_set(m, "danger_pass_3s"))


def prepare() -> dict:
    with Pool(8) as pool:
        parts = pool.map(one_match, match_ids())
    train = [p for p in parts if p[0] not in EVAL_MATCHES]
    held = [p for p in parts if p[0] in EVAL_MATCHES]
    data = {
        "epv": pd.concat([p[2] for p in train], ignore_index=True),
        "danger": pd.concat([p[4] for p in train], ignore_index=True),
        "train": Episodes.concat([p[3] for p in train]),
        "eval": Episodes.concat([p[3] for p in held]),
        "eval_match": np.concatenate([np.full(len(p[3]), p[0]) for p in held]),
        "length": float(np.mean([p[1] for p in parts])),
    }
    CACHE.write_bytes(pickle.dumps(data))
    return data


def evaluate(env, idx, policies: dict, bc, sigma_bc, match_of: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, per_match = [], []
    for name, policy in policies.items():
        roll = rollout(env, idx, policy, bc, 1.0, sigma_bc)
        gain = roll["epv_gain"].sum(0)                       # EPV points below real, per episode
        rows.append({"policy": name, "epv_gain_pts": gain.mean(),
                     "epv_gain_se": gain.std() / np.sqrt(len(gain)),
                     "share_better_than_real": (gain > 0).mean(),
                     "bc_penalty": roll["penalty"].sum(0).mean(),
                     "final_shift_m": roll["final_shift"]})
        for match_id in np.unique(match_of):
            g = gain[match_of[idx] == match_id]
            per_match.append({"policy": name, "match_id": match_id, "epv_gain_pts": g.mean(),
                              "epv_gain_se": g.std() / np.sqrt(len(g))})
    return pd.DataFrame(rows), pd.DataFrame(per_match)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--reward", choices=["epv", "danger"], default="danger")
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--bc-weight", type=float, default=0.2)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    if args.prepare:
        data = prepare()
        print(f"cached {len(data['epv'])} EPV labels, {len(data['train'])} train / "
              f"{len(data['eval'])} held-out episodes -> {CACHE}")
        return
    data = pickle.loads(CACHE.read_bytes())
    out = Path("outputs") / f"marl_all_{args.reward}_bc{args.bc_weight:g}"
    out.mkdir(parents=True, exist_ok=True)

    model = fit_danger(data["danger"]) if args.reward == "danger" else fit_epv(data["epv"], cv=False)[0]
    train_eps, eval_eps = data["train"], data["eval"]
    print(f"Reward model: {args.reward}, trained on {20 - len(EVAL_MATCHES)} training matches")
    print(f"Episodes: {len(train_eps)} train, {len(eval_eps)} held-out from matches {EVAL_MATCHES}")

    bc, bc_report = train_bc(train_eps.subset(np.arange(0, len(train_eps), BC_SUBSAMPLE)),
                             eval_eps.subset(np.arange(0, len(eval_eps), BC_SUBSAMPLE)),
                             epochs=10, batch=1024)
    print(f"BC: held-out MSE {bc_report['bc_valid_mse']:.2f} vs keep-velocity "
          f"{bc_report['keep_velocity_mse']:.2f} (m/s)^2; sigma {np.round(bc_report['bc_sigma'], 2)}")

    train_env = DefendingEnv(train_eps, model, data["length"])
    actor, critic, history = train_mappo(train_env, np.arange(len(train_eps)), bc, args.bc_weight,
                                         iterations=args.iterations, batch=args.batch)

    eval_env = DefendingEnv(eval_eps, model, data["length"])
    sigma_bc = bc.log_std.exp().detach()
    table, per_match = evaluate(eval_env, np.arange(len(eval_eps)), {
        "stand still": constant(lambda o: torch.zeros(*o.shape[:-1], 2)),
        "keep velocity": constant(lambda o: o[..., 70:72] * VEL_SCALE),
        "imitation (BC)": deterministic(bc),
        "MAPPO": deterministic(actor),
    }, bc, sigma_bc, data["eval_match"])
    pd.set_option("display.width", 200)
    print(f"\nHeld-out matches, bc_weight={args.bc_weight} "
          f"({args.reward} points below the real defence over 3 s; positive = better defending):")
    print(table.round(3).to_string(index=False))
    print(per_match[per_match["policy"] == "MAPPO"].round(3).to_string(index=False))

    torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "bc": bc.state_dict()}, out / "models.pt")
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    table.to_csv(out / "evaluation.csv", index=False)
    per_match.to_csv(out / "evaluation_by_match.csv", index=False)
    (out / "report.json").write_text(json.dumps({**bc_report, "args": vars(args)}, indent=2))


if __name__ == "__main__":
    main()
