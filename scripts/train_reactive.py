"""Reactive, history-aware multi-agent RL for defending.

1. Behaviour models (causal transformers) for defenders and attackers, from real play.
2. A dangerous-pass reward model with history features.
3. MAPPO: 5 transformer defender agents vs 5 reactive attacker models, anchored to realism.
4. Evaluation on held-out matches: simulator table and the external check against real outcomes.

Usage:
  python scripts/train_reactive.py --prepare
  python scripts/train_reactive.py [--fold K] [--bc-weight 0.3] [--iterations 300]
"""

import argparse
import json
import pickle
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier

from acup import history  # noqa: E402
from acup.data import match_ids  # noqa: E402
from acup.evaluation import EVAL_MATCHES, cluster_ols, outcomes  # noqa: E402
from acup.mappo import VEL_SCALE  # noqa: E402
from acup.reactive import (AGENTS, START, ReactiveEnv, ReactiveEpisodes, build_reactive_episodes,  # noqa: E402
                           deterministic, rollout, train_mappo_seq)
from acup.seqpolicy import train_bc, windows  # noqa: E402
from acup.sim import DT, ProbaModel, features, load_match_arrays  # noqa: E402

CACHE = Path("outputs/reactive_cache.pkl")
def pass_model_path(fold: int | None) -> Path:
    """Calibrated pass model from scripts/pass_model.py, trained on the same training matches."""
    return Path("outputs/pass_model.pkl" if fold is None else f"outputs/pass_model_fold{fold}.pkl")
N_FOLDS = 5


def one_match(match_id: int) -> tuple:
    return match_id, {"episodes": build_reactive_episodes(load_match_arrays(match_id)),
                      "danger_raw": history.danger_samples(match_id)}


def split(fold: int | None) -> tuple[list[int], list[int]]:
    ids = sorted(match_ids())
    held = list(EVAL_MATCHES) if fold is None else ids[fold::N_FOLDS]
    return [m for m in ids if m not in held], held


def bc_windows(eps: ReactiveEpisodes, team: str, every: int = 2) -> tuple[np.ndarray, np.ndarray]:
    sub = eps.subset(np.arange(0, len(eps), every))
    own, opp, ctrl = (sub.dfn, sub.att, sub.ctrl_def) if team == "def" else (sub.att, sub.dfn, sub.ctrl_att)
    parts = [windows(own, opp, sub.ball, ctrl, end, mask_current_action=False) for end in (START, START + 3)]
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def attacker_reactivity(env: ReactiveEnv, idx: np.ndarray, shift: float = 3.0) -> float:
    """Mean change (m/s) in attackers' chosen velocity when the RL defenders stand 3 m elsewhere."""
    env.reset(idx)
    obs, act = windows(env.att, env.dfn, env.ep.ball, env.ep.ctrl_att, START)
    moved = env.dfn.copy()
    rows = np.arange(len(idx))[:, None]
    moved[rows, START, env.ep.ctrl_def] += np.random.default_rng(0).normal(0, shift, (len(idx), AGENTS, 2))
    obs2, _ = windows(env.att, moved, env.ep.ball, env.ep.ctrl_att, START)
    with torch.no_grad():
        f = lambda o: env.attacker.mean_last(torch.from_numpy(o).to(env.device),
                                             torch.from_numpy(act).to(env.device)).cpu().numpy()
        return float(np.linalg.norm(f(obs2) - f(obs), axis=-1).mean())


def evaluate(env: ReactiveEnv, eps: ReactiveEpisodes, policies: dict, match_of: np.ndarray) -> pd.DataFrame:
    rows, idx = [], np.arange(len(eps))
    for name, act_fn in policies.items():
        roll = rollout(env, idx, act_fn)
        danger = -roll["reward"].mean(0)                      # mean danger probability per step (pts)
        gain = (roll["reward"] - roll["real_reward"]).mean(0)
        rows.append({"defence": name, "danger_pts_per_step": danger.mean(),
                     "sim_pass_share": roll["sim_pass_share"], "sim_completion": roll["sim_completion"],
                     "gain_vs_real": gain.mean(), "gain_se": gain.std() / np.sqrt(len(gain)),
                     "share_better_than_real": (gain > 0).mean(), "final_shift_m": roll["final_shift"]})
    real = env.real_danger.mean(1) * 100
    rows.insert(0, {"defence": "real (recorded, non-reactive)", "danger_pts_per_step": real.mean(), "gain_vs_real": 0.0})
    return pd.DataFrame(rows)


class Shifted:
    """Placebo policy: a behaviour model plus a constant velocity shift (m/s, attack towards +x)."""

    def __init__(self, model, shift):
        self.model, self.shift = model, torch.tensor(shift, dtype=torch.float32)

    def mean_last(self, obs, act):
        return self.model.mean_last(obs, act) + self.shift.to(obs.device)


def external_check(env: ReactiveEnv, eps: ReactiveEpisodes, models: dict, danger, match_of) -> tuple[pd.DataFrame, dict]:
    env.reset(np.arange(len(eps)))
    obs, act = env.defender_windows()
    rows = np.arange(len(eps))[:, None]
    real = ((eps.dfn[:, START + 1] - eps.dfn[:, START]) / DT)[rows, eps.ctrl_def]
    dev, preds = {}, {}
    with torch.no_grad():
        o, a = torch.from_numpy(obs).to(env.device), torch.from_numpy(act).to(env.device)
        for name, model in models.items():
            pred = torch.cat([model.mean_last(o[i:i + 8192], a[i:i + 8192]) for i in range(0, len(o), 8192)])
            preds[name] = pred.cpu().numpy().reshape(len(eps), AGENTS, 2)
            dev[name] = np.linalg.norm(real - preds[name], axis=-1).mean(-1)
    snap = features(eps.att[:, START], eps.dfn[:, START], eps.gk, eps.ball[:, START], env.length)
    hist = history.history_features(eps.att[:, START], eps.dfn[:, START], eps.gk, eps.ball[:, START],
                                         eps.att[:, START - 1], eps.dfn[:, START - 1], eps.ball[:, START - 1],
                                         eps.dfn[:, START - 4], eps.ball[:, START - 4])
    X0 = np.column_stack([snap, hist])
    raw_controls = np.column_stack([X0, danger.predict(X0)])
    controls = (raw_controls - raw_controls.mean(0)) / (raw_controls.std(0) + 1e-9)
    y = outcomes(eps, match_of)
    groups = np.array([f"{m}_{k}" for m, k in zip(match_of, eps.phase_key)])
    level = {"real": real, "pred_mappo": preds["MAPPO"], "pred_imitation": preds["imitation"],
             "controls": raw_controls, "groups": groups, "match_id": match_of,
             **{f"y_{c}": y[c].to_numpy(float) for c in y.columns}}
    out = []
    for outcome in ("danger_pass_3s", "shot", "max_epv", "lost"):
        ok = y[outcome].notna().to_numpy()
        for name in dev:
            z = (dev[name] - dev[name].mean()) / dev[name].std()
            beta, se = cluster_ols(y[outcome].to_numpy(float)[ok], np.column_stack([np.ones(len(z)), z, controls])[ok],
                                   groups[ok])
            out.append({"outcome": outcome, "deviation_from": name, "model": "alone",
                        "effect_per_sd_pts": beta[1] * 100, "se": se[1] * 100, "t": beta[1] / se[1]})
        # Placebo-controlled: MAPPO's deviation alongside every placebo; only information beyond
        # directional bias (defenders reacting to danger) survives.
        names = ["MAPPO"] + [n for n in dev if n.startswith("placebo")]
        Z = np.column_stack([(dev[n] - dev[n].mean()) / dev[n].std() for n in names])
        beta, se = cluster_ols(y[outcome].to_numpy(float)[ok], np.column_stack([np.ones(len(Z)), Z, controls])[ok],
                               groups[ok])
        out.append({"outcome": outcome, "deviation_from": "MAPPO", "model": "with placebos",
                    "effect_per_sd_pts": beta[1] * 100, "se": se[1] * 100, "t": beta[1] / se[1]})
    return pd.DataFrame(out), level


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--fold", type=int)
    parser.add_argument("--bc-weight", type=float, default=0.3)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--bc-epochs", type=int, default=5)
    args = parser.parse_args()
    if args.prepare:
        with Pool(8) as pool:
            CACHE.write_bytes(pickle.dumps(dict(pool.map(one_match, match_ids()))))
        print(f"cached -> {CACHE}")
        return

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cache = pickle.loads(CACHE.read_bytes())
    train_ids, held = split(args.fold)
    tag = "eval" if args.fold is None else f"fold{args.fold}"
    out = Path("outputs") / f"reactive_{tag}_bc{args.bc_weight:g}"
    out.mkdir(parents=True, exist_ok=True)
    train_eps = ReactiveEpisodes.concat([cache[m]["episodes"] for m in train_ids])
    eval_eps = ReactiveEpisodes.concat([cache[m]["episodes"] for m in held])
    match_of = np.concatenate([np.full(len(cache[m]["episodes"]), m) for m in held])
    print(f"held-out {held}; episodes {len(train_eps)} train / {len(eval_eps)} held-out", flush=True)

    # Reward: dangerous pass within 3 s, current frame + history features.
    raw = {k: np.concatenate([cache[m]["danger_raw"][k] for m in train_ids]) for k in cache[train_ids[0]]["danger_raw"]}
    D = history.build(raw)
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=100,
                                         l2_regularization=1.0, random_state=0)
    danger = ProbaModel(clf.fit(np.column_stack([D["snap"], D["hist"]]), D["label"]))
    print(f"reward model: {len(D['label'])} frames, dangerous-pass rate {D['label'].mean():.3f}", flush=True)

    # Behaviour models.
    models, reports = {}, {}
    for team in ("def", "att"):
        print(f"behaviour model: {team}", flush=True)
        models[team], reports[team] = train_bc(*bc_windows(train_eps, team), bc_windows(eval_eps, team, every=4),
                                               device, epochs=args.bc_epochs)
        print(f"  held-out MSE {reports[team]['valid_mse_last']:.3f} vs keep-velocity "
              f"{reports[team]['keep_velocity_mse']:.3f} (m/s)^2", flush=True)

    pass_model = pickle.loads(pass_model_path(args.fold).read_bytes())
    train_env = ReactiveEnv(train_eps, danger, history.history_features, models["att"], device, pass_model)
    eval_env = ReactiveEnv(eval_eps, danger, history.history_features, models["att"], device, pass_model)
    react = attacker_reactivity(eval_env, np.arange(0, len(eval_eps), 4))
    print(f"attacker reactivity: moving the RL defenders ~3 m changes attackers' chosen velocity by "
          f"{react:.3f} m/s on average", flush=True)

    actor, critic, train_log = train_mappo_seq(train_env, np.arange(len(train_eps)), models["def"], args.bc_weight,
                                             iterations=args.iterations)

    table = evaluate(eval_env, eval_eps, {
        "keep velocity": lambda o, a: (o[:, -1, 70:72] * VEL_SCALE, torch.zeros(len(o), device=o.device)),
        "imitation (defender model)": deterministic(models["def"]),
        "MAPPO": deterministic(actor),
    }, match_of)
    pd.set_option("display.width", 220)
    print("\nHeld-out simulator (reactive attackers; danger = P(dangerous pass within 3 s), pts per step):")
    print(table.round(3).to_string(index=False))
    ext, level = external_check(eval_env, eval_eps, {
        "MAPPO": actor, "imitation": models["def"],
        "placebo: step up 1.5": Shifted(models["def"], [-1.5, 0.0]),
        "placebo: drop off 1.5": Shifted(models["def"], [1.5, 0.0]),
        "placebo: sideways 1.5": Shifted(models["def"], [0.0, 1.5]),
    }, danger, match_of)
    print("\nExternal check (+ for danger/shot, - for lost = the policy's advice is good; "
          "placebos should show nothing if the check is sound):")
    print(ext.round(3).to_string(index=False))

    torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "def": models["def"].state_dict(),
                "att": models["att"].state_dict()}, out / "models.pt")
    table.to_csv(out / "simulator.csv", index=False)
    ext.to_csv(out / "external_check.csv", index=False)
    np.savez(out / "episode_level.npz", **level)
    pd.DataFrame(train_log).to_csv(out / "history.csv", index=False)
    (out / "report.json").write_text(json.dumps({"held_out": held, "attacker_reactivity_ms": react,
                                                  "behaviour": reports, "args": vars(args)}, indent=2))


if __name__ == "__main__":
    main()
