"""Export one real held-out moment for the framework figure (outputs/figures/framework_moment.json).

Uses the fold whose models never saw the match. Runs the reactive simulator twice from
the same moment with identical random draws: every defender's real move, and the 5 RL
defenders following MAPPO. Picks an illustrative moment: a simulated pass with the same
receiver and outcome in both runs (so the difference comes from positioning, not the dice),
agents within 6 m of the real positions, and the 90th-percentile danger reduction among such
moments (a good moment, not the single best).

Usage: python scripts/export_figure_data.py [--match 1925299]
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).parent))
from train_reactive import CACHE, N_FOLDS, pass_model_path, split  # noqa: E402

from acup import history  # noqa: E402
from acup.data import data_root  # noqa: E402
from acup.passing import candidate_features  # noqa: E402
from acup.reactive import AGENTS, HORIZON, START, ReactiveEnv  # noqa: E402
from acup.seqpolicy import CausalPolicy  # noqa: E402
from acup.sim import DT, ProbaModel, load_match_arrays, split_teams  # noqa: E402

SEED = 11


def run(env, idx, policy=None):
    """Roll out from the given episodes; defenders make real moves unless ``policy`` drives the 5 agents."""
    env.reset(idx)
    env.rng = np.random.default_rng(SEED)
    rows = np.arange(len(idx))[:, None]
    danger = []
    for _ in range(HORIZON):
        j = env.cur
        action = ((env.ep.dfn[:, j + 1] - env.ep.dfn[:, j]) / DT)[rows, env.ep.ctrl_def]
        if policy is not None:
            obs, act = env.defender_windows()
            with torch.no_grad():
                pred = policy.mean_last(torch.from_numpy(obs).to(env.device), torch.from_numpy(act).to(env.device))
            action = pred.cpu().numpy().reshape(len(idx), AGENTS, 2)
        danger.append(-env.step(action) / 100)
    return {"att": env.att.copy(), "dfn": env.dfn.copy(), "ball": env.ball.copy(), "danger": np.stack(danger, 1),
            "released": env.released.copy(), "receiver": env.receiver.copy(), "success": env.success.copy()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--match", type=int, default=1925299)
    args = parser.parse_args()
    fold = next(k for k in range(N_FOLDS) if args.match in split(k)[1])
    train_ids, _ = split(fold)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cache = pickle.loads(CACHE.read_bytes())
    eps = cache[args.match]["episodes"]

    raw = {k: np.concatenate([cache[m]["danger_raw"][k] for m in train_ids]) for k in cache[train_ids[0]]["danger_raw"]}
    D = history.build(raw)
    danger = ProbaModel(HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=100,
                                                       l2_regularization=1.0, random_state=0)
                        .fit(np.column_stack([D["snap"], D["hist"]]), D["label"]))
    state = torch.load(Path("outputs") / f"reactive_fold{fold}_bc0.3" / "models.pt")
    nets = {}
    for key in ("actor", "att"):
        nets[key] = CausalPolicy().to(device)
        nets[key].load_state_dict(state[key]); nets[key].eval()
    pass_model = pickle.loads(pass_model_path(fold).read_bytes())
    env = ReactiveEnv(eps, danger, history.history_features, nets["att"], device, pass_model)

    idx = np.flatnonzero(eps.pass_idx > 0)
    real, rl = run(env, idx), run(env, idx, nets["actor"])
    rows = np.arange(len(idx))[:, None]
    shift = np.linalg.norm(rl["dfn"][:, -1] - real["dfn"][:, -1], axis=-1)[rows, eps.ctrl_def[idx]].max(1)
    gain = real["danger"].sum(1) - rl["danger"].sum(1)
    ok = ((shift < 6) & rl["released"] & real["released"] & (rl["receiver"] == real["receiver"])
          & (rl["success"] == real["success"]))
    target = np.percentile(gain[ok], 90)
    best = int(np.flatnonzero(ok)[np.argmin(np.abs(gain[ok] - target))])
    print(f"{ok.sum()} eligible moments; RL danger reduction median {np.median(gain[ok]) * 100:.1f}, "
          f"90th pct {target * 100:.1f} pts over 3 s; share where RL is better {(gain[ok] > 0).mean():.2f}")
    i = int(idx[best])

    m = load_match_arrays(args.match)
    raw_match = json.loads((data_root() / "matches" / str(args.match) / f"{args.match}_match.json").read_text())
    players = {p["id"]: p for p in raw_match["players"]}
    team = int(eps.phase_key[i].split("_")[0])
    att_slots, dfn_slots = split_teams(m, int(eps.start_f[i]), team)
    att_ids, dfn_ids = m.player_ids[att_slots], m.player_ids[dfn_slots]
    teams = {raw_match["home_team"]["id"]: raw_match["home_team"], raw_match["away_team"]["id"]: raw_match["away_team"]}
    other = next(t for t in teams if t != team)

    j = int(eps.pass_idx[i]) - 1
    probs = {}
    for name, arm in (("real", real), ("rl", rl)):
        X, mask = candidate_features(arm["att"][best:best + 1, j], arm["att"][best:best + 1, j - 1],
                                     arm["dfn"][best:best + 1, j], eps.gk[i:i + 1], eps.gk_a[i:i + 1],
                                     eps.carrier[i:i + 1])
        probs[name] = pass_model.choice_probs(X, mask)[0].round(3).tolist()

    person = lambda pid: {"id": int(pid), "name": players[pid].get("short_name") or players[pid]["last_name"],
                          "number": players[pid].get("number"),
                          "role": (players[pid].get("player_role") or {}).get("acronym")}
    r2 = lambda a: np.round(a, 2).tolist()
    out = {
        "match": f"{raw_match['home_team']['short_name']} v {raw_match['away_team']['short_name']}",
        "match_id": args.match, "fold": fold, "length": m.length, "width": float(raw_match["pitch_width"]),
        "attacking_team": teams[team]["short_name"], "defending_team": teams[other]["short_name"],
        "minute": int(m.period[int(eps.start_f[i])]) and int((eps.start_f[i] + m.frame0) / 600),
        "attackers": [person(p) for p in att_ids], "defenders": [person(p) for p in dfn_ids],
        "ctrl_def": eps.ctrl_def[i].tolist(), "ctrl_att": eps.ctrl_att[i].tolist(),
        "carrier": int(eps.carrier[i]), "pass_index": int(eps.pass_idx[i]), "start_index": START,
        "real": {"att": r2(real["att"][best]), "dfn": r2(real["dfn"][best]), "ball": r2(real["ball"][best]),
                 "danger": r2(real["danger"][best] * 100), "receiver": int(real["receiver"][best]),
                 "success": bool(real["success"][best]), "pass_probs": probs["real"]},
        "rl": {"att": r2(rl["att"][best]), "dfn": r2(rl["dfn"][best]), "ball": r2(rl["ball"][best]),
               "danger": r2(rl["danger"][best] * 100), "receiver": int(rl["receiver"][best]),
               "success": bool(rl["success"][best]), "pass_probs": probs["rl"]},
    }
    path = Path("outputs/figures/framework_moment.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    print(f"fold {fold}, episode {i}: danger real {real['danger'][best].sum() * 100:.1f} vs RL "
          f"{rl['danger'][best].sum() * 100:.1f} pts over 3 s; max shift {shift[best]:.1f} m; "
          f"receiver real {out['real']['receiver']} vs RL {out['rl']['receiver']} -> {path}")


if __name__ == "__main__":
    main()
