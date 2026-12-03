"""External validation: does deviating from the learned policy predict real danger?

For every held-out episode start, compare where the real defenders moved in the
next 0.5 s with where MAPPO (and, as a control, the imitation policy) would have
sent them, using only information available at that moment. Then regress real
outcomes in the next 10 s, taken from SkillCorner events rather than the EPV
surrogate, on that deviation, adjusting for the situation at the start.

Usage: python scripts/experiments/validate_marl.py --run marl_all_danger_bc0.1 --reward danger
"""

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acup.evaluation import cluster_ols, outcomes
from acup.mappo import Actor, agent_obs
from acup.sim import DT, features, fit_danger, fit_epv

def deviations(eps, actors: dict) -> dict:
    """Mean over agents of |real velocity - policy velocity| at the episode start (m/s)."""
    horizon = eps.ball.shape[1] - 1
    pos, prev = eps.dfn[:, 1], eps.dfn[:, 0]
    att, att_prev = eps.att[:, 1], eps.att[:, 0]
    obs = torch.from_numpy(agent_obs(pos, (pos - prev) / DT, att, (att - att_prev) / DT,
                                     eps.ball[:, 0], eps.ctrl, 0, horizon))
    rows = np.arange(len(eps))[:, None]
    real = ((eps.dfn[:, 2] - pos) / DT)[rows, eps.ctrl]
    out = {}
    with torch.no_grad():
        for name, actor in actors.items():
            out[name] = np.linalg.norm(real - actor.mean(obs).numpy(), axis=-1).mean(-1)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="marl_all_danger_bc0.1")
    parser.add_argument("--reward", choices=["epv", "danger"], default="danger")
    args = parser.parse_args()

    data = pickle.loads(Path("outputs/marl_cache.pkl").read_bytes())
    eps, match_of = data["eval"], data["eval_match"]
    state = torch.load(Path("outputs") / args.run / "models.pt")
    actors = {}
    for name, key in (("MAPPO", "actor"), ("imitation", "bc")):
        actor = Actor()
        actor.load_state_dict(state[key])
        actors[name] = actor

    model = fit_danger(data["danger"]) if args.reward == "danger" else fit_epv(data["epv"], cv=False)[0]
    X0 = features(eps.att[:, 1], eps.dfn[:, 1], eps.gk, eps.ball[:, 0], data["length"])
    controls = np.column_stack([X0, model.predict(X0)])
    controls = (controls - controls.mean(0)) / (controls.std(0) + 1e-9)

    dev = deviations(eps, actors)
    y = outcomes(eps, match_of)
    groups = np.array([f"{m}_{k}" for m, k in zip(match_of, eps.phase_key)])
    print(f"{len(eps)} held-out episodes, {len(np.unique(groups))} possessions; "
          f"shot within 10 s {y['shot'].mean():.3f}, possession lost {y['lost'].mean():.3f}")
    print(f"deviation (m/s): MAPPO mean {dev['MAPPO'].mean():.2f}, imitation mean {dev['imitation'].mean():.2f}, "
          f"correlation {np.corrcoef(dev['MAPPO'], dev['imitation'])[0, 1]:.2f}\n")

    rows = []
    for outcome, scale in (("danger_pass_3s", 100), ("shot", 100), ("max_epv", 100), ("lost", 100)):
        ok = y[outcome].notna().to_numpy()
        for spec in (["MAPPO"], ["imitation"], ["MAPPO", "imitation"]):
            Z = np.column_stack([(dev[s] - dev[s].mean()) / dev[s].std() for s in spec])
            X = np.column_stack([np.ones(len(eps)), Z, controls])[ok]
            beta, se = cluster_ols(y[outcome].to_numpy(float)[ok], X, groups[ok])
            for j, s in enumerate(spec, start=1):
                rows.append({"outcome": outcome, "model": " + ".join(spec), "deviation_from": s,
                             "effect_per_sd": beta[j] * scale, "se": se[j] * scale,
                             "t": beta[j] / se[j], "n": int(ok.sum())})
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("Effect of 1 SD more deviation on the outcome (percentage points; max_epv in EPV points), "
          "adjusted for the start situation, SE clustered by possession:")
    print(table.round(3).to_string(index=False))
    table.to_csv(Path("outputs") / args.run / "validation.csv", index=False)


if __name__ == "__main__":
    main()
