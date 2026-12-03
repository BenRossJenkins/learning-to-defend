"""Simulate a moment: the real defenders' moves vs the learned agents, in the reactive simulator.

    from acup.api import Simulator
    from acup.sim import load_match_arrays          # or acup.kloppy_io.from_kloppy(...)

    sim = Simulator()                               # pretrained weights shipped with the package
    m = load_match_arrays(1925299)
    frame = sim.moments(m)[100]                     # any usable takeover frame
    result = sim.simulate(m, frame)
    print(result.summary())
    table = sim.evaluate(m)                         # every usable moment in the match

At the takeover frame, the 5 outfield defenders nearest the ball either make their recorded
moves or follow the MAPPO policy for 3 s. The pass model is random (who receives, whether it
arrives), so ``simulate`` averages over ``draws`` replays, using the same draws for both arms.
Coordinates are in metres from the pitch centre with the attacking team moving towards +x.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .history import history_features
from .reactive import AGENTS, HORIZON, START, ReactiveEnv, ReactiveEpisodes, episode_at, pass_frames, stack_episodes
from .seqpolicy import CausalPolicy
from .sim import DT, MatchArrays

WEIGHTS = Path(__file__).parent / "weights"


@dataclass
class Simulation:
    frame: int
    episode: ReactiveEpisodes   # the recorded moment (one episode)
    real: dict                  # att, dfn (S, 11, 2), ball (S, 2) from the first draw; danger (6,) pts, mean over draws
    rl: dict
    draws: int

    @property
    def gain(self) -> float:
        """Danger the agents remove, in percentage points summed over the 3 s."""
        return float(self.real["danger"].sum() - self.rl["danger"].sum())

    def advice(self) -> pd.DataFrame:
        """Per controlled defender: where the agent ends up vs the real defender after 3 s."""
        k = self.episode.ctrl_def[0]
        end_real, end_rl = self.real["dfn"][START + HORIZON, k], self.rl["dfn"][START + HORIZON, k]
        delta = end_rl - end_real
        return pd.DataFrame({"defender_slot": k, "towards_own_goal_m": delta[:, 0],   # attack is towards +x, so own goal is +x "sideways_m": delta[:, 1],
                             "distance_m": np.linalg.norm(delta, axis=1)})

    def summary(self) -> str:
        return (f"frame {self.frame}: danger {self.real['danger'].sum():.1f} (real) vs {self.rl['danger'].sum():.1f} "
                f"(agents) pts over 3 s; gain {self.gain:+.1f}")


class Simulator:
    def __init__(self, weights: str | Path = WEIGHTS, device: str = "cpu", seed: int = 11):
        weights = Path(weights)
        self.device, self.seed = torch.device(device), seed
        state = torch.load(weights / "policies.pt", map_location=self.device)
        self.actor, self.attacker = CausalPolicy().to(self.device), CausalPolicy().to(self.device)
        self.actor.load_state_dict(state["actor"]); self.actor.eval()
        self.attacker.load_state_dict(state["att"]); self.attacker.eval()
        self.danger = pickle.loads((weights / "danger.pkl").read_bytes())
        self.pass_model = pickle.loads((weights / "pass_model.pkl").read_bytes())
        self.meta = json.loads((weights / "meta.json").read_text())

    def _episodes(self, m: MatchArrays, frames=None) -> ReactiveEpisodes:
        run_id = np.cumsum(np.r_[0, np.diff(m.possession) != 0])
        passes = pass_frames(m)
        idx = np.arange(len(m.ball)) if frames is None else np.asarray(frames) - m.frame0
        rows = [episode_at(m, int(f), passes, run_id) for f in idx]
        rows = [r for r in rows if r is not None]
        if not rows:
            raise ValueError("no usable moment: need 11 v 11 tracked, one team in possession for 7 s, no period break")
        return stack_episodes(rows)

    def moments(self, m: MatchArrays, stride: int = 5) -> np.ndarray:
        """Frame numbers where a moment can be simulated (takeover every ``stride`` frames)."""
        eps = self._episodes(m, m.frame0 + np.arange(0, len(m.ball), stride))
        return eps.start_f + m.frame0

    def _run(self, env: ReactiveEnv, n: int, use_agents: bool) -> dict:
        env.reset(np.arange(n))
        env.rng = np.random.default_rng(self.seed)          # same draws for both arms
        rows = np.arange(n)[:, None]
        danger = []
        for _ in range(HORIZON):
            j = env.cur
            action = ((env.ep.dfn[:, j + 1] - env.ep.dfn[:, j]) / DT)[rows, env.ep.ctrl_def]
            if use_agents:
                obs, act = env.defender_windows()
                with torch.no_grad():
                    pred = self.actor.mean_last(torch.from_numpy(obs).to(self.device), torch.from_numpy(act).to(self.device))
                action = pred.cpu().numpy().reshape(n, AGENTS, 2)
            danger.append(-env.step(action))
        return {"att": env.att.copy(), "dfn": env.dfn.copy(), "ball": env.ball.copy(), "danger": np.stack(danger, 1),
                "released": env.released.copy(), "receiver": env.receiver.copy(), "success": env.success.copy()}

    def _both(self, m: MatchArrays, eps: ReactiveEpisodes) -> tuple[dict, dict]:
        env = ReactiveEnv(eps, self.danger, history_features, self.attacker, self.device, self.pass_model, length=m.length)
        return self._run(env, len(eps), False), self._run(env, len(eps), True)

    def simulate(self, m: MatchArrays, frame: int, draws: int = 50) -> Simulation:
        """Real vs agents from one takeover frame (a frame number in ``m``'s numbering)."""
        eps = self._episodes(m, [frame])
        real, rl = self._both(m, eps.subset(np.zeros(draws, int)))
        def one(arm):
            out = {k: v[0] for k, v in arm.items()}
            out["danger"] = arm["danger"].mean(0)
            out["completion_rate"] = float((arm["success"] | ~arm["released"]).mean())
            return out
        return Simulation(frame, eps, one(real), one(rl), draws)

    def evaluate(self, m: MatchArrays, stride: int = 5) -> pd.DataFrame:
        """Every usable moment: summed danger over 3 s for the real defence and for the agents."""
        eps = self._episodes(m, m.frame0 + np.arange(0, len(m.ball), stride))
        real, rl = self._both(m, eps)
        return pd.DataFrame({"frame": eps.start_f + m.frame0, "team_in_possession": [k.split("_")[0] for k in eps.phase_key],
                             "danger_real": real["danger"].sum(1), "danger_agents": rl["danger"].sum(1),
                             "gain": real["danger"].sum(1) - rl["danger"].sum(1)})
