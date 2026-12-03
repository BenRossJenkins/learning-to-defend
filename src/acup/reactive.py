"""Reactive multi-agent simulator with history, and MAPPO for sequence-model agents.

Each episode holds 3.5 s of real context, then 3 s in which:
  * the 5 outfield defenders nearest the ball are RL agents (causal-transformer policies);
  * the 5 off-ball attackers nearest the ball move by an attacker behaviour model that
    sees the simulated positions, so the attack reacts to the agents;
  * the first real pass in the window keeps its timing, but a causally calibrated pass model
    picks the receiver from the simulated positions and decides whether it arrives; the ball
    then travels to (and stays with) that receiver, and a failed pass ends the danger;
  * before that pass, the ball and attackers involved with it replay the recording, as do both
    goalkeepers and everyone else.
The reward is a dangerous-pass probability model with history features.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .data import load_events
from .mappo import global_state, mlp
from .passing import candidate_features, completion_inputs
from .seqpolicy import CONTEXT, CausalPolicy, windows
from .sim import DT, MAX_DV, MAX_SPEED, MatchArrays, features, split_teams

CTX_STEPS, HORIZON, AGENTS, STEP = CONTEXT - 1, 6, 5, 5   # 3.5 s context, 3 s control, 0.5 s steps
START = CTX_STEPS + 1                                     # array index of the first controlled step
PIN_RADIUS = 2.5                                          # attackers this close to the real ball replay
BALL_SPEED = 15.0                                         # m/s for simulated passes


@dataclass
class ReactiveEpisodes:
    att: np.ndarray        # (E, S, 11, 2), S = CTX_STEPS + HORIZON + 2; index START is the takeover step
    dfn: np.ndarray        # (E, S, 11, 2)
    ball: np.ndarray       # (E, S, 2)
    gk: np.ndarray         # (E, 11) defending goalkeeper
    gk_a: np.ndarray       # (E, 11) attacking goalkeeper
    ctrl_def: np.ndarray   # (E, AGENTS) RL defenders
    ctrl_att: np.ndarray   # (E, AGENTS) reactive attackers
    phase_key: np.ndarray  # (E,) "team_run" for outcomes and clustering
    start_f: np.ndarray    # (E,) frame index of the takeover step
    pass_idx: np.ndarray   # (E,) array index of the first step after the first real pass; -1 if none
    carrier: np.ndarray    # (E,) attacker slot releasing that pass

    def __len__(self) -> int:
        return len(self.att)

    def subset(self, idx) -> "ReactiveEpisodes":
        return ReactiveEpisodes(*(getattr(self, k)[idx] for k in self.__dataclass_fields__))

    @staticmethod
    def concat(parts: list["ReactiveEpisodes"]) -> "ReactiveEpisodes":
        return ReactiveEpisodes(*(np.concatenate([getattr(p, k) for p in parts])
                                  for k in ReactiveEpisodes.__dataclass_fields__))


OFFSETS = STEP * (np.arange(-1, CTX_STEPS + HORIZON + 1) - CTX_STEPS)   # frames relative to the takeover frame


def pass_frames(m: MatchArrays) -> dict:
    """team -> (release frame indices, passer ids), sorted. Uses ``m.passes`` if set, else SkillCorner events."""
    if m.passes is not None:
        return m.passes
    poss = load_events(m.match_id, "player_possession")
    passes = poss[poss["end_type"] == "pass"]
    return {team: (g["frame_end"].to_numpy() - m.frame0, g["player_id"].to_numpy())
            for team, g in passes.sort_values("frame_end").groupby("team_id")}


def episode_at(m: MatchArrays, f: int, passes: dict, run_id: np.ndarray | None = None) -> dict | None:
    """One episode with its takeover at frame index ``f``, or None if the moment is unusable."""
    team = int(m.possession[f])
    frames = f + OFFSETS
    if frames[0] < 0 or frames[-1] >= len(m.ball):
        return None
    if team == 0 or not m.ball_detected[f] or (m.possession[frames[1]:frames[-1] + 1] != team).any():
        return None
    if m.period[frames[0]] != m.period[frames[-1]]:
        return None
    teams = split_teams(m, f, team)
    if teams is None:
        return None
    att, dfn = teams
    if np.isnan(m.xy[frames][:, np.r_[att, dfn]]).any() or np.isnan(m.ball[frames]).any():
        return None
    s = m.sign(np.array([f]), np.array([team]))[0]
    A, D, ball = m.xy[frames][:, att] * s, m.xy[frames][:, dfn] * s, m.ball[frames] * s
    gk_d, gk_a = m.is_gk[dfn], m.is_gk[att]

    dist = np.linalg.norm(D[START] - ball[START], axis=1)
    dist[gk_d | ~m.detected[f, dfn]] = np.inf
    ctrl_def = np.argsort(dist)[:AGENTS]
    release, carrier = passes.get(team, (np.array([]), np.array([])))
    k = np.flatnonzero((release > f) & (release <= f + STEP * HORIZON))
    pass_idx, carrier_slot = -1, -1
    if len(k):
        slot = np.flatnonzero(m.player_ids[att] == carrier[k[0]])
        if len(slot) == 1:
            pass_idx = START + int(np.ceil((release[k[0]] - f) / STEP))
            carrier_slot = int(slot[0])
    pinned = (np.linalg.norm(A[START:] - ball[START:, None], axis=2) < PIN_RADIUS).any(axis=0)
    if carrier_slot >= 0:
        pinned[carrier_slot] = True
    dist_a = np.linalg.norm(A[START] - ball[START], axis=1)
    dist_a[gk_a | pinned] = np.inf
    ctrl_att = np.argsort(dist_a)[:AGENTS]
    if np.isinf(dist[ctrl_def]).any() or np.isinf(dist_a[ctrl_att]).any():
        return None
    run = run_id[f] if run_id is not None else 0
    return {"att": A, "dfn": D, "ball": ball, "gk": gk_d, "gk_a": gk_a, "ctrl_def": ctrl_def, "ctrl_att": ctrl_att,
            "phase_key": f"{team}_{run}", "start_f": f, "pass_idx": pass_idx, "carrier": carrier_slot}


def stack_episodes(rows: list[dict]) -> ReactiveEpisodes:
    scalars = ("phase_key", "start_f", "pass_idx", "carrier")
    return ReactiveEpisodes(**{k: np.array([r[k] for r in rows]) if k in scalars else np.stack([r[k] for r in rows])
                               for k in ReactiveEpisodes.__dataclass_fields__})


def build_reactive_episodes(m: MatchArrays, stride: int = 5) -> ReactiveEpisodes:
    run_id = np.cumsum(np.r_[0, np.diff(m.possession) != 0])
    passes = pass_frames(m)
    rows = [episode_at(m, f, passes, run_id) for f in range(-OFFSETS[0], len(m.ball) - OFFSETS[-1], stride)]
    return stack_episodes([r for r in rows if r is not None])


def limit(prev_v: np.ndarray, desired: np.ndarray) -> np.ndarray:
    """Cap acceleration (MAX_DV per step) and speed (MAX_SPEED)."""
    dv = desired - prev_v
    dv *= np.minimum(1.0, MAX_DV / np.maximum(np.linalg.norm(dv, axis=-1, keepdims=True), 1e-9))
    v = prev_v + dv
    return v * np.minimum(1.0, MAX_SPEED / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9))


class ReactiveEnv:
    def __init__(self, episodes: ReactiveEpisodes, danger_model, history_features, attacker: CausalPolicy | None,
                 device, pass_model=None, length: float = 105.0, seed: int = 0):
        self.all, self.danger, self.hist_fn = episodes, danger_model, history_features
        self.attacker, self.device, self.length = attacker, device, length
        self.pass_model, self.rng = pass_model, np.random.default_rng(seed)
        self.real_danger = np.stack([self._danger(episodes.att, episodes.dfn, episodes.ball, episodes.gk, j)
                                     for j in range(START + 1, START + HORIZON + 1)], axis=1)   # (E, H)

    def _danger(self, att, dfn, ball, gk, j: int) -> np.ndarray:
        snap = features(att[:, j], dfn[:, j], gk, ball[:, j], self.length)
        hist = self.hist_fn(att[:, j], dfn[:, j], gk, ball[:, j], att[:, j - 1], dfn[:, j - 1], ball[:, j - 1],
                            dfn[:, j - 4], ball[:, j - 4])
        return self.danger.predict(np.column_stack([snap, hist]))

    def reset(self, idx: np.ndarray) -> None:
        self.ep = self.all.subset(idx)
        self.idx = idx
        self.att, self.dfn, self.ball = self.ep.att.copy(), self.ep.dfn.copy(), self.ep.ball.copy()
        B = len(idx)
        self.released, self.success = np.zeros(B, bool), np.ones(B, bool)
        self.receiver, self.rel_idx, self.arr_idx = np.zeros(B, int), np.zeros(B, int), np.zeros(B, int)
        self.from_xy = np.zeros((B, 2))
        self.cur = START

    def defender_windows(self) -> tuple[np.ndarray, np.ndarray]:
        return windows(self.dfn, self.att, self.ball, self.ep.ctrl_def, self.cur)

    def _release(self, j: int) -> None:
        """Simulate the passes released between steps j and j+1, from the simulated state at j."""
        e = np.flatnonzero(self.ep.pass_idx == j + 1)
        if self.pass_model is None or len(e) == 0:
            return
        att, att_prev, dfn = self.att[e, j], self.att[e, j - 1], self.dfn[e, j]
        carrier = self.ep.carrier[e]
        X, mask = candidate_features(att, att_prev, dfn, self.ep.gk[e], self.ep.gk_a[e], carrier, self.length)
        probs = self.pass_model.choice_probs(X, mask)
        receiver = (probs.cumsum(1) < self.rng.random((len(e), 1))).sum(1).clip(0, 10)
        p_done = self.pass_model.complete_probs(completion_inputs(X, att, dfn, carrier, receiver))
        target = att[np.arange(len(e)), receiver]
        flight = np.maximum(1, np.ceil(np.linalg.norm(target - self.ball[e, j], axis=1) / BALL_SPEED / DT)).astype(int)
        self.released[e], self.receiver[e] = True, receiver
        self.success[e] = self.rng.random(len(e)) < p_done
        self.from_xy[e], self.rel_idx[e], self.arr_idx[e] = self.ball[e, j], j, j + flight

    def _move_ball(self, j1: int) -> None:
        e = np.flatnonzero(self.released)
        if len(e) == 0:
            return
        target = self.att[e, j1, self.receiver[e]]
        frac = np.clip((j1 - self.rel_idx[e]) / (self.arr_idx[e] - self.rel_idx[e]), 0, 1)[:, None]
        self.ball[e, j1] = self.from_xy[e] + frac * (target - self.from_xy[e])

    def step(self, def_action: np.ndarray) -> np.ndarray:
        """def_action (B, AGENTS, 2) desired velocities. Returns reward = -100 x danger probability."""
        B = len(self.ep)
        rows = np.arange(B)[:, None]
        j = self.cur
        self._release(j)
        if self.attacker is not None:                            # attackers decide from the same state
            obs, act = windows(self.att, self.dfn, self.ball, self.ep.ctrl_att, j)
            with torch.no_grad():
                a_att = self.attacker.mean_last(torch.from_numpy(obs).to(self.device),
                                                torch.from_numpy(act).to(self.device)).cpu().numpy()
            prev = ((self.att[:, j] - self.att[:, j - 1]) / DT)[rows, self.ep.ctrl_att]
            v = limit(prev, a_att.reshape(B, -1, 2))
            self.att[rows, j + 1, self.ep.ctrl_att] = self.att[rows, j, self.ep.ctrl_att] + v * DT
        prev = ((self.dfn[:, j] - self.dfn[:, j - 1]) / DT)[rows, self.ep.ctrl_def]
        v = limit(prev, def_action)
        self.dfn[rows, j + 1, self.ep.ctrl_def] = self.dfn[rows, j, self.ep.ctrl_def] + v * DT
        self._move_ball(j + 1)
        self.cur = j + 1
        danger = self._danger(self.att, self.dfn, self.ball, self.ep.gk, j + 1)
        turnover = self.released & ~self.success & (j + 1 >= self.arr_idx)
        return -100.0 * np.where(turnover, 0.0, danger)

    def critic_state(self, k: int) -> np.ndarray:
        j = self.cur
        return global_state(self.dfn[:, j], (self.dfn[:, j] - self.dfn[:, j - 1]) / DT, self.att[:, j],
                            (self.att[:, j] - self.att[:, j - 1]) / DT, self.ball[:, j], k, HORIZON)


# --------------------------------------------------------------------------- rollouts and MAPPO

def rollout(env: ReactiveEnv, idx: np.ndarray, act_fn, anchor: CausalPolicy | None = None,
            sigma: torch.Tensor | None = None) -> dict:
    """``act_fn(obs_t, act_t) -> (action (B*A, 2) m/s tensor, logp (B*A,))`` on the defender windows."""
    env.reset(idx)
    B = len(idx)
    buf = {k: [] for k in ("obs", "act_in", "action", "logp", "reward", "penalty", "state")}
    for k in range(HORIZON):
        obs, act_in = env.defender_windows()
        o, a = torch.from_numpy(obs).to(env.device), torch.from_numpy(act_in).to(env.device)
        with torch.no_grad():
            action, logp = act_fn(o, a)
            penalty = torch.zeros(B, device=env.device)
            if anchor is not None:
                z = (action - anchor.mean_last(o, a)) / sigma
                penalty = (z.pow(2) / 2).sum(-1).reshape(B, AGENTS).mean(-1)
        state = env.critic_state(k)
        reward = env.step(action.cpu().numpy().reshape(B, AGENTS, 2).astype(np.float64))
        for key, value in (("obs", obs), ("act_in", act_in), ("action", action.cpu().numpy()),
                           ("logp", logp.cpu().numpy()), ("reward", reward), ("penalty", penalty.cpu().numpy()),
                           ("state", state)):
            buf[key].append(value)
    out = {k: np.stack(v) for k, v in buf.items()}
    rows = np.arange(B)[:, None]
    out["final_shift"] = np.linalg.norm(env.dfn[:, -1] - env.ep.dfn[:, -1], axis=-1)[rows, env.ep.ctrl_def].mean()
    out["real_reward"] = -100.0 * env.real_danger[idx].T                     # (H, B)
    out["sim_pass_share"] = env.released.mean()
    out["sim_completion"] = env.success[env.released].mean() if env.released.any() else np.nan
    return out


def stochastic(policy: CausalPolicy):
    def act(o, a):
        d = policy.dist_last(o, a)
        x = d.sample()
        return x, d.log_prob(x).sum(-1)
    return act


def deterministic(policy: CausalPolicy):
    return lambda o, a: (policy.mean_last(o, a), torch.zeros(len(o), device=o.device))


def train_mappo_seq(env: ReactiveEnv, train_idx: np.ndarray, anchor: CausalPolicy, bc_weight: float,
                    iterations: int = 300, batch: int = 512, epochs: int = 4, minibatch: int = 2048,
                    clip: float = 0.2, lr: float = 3e-5, gae_lambda: float = 0.95, target_kl: float = 0.02,
                    seed: int = 0, log=print):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = env.device
    actor = CausalPolicy().to(device)
    actor.load_state_dict(anchor.state_dict())               # start as the realistic defender
    critic = mlp(91, 1).to(device)
    opt = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=lr)
    sigma = anchor.log_std.exp().detach()
    history = []
    for it in range(iterations):
        idx = rng.choice(train_idx, size=batch, replace=False)
        actor.eval()
        roll = rollout(env, idx, stochastic(actor), anchor, sigma)
        reward = roll["reward"] - bc_weight * roll["penalty"]                 # (H, B)
        H = len(reward)
        states = torch.from_numpy(roll["state"]).to(device)
        with torch.no_grad():
            values = critic(states).squeeze(-1).cpu().numpy()
        adv, last = np.zeros_like(reward), np.zeros(batch)
        for k in reversed(range(H)):
            nxt = values[k + 1] if k + 1 < H else 0.0
            last = reward[k] + nxt - values[k] + gae_lambda * last
            adv[k] = last
        returns = adv + values

        n = H * batch * AGENTS
        obs = torch.from_numpy(roll["obs"].reshape(n, *roll["obs"].shape[2:])).to(device)
        act_in = torch.from_numpy(roll["act_in"].reshape(n, *roll["act_in"].shape[2:])).to(device)
        action = torch.from_numpy(roll["action"].reshape(n, 2)).to(device)
        old_logp = torch.from_numpy(roll["logp"].reshape(n)).to(device)
        a = (adv - adv.mean()) / (adv.std() + 1e-8)
        a_agent = torch.from_numpy(np.repeat(a.reshape(-1), AGENTS).astype(np.float32)).to(device)
        ret = torch.from_numpy(returns.reshape(-1).astype(np.float32)).to(device)
        st = states.reshape(H * batch, -1)

        # Updates run in eval mode (no dropout) so new and old log-probs are comparable;
        # each update stops early once the policy has moved by target_kl.
        kl = 0.0
        for _ in range(epochs):
            for mb in torch.randperm(n, device=device).split(minibatch):
                d = actor.dist_last(obs[mb], act_in[mb])
                logp = d.log_prob(action[mb]).sum(-1)
                kl = (old_logp[mb] - logp).mean().item()
                if kl > 1.5 * target_kl:
                    break
                ratio = (logp - old_logp[mb]).exp()
                loss_pi = -torch.min(ratio * a_agent[mb], ratio.clamp(1 - clip, 1 + clip) * a_agent[mb]).mean()
                sb = mb[mb % AGENTS == 0] // AGENTS                            # critic on matching states
                loss_v = (critic(st[sb]).squeeze(-1) - ret[sb]).pow(2).mean()
                opt.zero_grad(); (loss_pi + 0.5 * loss_v).backward()
                nn.utils.clip_grad_norm_([*actor.parameters(), *critic.parameters()], 0.5)
                opt.step()
            if kl > 1.5 * target_kl:
                break
        row = {"iteration": it, "kl": kl, "danger_gain_vs_real": (roll["reward"] - roll["real_reward"]).sum(0).mean(),
               "penalty": roll["penalty"].sum(0).mean(), "std": actor.log_std.exp().mean().item()}
        history.append(row)
        if it % 10 == 0 or it == iterations - 1:
            log(f"it {it:4d}  danger gain vs real {row['danger_gain_vs_real']:+.3f} pts  "
                f"penalty {row['penalty']:.3f}  std {row['std']:.2f}  kl {kl:.4f}")
    return actor, critic, history
