"""Behaviour cloning and MAPPO for the defending environment in ``acup.sim``.

One actor is shared by all controlled defenders (parameter sharing); each sees
its own egocentric observation. A centralised critic sees the whole pitch.
The reward adds a penalty for straying from the behaviour-cloned policy, so the
agents improve on realistic defending rather than exploiting the EPV surrogate.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .sim import DT, DefendingEnv, Episodes

POS_SCALE, VEL_SCALE = 20.0, 5.0


# --------------------------------------------------------------------------- observations

def agent_obs(pos, vel, att, att_vel, ball, ctrl, k: int, horizon: int) -> np.ndarray:
    """(B, K, 73) egocentric observation for each controlled defender."""
    B, K = ctrl.shape
    rows = np.arange(B)[:, None]
    me, my_vel = pos[rows, ctrl], vel[rows, ctrl]                              # (B, K, 2)

    rel_att = att[:, None] - me[:, :, None]                                    # (B, K, 11, 2)
    order = np.argsort(np.linalg.norm(rel_att, axis=-1), axis=2)
    rel_att = np.take_along_axis(rel_att, order[..., None], axis=2)
    att_v = np.take_along_axis(np.broadcast_to(att_vel[:, None], rel_att.shape), order[..., None], axis=2)

    rel_mate = pos[:, None] - me[:, :, None]
    order = np.argsort(np.linalg.norm(rel_mate, axis=-1), axis=2)[:, :, 1:]    # drop self
    rel_mate = np.take_along_axis(rel_mate, order[..., None], axis=2)

    parts = [
        rel_att.reshape(B, K, -1) / POS_SCALE, att_v.reshape(B, K, -1) / VEL_SCALE,
        rel_mate.reshape(B, K, -1) / POS_SCALE,
        (ball[:, None] - me) / POS_SCALE, np.broadcast_to(ball[:, None], me.shape) / 50.0,
        me / 50.0, my_vel / VEL_SCALE, np.full((B, K, 1), k / horizon),
    ]
    return np.concatenate(parts, axis=-1).astype(np.float32)


def global_state(pos, vel, att, att_vel, ball, k: int, horizon: int) -> np.ndarray:
    """(B, 91) whole-pitch state for the centralised critic; players sorted by x."""
    def sort_x(p, v):
        order = np.argsort(p[..., 0], axis=1)[..., None]
        return np.take_along_axis(p, order, 1), np.take_along_axis(v, order, 1)
    a, av = sort_x(att, att_vel)
    d, dv = sort_x(pos, vel)
    B = len(ball)
    return np.concatenate([
        ball / 50.0, a.reshape(B, -1) / 50.0, av.reshape(B, -1) / VEL_SCALE,
        d.reshape(B, -1) / 50.0, dv.reshape(B, -1) / VEL_SCALE, np.full((B, 1), k / horizon),
    ], axis=1).astype(np.float32)


# --------------------------------------------------------------------------- networks

def mlp(n_in: int, n_out: int, hidden: int = 128) -> nn.Sequential:
    return nn.Sequential(nn.Linear(n_in, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                         nn.Linear(hidden, n_out))


class Actor(nn.Module):
    def __init__(self, n_obs: int = 73):
        super().__init__()
        self.mean = mlp(n_obs, 2)
        self.log_std = nn.Parameter(torch.zeros(2))

    def dist(self, obs: torch.Tensor) -> torch.distributions.Normal:
        return torch.distributions.Normal(self.mean(obs), self.log_std.exp())


# --------------------------------------------------------------------------- behaviour cloning

def bc_dataset(ep: Episodes) -> tuple[np.ndarray, np.ndarray]:
    """Real (observation, next-step velocity) pairs for the controlled defenders."""
    horizon = ep.ball.shape[1] - 1
    obs, target = [], []
    rows = np.arange(len(ep))[:, None]
    for k in range(horizon):
        pos, prev, nxt = ep.dfn[:, k + 1], ep.dfn[:, k], ep.dfn[:, k + 2]
        att, att_prev = ep.att[:, k + 1], ep.att[:, k]
        obs.append(agent_obs(pos, (pos - prev) / DT, att, (att - att_prev) / DT, ep.ball[:, k],
                             ep.ctrl, k, horizon))
        target.append(((nxt - pos) / DT)[rows, ep.ctrl])
    return (np.concatenate(obs).reshape(-1, obs[0].shape[-1]),
            np.concatenate(target).reshape(-1, 2).astype(np.float32))


def train_bc(train: Episodes, valid: Episodes, epochs: int = 40, batch: int = 512,
             seed: int = 0) -> tuple[Actor, dict]:
    torch.manual_seed(seed)
    actor = Actor()
    X, Y = map(torch.from_numpy, bc_dataset(train))
    Xv, Yv = map(torch.from_numpy, bc_dataset(valid))
    opt = torch.optim.Adam(actor.mean.parameters(), lr=1e-3)
    for _ in range(epochs):
        for idx in torch.randperm(len(X)).split(batch):
            loss = ((actor.mean(X[idx]) - Y[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        resid = actor.mean(Xv) - Yv
        sigma = resid.std(0)
        actor.log_std.data = sigma.log()
        baseline = (Yv - Y.mean(0)).pow(2).mean().item()
        keep_velocity = (Yv - Xv[:, 70:72] * VEL_SCALE).pow(2).mean().item()   # my_vel columns
        report = {"bc_valid_mse": resid.pow(2).mean().item(), "mean_baseline_mse": baseline,
                  "keep_velocity_mse": keep_velocity, "bc_sigma": sigma.tolist()}
    return actor, report


# --------------------------------------------------------------------------- rollouts

def rollout(env: DefendingEnv, idx: np.ndarray, policy, bc: Actor | None = None, bc_weight: float = 0.0,
            sigma_bc: torch.Tensor | None = None):
    """Run one batch. ``policy(obs_tensor) -> (action, logp)``. Returns a dict of (H, B, ...) arrays."""
    env.reset(idx)
    H = env.horizon
    buf = {k: [] for k in ("obs", "state", "act", "logp", "epv_gain", "penalty")}
    for k in range(H):
        att, att_vel, ball = env.attack(k)
        obs = agent_obs(env.pos, env.vel, att, att_vel, ball, env.ep.ctrl, k, H)
        state = global_state(env.pos, env.vel, att, att_vel, ball, k, H)
        obs_t = torch.from_numpy(obs)
        with torch.no_grad():
            act, logp = policy(obs_t)
            penalty = torch.zeros(len(idx))
            if bc is not None and bc_weight > 0:
                penalty = (((act - bc.mean(obs_t)) / sigma_bc) ** 2 / 2).sum(-1).mean(-1)
        gain, _, _ = env.step(act.numpy().astype(np.float64))
        for key, value in (("obs", obs), ("state", state), ("act", act.numpy()), ("logp", logp.numpy()),
                           ("epv_gain", gain), ("penalty", penalty.numpy())):
            buf[key].append(value)
    out = {k: np.stack(v) for k, v in buf.items()}
    out["reward"] = out["epv_gain"] - bc_weight * out["penalty"]
    out["final_shift"] = np.linalg.norm(env.pos - env.ep.dfn[:, -1], axis=-1)[
        np.arange(len(idx))[:, None], env.ep.ctrl].mean()
    return out


def stochastic(actor: Actor):
    def policy(obs):
        d = actor.dist(obs)
        a = d.sample()
        return a, d.log_prob(a).sum(-1)
    return policy


def deterministic(actor: Actor):
    return lambda obs: (actor.mean(obs), torch.zeros(obs.shape[:-1]))


def constant(velocity_fn):
    """Baselines that ignore the policy network, e.g. stand still."""
    return lambda obs: (velocity_fn(obs), torch.zeros(obs.shape[:-1]))


# --------------------------------------------------------------------------- MAPPO

def train_mappo(env: DefendingEnv, train_idx: np.ndarray, bc: Actor, bc_weight: float,
                iterations: int = 150, batch: int = 512, epochs: int = 4, minibatch: int = 1024,
                clip: float = 0.2, lr: float = 3e-4, gae_lambda: float = 0.95, entropy: float = 0.0,
                seed: int = 0, log=print) -> tuple[Actor, nn.Module, list[dict]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    actor = Actor()
    actor.load_state_dict(bc.state_dict())                 # warm start from imitation
    critic = mlp(91, 1)
    opt = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=lr)
    sigma_bc = bc.log_std.exp().detach()
    history = []

    for it in range(iterations):
        idx = rng.choice(train_idx, size=batch, replace=False)
        roll = rollout(env, idx, stochastic(actor), bc, bc_weight, sigma_bc)
        H = len(roll["reward"])
        states = torch.from_numpy(roll["state"])           # (H, B, 91)
        with torch.no_grad():
            values = critic(states).squeeze(-1).numpy()
        adv, last = np.zeros_like(roll["reward"]), np.zeros(batch)
        for k in reversed(range(H)):                       # finite horizon, gamma = 1
            next_value = values[k + 1] if k + 1 < H else 0.0
            delta = roll["reward"][k] + next_value - values[k]
            last = delta + gae_lambda * last
            adv[k] = last
        returns = adv + values

        obs = torch.from_numpy(roll["obs"]).reshape(H * batch, *roll["obs"].shape[2:])
        act = torch.from_numpy(roll["act"]).reshape(H * batch, *roll["act"].shape[2:])
        old_logp = torch.from_numpy(roll["logp"]).reshape(H * batch, -1)
        a = torch.from_numpy(((adv - adv.mean()) / (adv.std() + 1e-8)).reshape(-1).astype(np.float32))
        ret = torch.from_numpy(returns.reshape(-1).astype(np.float32))
        st = states.reshape(H * batch, -1)

        for _ in range(epochs):
            for mb in torch.randperm(H * batch).split(minibatch):
                d = actor.dist(obs[mb])
                logp = d.log_prob(act[mb]).sum(-1)                         # (mb, K)
                ratio = (logp - old_logp[mb]).exp()
                adv_mb = a[mb][:, None]
                loss_pi = -torch.min(ratio * adv_mb, ratio.clamp(1 - clip, 1 + clip) * adv_mb).mean()
                loss_v = (critic(st[mb]).squeeze(-1) - ret[mb]).pow(2).mean()
                loss = loss_pi + 0.5 * loss_v - entropy * d.entropy().sum(-1).mean()
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_([*actor.parameters(), *critic.parameters()], 0.5)
                opt.step()

        row = {"iteration": it, "epv_gain": roll["epv_gain"].sum(0).mean(),
               "penalty": roll["penalty"].sum(0).mean(), "return": roll["reward"].sum(0).mean(),
               "std": actor.log_std.exp().mean().item()}
        history.append(row)
        if it % 10 == 0 or it == iterations - 1:
            log(f"it {it:4d}  return {row['return']:+.3f}  epv_gain {row['epv_gain']:+.3f} pts  "
                f"penalty {row['penalty']:.3f}  std {row['std']:.2f}")
    return actor, critic, history
