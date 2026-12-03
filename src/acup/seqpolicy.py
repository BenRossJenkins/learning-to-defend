"""History-aware player policies: a causal transformer over (state, action) tokens.

Each player's last K steps (0.5 s each) are interleaved as [s1, a1, s2, a2, ...];
the action at step t is predicted from every token up to s_t, so the model sees
the build-up but never the future. Used as the behaviour model for both teams,
as the realism anchor, and as the RL actor.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .mappo import VEL_SCALE, agent_obs
from .sim import DT

TIME_COL = 72          # agent_obs time feature; positions come from the model's own embeddings
CONTEXT = 8            # steps of context (current step + 3.5 s of history)


class CausalPolicy(nn.Module):
    def __init__(self, obs_dim: int = 73, act_dim: int = 2, d: int = 128, layers: int = 3, heads: int = 4,
                 context: int = CONTEXT, dropout: float = 0.1):
        super().__init__()
        self.embed_obs, self.embed_act = nn.Linear(obs_dim, d), nn.Linear(act_dim, d)
        self.embed_t = nn.Embedding(context, d)
        self.norm = nn.LayerNorm(d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Linear(d, act_dim)
        self.log_std = nn.Parameter(torch.zeros(act_dim))       # m/s, for the Gaussian policy

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """obs (B,T,D), act (B,T,2) in units of VEL_SCALE -> predicted actions (B,T,2), same units."""
        B, T, _ = obs.shape
        t = self.embed_t(torch.arange(T, device=obs.device))
        tokens = torch.stack([self.embed_obs(obs) + t, self.embed_act(act) + t], dim=2).reshape(B, 2 * T, -1)
        mask = nn.Transformer.generate_square_subsequent_mask(2 * T, device=obs.device)
        h = self.encoder(self.norm(tokens), mask=mask, is_causal=True)
        return self.head(h[:, 0::2])

    def mean_last(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """Mean action for the last step of each window, in m/s."""
        return self.forward(obs, act)[:, -1] * VEL_SCALE

    def dist_last(self, obs: torch.Tensor, act: torch.Tensor) -> torch.distributions.Normal:
        return torch.distributions.Normal(self.mean_last(obs, act), self.log_std.exp())


def windows(own: np.ndarray, opp: np.ndarray, ball: np.ndarray, ctrl: np.ndarray, end: int,
            context: int = CONTEXT, mask_current_action: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Per-agent (obs, action) windows ending at array index ``end`` (the current step).

    own/opp: (B, S, 11, 2) positions on a 0.5 s grid; ball (B, S, 2); ctrl (B, A) slots in ``own``.
    Index j-1 must exist for every step j in the window (it gives the velocity).
    Returns obs (B*A, context, 73) and actions (B*A, context, 2) in units of VEL_SCALE.
    """
    B, A = ctrl.shape
    rows = np.arange(B)[:, None]
    obs, act = [], []
    for j in range(end - context + 1, end + 1):
        o = agent_obs(own[:, j], (own[:, j] - own[:, j - 1]) / DT, opp[:, j], (opp[:, j] - opp[:, j - 1]) / DT,
                      ball[:, j], ctrl, 0, 6)
        o[..., TIME_COL] = 0.0
        obs.append(o)
        if j + 1 < own.shape[1] and not (mask_current_action and j == end):
            act.append(((own[:, j + 1] - own[:, j]) / DT)[rows, ctrl])
        else:
            act.append(np.zeros((B, A, 2)))
    obs = np.stack(obs, axis=2).reshape(B * A, context, -1).astype(np.float32)
    act = (np.stack(act, axis=2).reshape(B * A, context, 2) / VEL_SCALE).astype(np.float32)
    return obs, act


def train_bc(obs: np.ndarray, act: np.ndarray, valid: tuple[np.ndarray, np.ndarray], device,
             epochs: int = 5, batch: int = 256, lr: float = 3e-4, seed: int = 0, log=print) -> tuple[CausalPolicy, dict]:
    """Teacher-forced imitation on full windows; sigma is the held-out residual at the last step."""
    torch.manual_seed(seed)
    model = CausalPolicy().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    X, Y = torch.from_numpy(obs), torch.from_numpy(act)
    steps = epochs * ((len(X) + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    model.train()
    for epoch in range(epochs):
        total = 0.0
        for idx in torch.randperm(len(X)).split(batch):
            o, a = X[idx].to(device), Y[idx].to(device)
            loss = (model(o, a) - a).pow(2).mean()
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.25)
            opt.step(); sched.step()
            total += loss.item() * len(idx)
        log(f"    epoch {epoch + 1}/{epochs}  train MSE {total / len(X) * VEL_SCALE ** 2:.3f} (m/s)^2")
    model.eval()
    with torch.no_grad():
        vo, va = (torch.from_numpy(x).to(device) for x in valid)
        pred = torch.cat([model(vo[i:i + 4096], va[i:i + 4096]) for i in range(0, len(vo), 4096)])
        resid = (pred[:, -1] - va[:, -1]) * VEL_SCALE
        model.log_std.data = resid.std(0).log()
        keep = (vo[:, -1, 70:72] * VEL_SCALE - va[:, -1] * VEL_SCALE).pow(2).mean().item()
    return model, {"valid_mse_last": resid.pow(2).mean().item(), "keep_velocity_mse": keep,
                   "sigma": resid.std(0).tolist()}
