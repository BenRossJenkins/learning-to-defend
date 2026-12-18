"""A learned pass model: who the carrier passes to, and whether the pass arrives.

Trained on real passes at the moment of release, with every player normalized so
the attack runs towards +x. Each of the carrier's teammates is a candidate,
described by geometry that defenders influence (lane cover, separation, being
beyond the last line). A shared scorer plus a softmax over candidates gives the
choice; a classifier on the chosen pass gives completion.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .data import load_events
from .sim import MatchArrays, split_teams

LANE_SPAN = (0.1, 0.9)
CANDIDATE_FEATURES = [
    "distance", "forward", "receiver_x", "receiver_abs_y", "receiver_goal_dist", "lane_min_dist",
    "lane_defenders_2m", "lane_defenders_5m", "separation", "beyond_last_line", "receiver_vx",
    "receiver_speed", "pass_angle", "is_keeper",
]


def pass_dataset(m: MatchArrays) -> dict:
    """Real passes with a known receiver, at the release frame."""
    poss = load_events(m.match_id, "player_possession")
    passes = poss[(poss["end_type"] == "pass") & poss["player_targeted_id"].notna()]
    keep = {k: [] for k in ("att", "att_prev", "dfn", "gk_d", "gk_a", "carrier", "receiver", "success", "frame")}
    for p in passes.itertuples():
        f = int(p.frame_end) - m.frame0
        if not 5 <= f < len(m.ball):
            continue
        teams = split_teams(m, f, int(p.team_id))
        if teams is None:
            continue
        att, dfn = teams
        if np.isnan(m.xy[[f - 5, f]][:, np.r_[att, dfn]]).any():
            continue
        ids = m.player_ids[att]
        carrier, receiver = np.flatnonzero(ids == p.player_id), np.flatnonzero(ids == int(p.player_targeted_id))
        if len(carrier) != 1 or len(receiver) != 1 or carrier[0] == receiver[0]:
            continue
        s = m.sign(np.array([f]), np.array([int(p.team_id)]))[0]
        for key, value in (("att", m.xy[f, att] * s), ("att_prev", m.xy[f - 5, att] * s), ("dfn", m.xy[f, dfn] * s),
                           ("gk_d", m.is_gk[dfn]), ("gk_a", m.is_gk[att]), ("carrier", carrier[0]),
                           ("receiver", receiver[0]), ("success", int(p.pass_outcome == "successful")),
                           ("frame", f)):
            keep[key].append(value)
    out = {k: np.array(v) for k, v in keep.items()}
    out["match_id"] = np.full(len(out["carrier"]), m.match_id)
    return out


def candidate_features(att, att_prev, dfn, gk_d, gk_a, carrier, length: float = 105.0) -> tuple[np.ndarray, np.ndarray]:
    """(N, 11, F) features for every attacker as a pass target from ``carrier``; mask excludes the carrier."""
    N = len(att)
    rows = np.arange(N)
    c = att[rows, carrier]                                                    # (N, 2)
    lane = att - c[:, None]                                                   # (N, 11, 2)
    dist = np.linalg.norm(lane, axis=-1)
    length_sq = np.maximum(dist ** 2, 1e-6)
    rel = dfn[:, None] - c[:, None, None]                                     # (N, 1, 11, 2)
    t = (rel * lane[:, :, None]).sum(-1) / length_sq[..., None]               # (N, 11 cand, 11 def)
    foot = c[:, None, None] + np.clip(t, 0, 1)[..., None] * lane[:, :, None]
    d_lane = np.linalg.norm(dfn[:, None] - foot, axis=-1)
    in_span = (t > LANE_SPAN[0]) & (t < LANE_SPAN[1])
    d_lane = np.where(in_span, d_lane, np.inf)
    separation = np.linalg.norm(att[:, :, None] - dfn[:, None], axis=-1).min(-1)
    outfield_x = np.where(gk_d, -np.inf, dfn[..., 0])
    last_line = outfield_x.max(1)                                             # deepest outfield defender
    vel = (att - att_prev) / 0.5
    goal = np.array([length / 2, 0.0])
    X = np.stack([
        dist, lane[..., 0], att[..., 0], np.abs(att[..., 1]), np.linalg.norm(att - goal, axis=-1),
        np.minimum(d_lane.min(-1), 20.0), (d_lane < 2).sum(-1), (d_lane < 5).sum(-1), separation,
        att[..., 0] - last_line[:, None], vel[..., 0], np.linalg.norm(vel, axis=-1),
        np.abs(np.arctan2(lane[..., 1], lane[..., 0])), gk_a.astype(float),
    ], axis=-1)
    mask = np.ones((N, 11), bool)
    mask[rows, carrier] = False
    return X.astype(np.float32), mask


def carrier_pressure(att, dfn, carrier) -> np.ndarray:
    return np.linalg.norm(dfn - att[np.arange(len(att)), carrier][:, None], axis=-1).min(-1)


class ChoiceModel(nn.Module):
    """Shared candidate scorer; softmax over the carrier's teammates."""

    def __init__(self, n_features: int = len(CANDIDATE_FEATURES), hidden: int = 64):
        super().__init__()
        self.register_buffer("mu", torch.zeros(n_features))
        self.register_buffer("sd", torch.ones(n_features))
        self.net = nn.Sequential(nn.Linear(n_features, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 1))

    def logits(self, X: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        z = self.net((X - self.mu) / self.sd).squeeze(-1)
        return z.masked_fill(~mask, -1e9)

    def probs(self, X: np.ndarray, mask: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return torch.softmax(self.logits(torch.from_numpy(X), torch.from_numpy(mask)), -1).numpy()


def fit_choice(X, mask, y, columns=None, epochs: int = 60, seed: int = 0) -> ChoiceModel:
    """Conditional-logit style training; ``columns`` restricts features (for baselines)."""
    torch.manual_seed(seed)
    cols = list(range(X.shape[-1])) if columns is None else columns
    model = ChoiceModel(len(cols))
    Xt = torch.from_numpy(X[..., cols])
    flat = Xt[torch.from_numpy(mask)]
    model.mu.copy_(flat.mean(0)); model.sd.copy_(flat.std(0) + 1e-6)
    mt, yt = torch.from_numpy(mask), torch.from_numpy(y).long()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)
    for _ in range(epochs):
        for idx in torch.randperm(len(Xt)).split(256):
            loss = nn.functional.cross_entropy(model.logits(Xt[idx], mt[idx]), yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    model.columns = cols
    return model


DEFENDER_FEATURES = ("lane_min_dist", "lane_defenders_2m", "lane_defenders_5m", "separation", "beyond_last_line")
NO_DEF = [i for i, c in enumerate(CANDIDATE_FEATURES) if c not in DEFENDER_FEATURES]


def completion_inputs(X, att, dfn, carrier, target) -> np.ndarray:
    rows = np.arange(len(X))
    return np.column_stack([X[rows, target], carrier_pressure(att, dfn, carrier)])


class Blended:
    """Pass model whose defender effect is shrunk towards no-defender models (weights set by causal calibration)."""

    def __init__(self, choice_full, choice_nodef, comp_full, comp_nodef, w_choice: float, w_complete: float):
        self.cf, self.cn, self.kf, self.kn = choice_full, choice_nodef, comp_full, comp_nodef
        self.w_choice, self.w_complete = w_choice, w_complete

    def choice_probs(self, X, mask) -> np.ndarray:
        with torch.no_grad():
            lf = self.cf.logits(torch.from_numpy(X), torch.from_numpy(mask))
            ln = self.cn.logits(torch.from_numpy(X[..., NO_DEF]), torch.from_numpy(mask))
            return torch.softmax(self.w_choice * lf + (1 - self.w_choice) * ln, -1).numpy()

    def complete_probs(self, Xc) -> np.ndarray:
        return (self.w_complete * self.kf.predict_proba(Xc)[:, 1]
                + (1 - self.w_complete) * self.kn.predict_proba(Xc[:, NO_DEF])[:, 1])
