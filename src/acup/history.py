"""History features: the last 3 s of play, shared by the reward model and the history test."""

import numpy as np

from acup.mappo import agent_obs
from acup.sim import features, load_match_arrays, outcome_frames, split_teams

LAGS = (10, 20, 30)           # history at 1, 2, 3 s (frames)
STEP, K = 5, 5
ATTACK = ["att_ahead", "att_free_ahead", "att_free_final_third", "att_in_box", "top_att_x"]
HIST_ATTACK = ["ball_vx", "ball_vy", "ball_speed", "ball_dx_2s", "ball_dy_2s",
               "att_mean_vx", "att_top3_vx", "att_max_speed"]
HIST_DEFENCE = ["def_mean_vx", "def_mean_speed", "closing_speed", "line_change_2s", "spread_x_change_2s",
                "spread_y_change_2s"]


def history_features(att, dfn, gk, ball, att_p, dfn_p, ball_p, dfn_2s, ball_2s) -> np.ndarray:
    """Dynamics over the last 0.5 s / 2 s, normalised attack-towards-+x. Inputs batched (N, ...)."""
    bv = (ball - ball_p) / 0.5
    av = (att - att_p) / 0.5
    dv = (dfn - dfn_p) / 0.5
    out = dfn.copy(); out[gk] = np.nan
    out2 = dfn_2s.copy(); out2[gk] = np.nan
    top3 = np.argsort(-att[..., 0], axis=1)[:, :3]
    nearest = np.linalg.norm(dfn - ball[:, None], axis=2).argmin(1)
    rows = np.arange(len(att))
    d_now = np.linalg.norm(dfn[rows, nearest] - ball, axis=1)
    d_prev = np.linalg.norm(dfn_p[rows, nearest] - ball_p, axis=1)
    return np.column_stack([
        bv[:, 0], bv[:, 1], np.linalg.norm(bv, axis=1), (ball - ball_2s)[:, 0], (ball - ball_2s)[:, 1],
        av[..., 0].mean(1), np.take_along_axis(av[..., 0], top3, 1).mean(1), np.linalg.norm(av, axis=2).max(1),
        np.nanmean(np.where(gk, np.nan, dv[..., 0]), 1), np.nanmean(np.where(gk, np.nan, np.linalg.norm(dv, axis=2)), 1),
        (d_prev - d_now) / 0.5,
        np.nanmax(out[..., 0], 1) - np.nanmax(out2[..., 0], 1),
        np.nanstd(out[..., 0], 1) - np.nanstd(out2[..., 0], 1),
        np.nanstd(out[..., 1], 1) - np.nanstd(out2[..., 1], 1),
    ])


def agent_history(dfn_hist, att_hist, ball_hist, ctrl) -> np.ndarray:
    """(N, K, 42): own, ball, 3 nearest attackers and 2 nearest teammates at each lag, relative to me now."""
    N = len(ctrl)
    rows = np.arange(N)[:, None]
    now_d, now_a = dfn_hist[:, 0], att_hist[:, 0]                             # (N, lag, 11, 2) inputs
    me = now_d[rows, ctrl]                                                    # (N, K, 2)
    near_att = np.argsort(np.linalg.norm(now_a[:, None] - me[:, :, None], axis=-1), axis=2)[:, :, :3]
    near_mate = np.argsort(np.linalg.norm(now_d[:, None] - me[:, :, None], axis=-1), axis=2)[:, :, 1:3]
    parts = []
    for lag in range(1, len(LAGS) + 1):
        d, a, b = dfn_hist[:, lag], att_hist[:, lag], ball_hist[:, lag]
        parts += [d[rows, ctrl] - me, b[:, None] - me]
        parts += [np.take_along_axis(np.broadcast_to(a[:, None], (N, ctrl.shape[1], 11, 2)), near_att[..., None], 2)
                  .reshape(N, ctrl.shape[1], -1) - np.tile(me, 3)]
        parts += [np.take_along_axis(np.broadcast_to(d[:, None], (N, ctrl.shape[1], 11, 2)), near_mate[..., None], 2)
                  .reshape(N, ctrl.shape[1], -1) - np.tile(me, 2)]
    return (np.concatenate(parts, axis=-1) / 20.0).astype(np.float32)


def danger_samples(match_id: int) -> dict:
    """Moments every 0.5 s with 3 s of clean history: positions at +0.5 s, now and each lag, plus the danger label."""
    m = load_match_arrays(match_id)
    danger = outcome_frames(match_id, "danger_pass_3s")
    need = [0, STEP] + list(LAGS)                     # offsets back in time; plus +STEP forward
    S = {k: [] for k in ("att", "dfn", "gk", "ball", "label", "ctrl", "target")}
    for f in range(max(LAGS), len(m.ball) - STEP, STEP):
        team = int(m.possession[f])
        if team == 0 or not m.ball_detected[f] or len(set(m.period[[f - max(LAGS), f + STEP]])) > 1:
            continue
        teams = split_teams(m, f, team)
        if teams is None:
            continue
        att, dfn = teams
        frames = np.array([f + STEP] + [f - o for o in need])           # future, now, -0.5 s, -1, -2, -3 s
        cols = np.r_[att, dfn]
        if np.isnan(m.xy[frames][:, cols]).any() or np.isnan(m.ball[frames]).any():
            continue
        s = m.sign(np.array([f]), np.array([team]))[0]
        gk = m.is_gk[dfn]
        dist = np.linalg.norm(m.xy[f, dfn] * s - m.ball[f] * s, axis=1)
        dist[gk | ~m.detected[f, dfn]] = np.inf
        ctrl = np.argsort(dist)[:K]
        if np.isinf(dist[ctrl]).any():
            continue
        S["att"].append(m.xy[frames][:, att] * s)
        S["dfn"].append(m.xy[frames][:, dfn] * s)
        S["ball"].append(m.ball[frames] * s)
        S["gk"].append(gk)
        S["ctrl"].append(ctrl)
        t = f + m.frame0
        d = danger.get(team, np.array([]))
        S["label"].append(int(((d > t) & (d <= t + 30)).any()))
    out = {k: np.stack(v) for k, v in S.items() if k != "target"}
    out["match_id"] = np.full(len(out["label"]), match_id)
    return out


def build(data: dict) -> dict:
    """Index 0 = +0.5 s (future), 1 = now, 2 = -0.5 s, 3.. = LAGS."""
    att, dfn, ball, gk, ctrl = data["att"], data["dfn"], data["ball"], data["gk"], data["ctrl"]
    N = len(att)
    rows = np.arange(N)[:, None]
    snap = features(att[:, 1], dfn[:, 1], gk, ball[:, 1], 105.0)
    hist = history_features(att[:, 1], dfn[:, 1], gk, ball[:, 1], att[:, 2], dfn[:, 2], ball[:, 2],
                            dfn[:, 4], ball[:, 4])
    obs = agent_obs(dfn[:, 1], (dfn[:, 1] - dfn[:, 2]) / 0.5, att[:, 1], (att[:, 1] - att[:, 2]) / 0.5,
                    ball[:, 1], ctrl, 0, 6)
    lag_idx = [1] + [3 + j for j in range(len(LAGS))]
    ahist = agent_history(dfn[:, lag_idx], att[:, lag_idx], ball[:, lag_idx], ctrl)
    target = ((dfn[:, 0] - dfn[:, 1]) / 0.5)[rows, ctrl].astype(np.float32)
    return {"snap": snap, "hist": hist, "obs": obs, "ahist": ahist, "target": target,
            "label": data["label"], "match_id": data["match_id"]}
