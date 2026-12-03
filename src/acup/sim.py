"""A data-driven multi-agent environment for defensive positioning.

States come from SkillCorner tracking, normalised so the team in possession
always attacks towards +x. Controlled defenders choose velocities every 0.5 s;
attackers, the ball and uncontrolled defenders replay what really happened
(log replay), so attackers do not yet react to the agents.

The reward is a learned surrogate of SkillCorner's possession EPV, fitted on the
possession start/end moments where SkillCorner publishes it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from .data import data_root, load_events, load_tracking

FRAMES_PER_STEP = 5            # 0.5 s at 10 fps
DT = FRAMES_PER_STEP / 10
GOAL_Y, BOX_DEPTH, BOX_HALF_WIDTH = 0.0, 16.5, 20.16


# --------------------------------------------------------------------------- tracking

@dataclass
class MatchArrays:
    """Wide tracking for one match, indexed by frame - frame0."""

    match_id: int
    frame0: int
    xy: np.ndarray            # (F, P, 2) raw pitch coordinates, NaN when absent
    detected: np.ndarray      # (F, P) bool
    ball: np.ndarray          # (F, 2)
    ball_detected: np.ndarray # (F,)
    period: np.ndarray        # (F,) int, 0 when no data
    player_ids: np.ndarray    # (P,)
    team: np.ndarray          # (P,) team id
    is_gk: np.ndarray         # (P,) bool
    possession: np.ndarray    # (F,) team id in possession, 0 when none
    home_team: int
    home_ltr: dict            # period -> home attacks left-to-right
    length: float
    passes: dict | None = None   # team -> (release frame indices, passer ids); None = SkillCorner events

    def sign(self, frame_idx: np.ndarray, team_id: np.ndarray) -> np.ndarray:
        """+1 when ``team_id`` attacks towards +x at that frame, else -1."""
        home_ltr = np.vectorize(lambda p: self.home_ltr.get(int(p), True))(self.period[frame_idx])
        is_home = team_id == self.home_team
        return np.where(is_home == home_ltr, 1.0, -1.0)


def load_match_arrays(match_id: int, root=None) -> MatchArrays:
    raw = json.loads((data_root(root) / "matches" / str(match_id) / f"{match_id}_match.json").read_text())
    tracking = load_tracking(match_id, root)
    players = raw["players"]
    player_ids = np.array([p["id"] for p in players])
    col = {pid: k for k, pid in enumerate(player_ids)}

    frame0, frame1 = int(tracking["frame"].min()), int(tracking["frame"].max())
    F, P = frame1 - frame0 + 1, len(player_ids)
    xy = np.full((F, P, 2), np.nan)
    detected = np.zeros((F, P), bool)
    fi = tracking["frame"].to_numpy() - frame0
    pi = tracking["player_id"].map(col).to_numpy()
    xy[fi, pi, 0], xy[fi, pi, 1] = tracking["x"].to_numpy(), tracking["y"].to_numpy()
    detected[fi, pi] = tracking["is_detected"].fillna(False).to_numpy(bool)

    per_frame = tracking.drop_duplicates("frame")
    ff = per_frame["frame"].to_numpy() - frame0
    ball = np.full((F, 2), np.nan)
    ball[ff, 0] = per_frame["ball_x"].to_numpy(float)
    ball[ff, 1] = per_frame["ball_y"].to_numpy(float)
    ball_detected = np.zeros(F, bool)
    ball_detected[ff] = per_frame["ball_detected"].fillna(False).to_numpy(bool)
    period = np.zeros(F, int)
    period[ff] = per_frame["period"].to_numpy(int)

    phases = pd.read_csv(data_root(root) / "matches" / str(match_id) / f"{match_id}_phases_of_play.csv")
    possession = np.zeros(F, int)
    for ph in phases.dropna(subset=["team_in_possession_id"]).itertuples():
        a, b = max(int(ph.frame_start) - frame0, 0), min(int(ph.frame_end) - frame0, F - 1)
        possession[a:b + 1] = int(ph.team_in_possession_id)

    return MatchArrays(
        match_id=match_id, frame0=frame0, xy=xy, detected=detected, ball=ball,
        ball_detected=ball_detected, period=period, player_ids=player_ids,
        team=np.array([p["team_id"] for p in players]),
        is_gk=np.array([(p.get("player_role") or {}).get("acronym") == "GK" for p in players]),
        possession=possession, home_team=raw["home_team"]["id"],
        home_ltr={k + 1: side == "left_to_right" for k, side in enumerate(raw["home_team_side"])},
        length=float(raw["pitch_length"]),
    )


def split_teams(m: MatchArrays, f: int, team_id: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Column indices of the 11 attackers and 11 defenders on the pitch at frame index f."""
    present = ~np.isnan(m.xy[f, :, 0])
    att = np.where(present & (m.team == team_id))[0]
    dfn = np.where(present & (m.team != team_id))[0]
    if len(att) != 11 or len(dfn) != 11:
        return None
    return att, dfn


# --------------------------------------------------------------------------- features

FEATURES = [
    "ball_x", "ball_abs_y", "ball_goal_dist",
    "def_within_5", "def_within_10", "def_within_15", "nearest_def_to_ball", "def_goal_side",
    "line_height", "ball_to_line", "def_spread_x", "def_spread_y", "def_in_box",
    "att_ahead", "att_free_ahead", "att_free_final_third", "att_in_box",
    "top_att_x", "top_att_marking", "open_lanes", "open_lanes_ahead", "best_open_target_x",
]
BALL_ONLY = ["ball_x", "ball_abs_y", "ball_goal_dist"]


def features(att: np.ndarray, dfn: np.ndarray, gk: np.ndarray, ball: np.ndarray, length: float) -> np.ndarray:
    """Position features for a batch of normalised states (attack towards +x).

    att, dfn: (N, 11, 2); gk: (N, 11) bool marking the defending goalkeeper; ball: (N, 2).
    """
    half = length / 2
    goal = np.array([half, GOAL_Y])
    bx, by = ball[:, 0], ball[:, 1]
    out = dfn.copy()
    out[gk] = np.nan                                     # outfield defenders only

    d_ball = np.linalg.norm(dfn - ball[:, None], axis=2)
    d_out = np.linalg.norm(out - ball[:, None], axis=2)
    line = np.nanmax(out[..., 0], axis=1)                # deepest outfield defender
    in_box = lambda p: (p[..., 0] > half - BOX_DEPTH) & (np.abs(p[..., 1]) < BOX_HALF_WIDTH)

    att_def = np.linalg.norm(att[:, :, None] - dfn[:, None], axis=3)   # (N, 11 att, 11 def)
    marking = att_def.min(axis=2)
    ahead = att[..., 0] > bx[:, None]

    # Passing lanes from the ball to every attacker except the carrier (nearest to ball).
    lane = att - ball[:, None]                                          # (N, 11, 2)
    length_sq = np.maximum((lane ** 2).sum(-1), 1e-6)
    rel = dfn[:, None] - ball[:, None, None]                            # (N, 1, 11, 2)
    t = (rel * lane[:, :, None]).sum(-1) / length_sq[..., None]         # (N, 11, 11)
    foot = ball[:, None, None] + np.clip(t, 0, 1)[..., None] * lane[:, :, None]
    dist = np.linalg.norm(dfn[:, None] - foot, axis=3)
    covered = ((t > 0.1) & (t < 0.9) & (dist < 2.0)).any(axis=2)
    carrier = np.linalg.norm(lane, axis=2).argmin(axis=1)
    is_target = np.ones_like(covered)
    is_target[np.arange(len(att)), carrier] = False
    open_lane = is_target & ~covered
    open_x = np.where(open_lane, att[..., 0], -np.inf).max(axis=1)

    top = att[..., 0].argmax(axis=1)
    rows = np.arange(len(att))
    return np.column_stack([
        bx, np.abs(by), np.linalg.norm(ball - goal, axis=1),
        (d_ball < 5).sum(1), (d_ball < 10).sum(1), (d_ball < 15).sum(1), d_ball.min(1),
        (dfn[..., 0] > bx[:, None]).sum(1),
        half - line, line - bx, np.nanstd(out[..., 0], 1), np.nanstd(out[..., 1], 1), in_box(dfn).sum(1),
        ahead.sum(1), (ahead & (marking > 5)).sum(1),
        ((att[..., 0] > half - 35) & (marking > 4)).sum(1), in_box(att).sum(1),
        att[rows, top, 0], marking[rows, top],
        open_lane.sum(1), (open_lane & ahead).sum(1), np.maximum(open_x, bx),
    ])


# --------------------------------------------------------------------------- EPV surrogate

def normalised_state(m: MatchArrays, f: int, team_id: int):
    teams = split_teams(m, f, team_id)
    if teams is None or np.isnan(m.ball[f]).any():
        return None
    att, dfn = teams
    s = m.sign(np.array([f]), np.array([team_id]))[0]
    return (m.xy[f, att] * s, m.xy[f, dfn] * s, m.is_gk[dfn], m.ball[f] * s)


def epv_training_set(m: MatchArrays, root=None) -> pd.DataFrame:
    """One row per possession start/end with a published EPV and a full tracked state."""
    poss = load_events(m.match_id, "player_possession", root)
    rows = []
    for e in poss.itertuples():
        for frame, target in ((e.frame_start, e.possession_epv_for_start), (e.frame_end, e.possession_epv_for_end)):
            f = int(frame) - m.frame0
            if pd.isna(target) or not 0 <= f < len(m.ball):
                continue
            state = normalised_state(m, f, int(e.team_id))
            if state is not None:
                rows.append((f, int(e.team_id), e.phase_index, float(target), *state))
    frame = pd.DataFrame(rows, columns=["f", "team_id", "phase", "epv", "att", "dfn", "gk", "ball"])
    X = features(np.stack(frame["att"]), np.stack(frame["dfn"]), np.stack(frame["gk"]),
                 np.stack(frame["ball"]), m.length)
    return pd.concat([frame[["f", "team_id", "phase", "epv"]], pd.DataFrame(X, columns=FEATURES)], axis=1)


OUTCOMES = {"shot_10s": 100, "danger_pass_3s": 30}   # label name -> window in frames


def outcome_frames(match_id: int, outcome: str, root=None) -> dict[int, np.ndarray]:
    """Sorted event frames per team for an outcome label."""
    events = load_events(match_id, root=root)
    poss = events[events["event_type"] == "player_possession"]
    if outcome == "shot_10s":
        hits = poss.loc[poss["end_type"] == "shot", ["team_id", "frame_end"]]
    elif outcome == "danger_pass_3s":
        opts = events[(events["event_type"] == "passing_option")
                      & events["dangerous"].eq(True) & events["received"].eq(True)]
        breaks = poss[(poss["pass_outcome"] == "successful")
                      & (poss["last_line_break"].eq(True) | poss["second_last_line_break"].eq(True))]
        hits = pd.concat([opts[["team_id", "frame_end"]], breaks[["team_id", "frame_end"]]])
    else:
        raise ValueError(outcome)
    return {int(team): np.sort(g["frame_end"].to_numpy()) for team, g in hits.groupby("team_id")}


def danger_training_set(m: MatchArrays, outcome: str = "shot_10s", stride: int = 5, root=None) -> pd.DataFrame:
    """In-possession frames labelled 1 if the outcome happens for the team in possession within its window."""
    window = OUTCOMES[outcome]
    frames_by_team = outcome_frames(m.match_id, outcome, root)
    rows = []
    for f in range(0, len(m.ball), stride):
        team_id = int(m.possession[f])
        if team_id == 0:
            continue
        state = normalised_state(m, f, team_id)
        if state is None:
            continue
        t = f + m.frame0
        frames = frames_by_team.get(team_id, np.array([]))
        k = np.searchsorted(frames, t, side="right")
        label = int(k < len(frames) and frames[k] <= t + window)
        rows.append((f, team_id, label, *state))
    frame = pd.DataFrame(rows, columns=["f", "team_id", "label", "att", "dfn", "gk", "ball"])
    X = features(np.stack(frame["att"]), np.stack(frame["dfn"]), np.stack(frame["gk"]),
                 np.stack(frame["ball"]), m.length)
    return pd.concat([frame[["f", "team_id", "label"]], pd.DataFrame(X, columns=FEATURES)], axis=1)


class ProbaModel:
    """Expose a classifier's positive-class probability as ``predict`` for the environment."""

    def __init__(self, classifier):
        self.classifier = classifier

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classifier.predict_proba(X)[:, 1]


def fit_danger(train: pd.DataFrame) -> ProbaModel:
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=100,
                                         l2_regularization=1.0, random_state=0)
    return ProbaModel(clf.fit(train[FEATURES].to_numpy(), train["label"].to_numpy()))


def _regressor() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=20,
                                         l2_regularization=1.0, random_state=0)


def fit_epv(train: pd.DataFrame, cv: bool = True) -> tuple[HistGradientBoostingRegressor, dict]:
    """Fit the surrogate; optionally report grouped-CV R^2 for full vs ball-only features."""
    report = {}
    for name, cols in ((("full", FEATURES), ("ball_only", BALL_ONLY)) if cv else ()):
        pred = np.zeros(len(train))
        for a, b in GroupKFold(5).split(train, groups=train["phase"]):
            model = _regressor().fit(train.iloc[a][cols].to_numpy(), train.iloc[a]["epv"].to_numpy())
            pred[b] = model.predict(train.iloc[b][cols].to_numpy())
        resid = ((train["epv"] - pred) ** 2).sum()
        report[f"cv_r2_{name}"] = 1 - resid / ((train["epv"] - train["epv"].mean()) ** 2).sum()
    return _regressor().fit(train[FEATURES].to_numpy(), train["epv"].to_numpy()), report


# --------------------------------------------------------------------------- episodes

@dataclass
class Episodes:
    """Real trajectories for a batch of episode starts, in normalised coordinates."""

    att: np.ndarray        # (E, H+2, 11, 2) index k+1 is step k; index 0 is 0.5 s before start
    dfn: np.ndarray        # (E, H+2, 11, 2) same indexing
    ball: np.ndarray       # (E, H+1, 2)
    gk: np.ndarray         # (E, 11)
    ctrl: np.ndarray       # (E, K) defender slots controlled by agents
    phase_key: np.ndarray  # (E,) for train/eval splitting
    start_f: np.ndarray    # (E,)

    def __len__(self) -> int:
        return len(self.att)

    def subset(self, idx: np.ndarray) -> "Episodes":
        return Episodes(*(getattr(self, k)[idx] for k in self.__dataclass_fields__))

    @staticmethod
    def concat(parts: list["Episodes"]) -> "Episodes":
        return Episodes(*(np.concatenate([getattr(p, k) for p in parts]) for k in Episodes.__dataclass_fields__))


def build_episodes(m: MatchArrays, horizon: int, n_agents: int, stride: int = 5) -> Episodes:
    out = {k: [] for k in Episodes.__dataclass_fields__}
    for f in range(FRAMES_PER_STEP, len(m.ball) - horizon * FRAMES_PER_STEP, stride):
        team_id = m.possession[f]
        if team_id == 0 or not m.ball_detected[f]:
            continue
        window = np.arange(f - FRAMES_PER_STEP, f + horizon * FRAMES_PER_STEP + 1, FRAMES_PER_STEP)
        if (m.possession[f:f + horizon * FRAMES_PER_STEP + 1] != team_id).any():
            continue
        teams = split_teams(m, f, team_id)
        if teams is None:
            continue
        att, dfn = teams
        if np.isnan(m.xy[window][:, np.r_[att, dfn]]).any() or np.isnan(m.ball[window]).any():
            continue
        s = m.sign(np.array([f]), np.array([team_id]))[0]
        gk = m.is_gk[dfn]
        ball0 = m.ball[f] * s
        dist = np.linalg.norm(m.xy[f, dfn] * s - ball0, axis=1)
        dist[gk | ~m.detected[f, dfn]] = np.inf                 # agents: detected outfield only
        ctrl = np.argsort(dist)[:n_agents]
        if np.isinf(dist[ctrl]).any():
            continue
        out["att"].append(m.xy[window][:, att] * s)
        out["dfn"].append(m.xy[window][:, dfn] * s)
        out["ball"].append(m.ball[window[1:]] * s)
        out["gk"].append(gk)
        out["ctrl"].append(ctrl)
        out["phase_key"].append(f"{team_id}_{np.searchsorted(np.flatnonzero(np.diff(m.possession) != 0), f)}")
        out["start_f"].append(f)
    return Episodes(**{k: np.stack(v) if k not in ("phase_key", "start_f") else np.array(v)
                       for k, v in out.items()})


# --------------------------------------------------------------------------- environment

MAX_SPEED, MAX_DV = 8.0, 3.0     # m/s, and m/s change per 0.5 s step (6 m/s^2)


class DefendingEnv:
    """Vectorised rollout of controlled defenders against log-replayed play.

    ``reset(idx)`` starts a batch of episodes; positions/velocities are in
    ``self.pos`` / ``self.vel`` and the replayed attack is read from ``self.ep``.
    """

    def __init__(self, episodes: Episodes, epv_model, length: float):
        self.all, self.model, self.length = episodes, epv_model, length
        self.horizon = episodes.ball.shape[1] - 1
        real = [self.model.predict(features(episodes.att[:, k + 1], episodes.dfn[:, k + 1], episodes.gk,
                                            episodes.ball[:, k], length))
                for k in range(self.horizon + 1)]
        self.all_real_epv = np.stack(real, axis=1)                       # (E, H+1)

    def epv(self, att, dfn, ball) -> np.ndarray:
        return self.model.predict(features(att, dfn, self.ep.gk, ball, self.length))

    def reset(self, idx: np.ndarray):
        self.ep, self.real_epv = self.all.subset(idx), self.all_real_epv[idx]
        self.pos = self.ep.dfn[:, 1].copy()                              # (B, 11, 2)
        self.vel = (self.ep.dfn[:, 1] - self.ep.dfn[:, 0]) / DT
        self.k = 0

    def attack(self, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Replayed attackers, attacker velocities and ball at step k."""
        att = self.ep.att[:, k + 1]
        return att, (att - self.ep.att[:, k]) / DT, self.ep.ball[:, k]

    def step(self, action: np.ndarray):
        """action: (E, K, 2) desired velocities for controlled defenders."""
        E = len(self.ep)
        rows = np.arange(E)[:, None]
        k = self.k
        desired = action.copy()
        prev = self.vel[rows, self.ep.ctrl]
        dv = desired - prev
        dv *= np.minimum(1.0, MAX_DV / np.maximum(np.linalg.norm(dv, axis=-1, keepdims=True), 1e-9))
        v = prev + dv
        v *= np.minimum(1.0, MAX_SPEED / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9))

        nxt = self.ep.dfn[:, k + 2].copy()                               # uncontrolled: replay
        nxt[rows, self.ep.ctrl] = self.pos[rows, self.ep.ctrl] + v * DT
        new_vel = (self.ep.dfn[:, k + 2] - self.ep.dfn[:, k + 1]) / DT
        new_vel[rows, self.ep.ctrl] = v
        self.pos, self.vel, self.k = nxt, new_vel, k + 1

        sim = self.epv(self.ep.att[:, k + 2], self.pos, self.ep.ball[:, k + 1])
        reward = -100.0 * (sim - self.real_epv[:, k + 1])                # EPV points below real
        return reward, sim, v
