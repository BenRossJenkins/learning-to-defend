"""Per-defender geometry for each passing option.

SkillCorner's ``passing_option`` rows say that an option existed, how completable
it was (``xpass_completion``) and how dangerous it would be (``xthreat``), but
never say *which defender* was responsible for covering it. This module recovers
the geometry that a defender-level answer needs: for every option, where each
defending player stood relative to the passing lane and to the receiver.

Distances are in metres on SkillCorner's pitch frame (origin at the centre spot,
x along the long axis).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import Match, load_passing_options, load_tracking

# Columns carried through from the source events so downstream work can model
# and validate without re-reading the 300-column CSV.
OPTION_COLUMNS = [
    "event_id", "match_id", "period", "pass_frame", "team_id",
    "player_id", "player_name", "player_in_possession_id",
    "xpass_completion", "xthreat", "passing_option_score",
    "dangerous", "difficult_pass_target", "targeted", "received",
    "separation_start", "fully_extrapolated",
]


def lane_geometry(
    defenders: np.ndarray, carrier: np.ndarray, receiver: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Distance from each defender to the carrier->receiver segment, and position along it.

    Returns ``(distance, t)`` where ``t`` is the projection parameter: 0 at the
    carrier, 1 at the receiver. Values outside [0, 1] mean the defender is behind
    the carrier or beyond the receiver, so they do not block the lane even when
    the perpendicular distance is small — callers should filter on ``t``.
    """
    lane = receiver - carrier
    length_sq = float(lane @ lane)
    if length_sq == 0.0:
        return np.linalg.norm(defenders - carrier, axis=1), np.zeros(len(defenders))

    t = ((defenders - carrier) @ lane) / length_sq
    foot = carrier + np.clip(t, 0.0, 1.0)[:, None] * lane
    return np.linalg.norm(defenders - foot, axis=1), t


def defender_features(match: Match, match_id: int, root=None, frame_offset: int = 0) -> pd.DataFrame:
    """One row per (passing option, defending player).

    Each row carries that defender's distance to the passing lane, their position
    along it, their distance to the receiver and to the carrier, and whether their
    position at that frame was observed or extrapolated.

    ``frame_offset`` shifts the geometry relative to the passing moment; a negative
    value (e.g. -5 = 0.5 s earlier) measures positioning before the passer commits.
    """
    options = load_passing_options(match_id, root)
    tracking = load_tracking(match_id, root)

    frames = {
        frame: group for frame, group in
        tracking.groupby("frame")[["player_id", "x", "y", "is_detected"]]
    }

    rows = []
    for option in options.itertuples(index=False):
        frame = frames.get(option.pass_frame + frame_offset)
        if frame is None:
            continue

        positions = dict(zip(frame["player_id"], zip(frame["x"], frame["y"])))
        carrier_xy = positions.get(option.player_in_possession_id)
        receiver_xy = positions.get(option.player_id)
        if carrier_xy is None or receiver_xy is None:
            continue

        defending = frame[[match.team_of.get(p) != option.team_id for p in frame["player_id"]]]
        if defending.empty:
            continue

        defenders = defending[["x", "y"]].to_numpy(dtype=float)
        carrier = np.asarray(carrier_xy, dtype=float)
        receiver = np.asarray(receiver_xy, dtype=float)

        lane_dist, lane_t = lane_geometry(defenders, carrier, receiver)
        rows.append(pd.DataFrame({
            "event_id": option.event_id,
            "defender_id": defending["player_id"].to_numpy(),
            "defender_detected": defending["is_detected"].to_numpy(),
            "lane_distance": lane_dist,
            "lane_t": lane_t,
            "distance_to_receiver": np.linalg.norm(defenders - receiver, axis=1),
            "distance_to_carrier": np.linalg.norm(defenders - carrier, axis=1),
        }))

    if not rows:
        return pd.DataFrame()

    features = pd.concat(rows, ignore_index=True)
    features["blocks_lane"] = features["lane_t"].between(0.0, 1.0)
    return features.merge(options[OPTION_COLUMNS], on="event_id", how="left")


def option_summary(features: pd.DataFrame, lane_radius: float = 3.0) -> pd.DataFrame:
    """Collapse per-defender geometry to one row per passing option.

    ``lane_radius`` is the corridor half-width, in metres, within which a defender
    counts as contesting the lane.
    """
    in_lane = features["blocks_lane"]
    contesting = in_lane & (features["lane_distance"] < lane_radius)

    summary = features.assign(_contesting=contesting).groupby("event_id").agg(
        n_lane_defenders=("_contesting", "sum"),
        nearest_lane_distance=("lane_distance", lambda s: s[in_lane.loc[s.index]].min()),
        nearest_to_receiver=("distance_to_receiver", "min"),
        defenders_detected=("defender_detected", "mean"),
    )

    columns = [c for c in OPTION_COLUMNS if c != "event_id"]
    return summary.join(features.groupby("event_id")[columns].first())
