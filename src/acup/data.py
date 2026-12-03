"""Loading SkillCorner open data for the Analytics Cup.

The competition ships three layers per match, keyed consistently on ``player_id``:
``*_match.json`` (lineups, pitch, periods), ``*_dynamic_events.csv`` (passing
options, possessions, runs, engagements) and ``*_tracking_extrapolated.jsonl``
(10 fps positions for 22 players and the ball).

Point ``SKILLCORNER_DATA`` at the ``data`` directory of a clone of
https://github.com/SkillCorner/opendata, or pass ``root`` explicitly.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_ROOT = Path.home() / "Downloads" / "skillcorner-opendata" / "data"


def data_root(root: str | Path | None = None) -> Path:
    path = Path(root or os.environ.get("SKILLCORNER_DATA", DEFAULT_ROOT))
    if not path.is_dir():
        raise FileNotFoundError(
            f"SkillCorner data directory not found at {path}. Clone "
            "https://github.com/SkillCorner/opendata and set SKILLCORNER_DATA."
        )
    return path


def match_ids(root: str | Path | None = None) -> list[int]:
    return sorted(int(p.name) for p in (data_root(root) / "matches").iterdir() if p.name.isdigit())


@dataclass(frozen=True)
class Match:
    """Match metadata, plus the lookups needed to split players into sides."""

    match_id: int
    pitch_length: float
    pitch_width: float
    team_of: dict[int, int]
    name_of: dict[int, str]
    position_of: dict[int, str]
    home_team_id: int
    away_team_id: int
    team_names: dict[int, str]

    def opponents_of(self, team_id: int) -> set[int]:
        return {p for p, t in self.team_of.items() if t != team_id}


def load_match(match_id: int, root: str | Path | None = None) -> Match:
    path = data_root(root) / "matches" / str(match_id) / f"{match_id}_match.json"
    raw = json.loads(path.read_text())
    players = raw["players"]
    return Match(
        match_id=match_id,
        pitch_length=raw["pitch_length"],
        pitch_width=raw["pitch_width"],
        team_of={p["id"]: p["team_id"] for p in players},
        name_of={p["id"]: p.get("short_name") or p["last_name"] for p in players},
        position_of={p["id"]: p["player_role"]["acronym"] for p in players if p.get("player_role")},
        home_team_id=raw["home_team"]["id"],
        away_team_id=raw["away_team"]["id"],
        team_names={raw["home_team"]["id"]: raw["home_team"]["short_name"],
                    raw["away_team"]["id"]: raw["away_team"]["short_name"]},
    )


def load_events(match_id: int, event_type: str | None = None,
                root: str | Path | None = None) -> pd.DataFrame:
    """Dynamic events for one match, optionally filtered to a single event_type."""
    path = data_root(root) / "matches" / str(match_id) / f"{match_id}_dynamic_events.csv"
    events = pd.read_csv(path, low_memory=False)
    if event_type is not None:
        events = events[events["event_type"] == event_type].copy()
    return events


def load_passing_options(match_id: int, root: str | Path | None = None) -> pd.DataFrame:
    """Passing options with the frame of the passing moment resolved.

    ``peak_passing_option_frame`` is the actual pass frame when the option was
    targeted and an estimate otherwise; it falls back to ``frame_start``.
    """
    options = load_events(match_id, "passing_option", root)
    options["pass_frame"] = (
        options["peak_passing_option_frame"].fillna(options["frame_start"]).astype(int)
    )
    return options


#: Event coordinate columns that come in attacking-direction space, as (x, y) pairs.
EVENT_XY_COLUMNS = [
    ("x_start", "y_start"),
    ("x_end", "y_end"),
    ("player_in_possession_x_start", "player_in_possession_y_start"),
    ("player_in_possession_x_end", "player_in_possession_y_end"),
    ("player_targeted_x_pass", "player_targeted_y_pass"),
    ("player_targeted_x_reception", "player_targeted_y_reception"),
]


def to_pitch_coordinates(events: pd.DataFrame) -> pd.DataFrame:
    """Flip event coordinates from attacking-direction space into absolute pitch space.

    Dynamic events are normalised so the attacking team always plays left to right,
    while tracking is in absolute pitch coordinates. Joining the two without this
    flip silently corrupts every event whose ``attacking_side`` is ``right_to_left``
    — about half of them — because the error is a sign change rather than noise.

    With the flip applied the two layers agree exactly (median residual 0.00 m).
    """
    if "attacking_side" not in events:
        raise KeyError("events must carry 'attacking_side' to be reprojected")

    flipped = events.copy()
    sign = np.where(flipped["attacking_side"].to_numpy() == "left_to_right", 1.0, -1.0)
    for x_column, y_column in EVENT_XY_COLUMNS:
        if x_column in flipped:
            flipped[x_column] = flipped[x_column].to_numpy() * sign
        if y_column in flipped:
            flipped[y_column] = flipped[y_column].to_numpy() * sign
    return flipped


@lru_cache(maxsize=4)
def load_tracking(match_id: int, root: str | Path | None = None) -> pd.DataFrame:
    """Tracking as one row per player-frame.

    Frames where the broadcast showed no pitch carry no ``player_data`` and are
    dropped; roughly a quarter of frames in a match are empty this way. The
    ``is_detected`` flag separates genuinely observed positions from extrapolated
    ones — only about 58% of surviving rows are detected, so callers doing
    positional work should not treat the rest as observation.
    """
    path = data_root(root) / "matches" / str(match_id) / f"{match_id}_tracking_extrapolated.jsonl"
    if path.stat().st_size < 1_000_000:
        raise FileNotFoundError(
            f"{path} is a {path.stat().st_size}-byte Git LFS pointer, not tracking data. "
            "Run: git lfs pull --include='data/matches/*/*_tracking_extrapolated.jsonl'"
        )

    records = []
    with path.open() as handle:
        for line in handle:
            frame = json.loads(line)
            players = frame.get("player_data")
            if not players:
                continue
            ball = frame.get("ball_data") or {}
            for player in players:
                records.append((
                    frame["frame"], frame["period"], player["player_id"],
                    player["x"], player["y"], player["is_detected"],
                    ball.get("x"), ball.get("y"), ball.get("is_detected"),
                ))
    return pd.DataFrame.from_records(records, columns=[
        "frame", "period", "player_id", "x", "y", "is_detected",
        "ball_x", "ball_y", "ball_detected",
    ])


def tracking_by_frame(match_id: int, root: str | Path | None = None) -> dict[int, pd.DataFrame]:
    """Tracking indexed by frame, for point lookups at event moments."""
    tracking = load_tracking(match_id, root)
    return {frame: group for frame, group in tracking.groupby("frame")}
