"""Load any provider's tracking through kloppy into the simulator's MatchArrays.

    from kloppy import sportec
    from acup.kloppy_io import from_kloppy
    m = from_kloppy(sportec.load_tracking(...), events=sportec.load_event(...))

Positions are converted to meters from the pitch center, with the home team attacking +x
all match, and resampled to 10 Hz. Possession comes from each frame's ``ball_owning_team``.
Passes, needed for the reactive ball, come from an optional kloppy EventDataset; without
them the ball replays the recording.
"""

from __future__ import annotations

import numpy as np
from kloppy.domain import EventDataset, Orientation, PositionType, Provider, TrackingDataset

from .sim import MatchArrays

HZ = 10


def _is_gk(player) -> bool:
    pos = player.starting_position
    if pos is None and player.positions is not None:
        pos = player.positions.value_at(player.positions.items[0][0]) if player.positions.items else None
    return pos is not None and pos.is_subtype_of(PositionType.Goalkeeper)


def _period_offsets(periods) -> dict[int, int]:
    """Start index of each period on one 10 Hz timeline, with a 10 s gap between periods."""
    offsets, at = {}, 0
    for p in sorted(periods, key=lambda p: p.id):
        offsets[p.id] = at
        at += int(round((p.end_timestamp - p.start_timestamp).total_seconds() * HZ)) + 1 + 10 * HZ
    return offsets


def from_kloppy(dataset: TrackingDataset, events: EventDataset | None = None, match_id: int = 0) -> MatchArrays:
    """Convert a kloppy TrackingDataset (and optionally its EventDataset) into MatchArrays."""
    length = float(dataset.metadata.pitch_dimensions.pitch_length or 105.0)
    ds = dataset.transform(to_coordinate_system=Provider.SKILLCORNER, to_orientation=Orientation.STATIC_HOME_AWAY)

    home, away = ds.metadata.teams
    team_num = {home.team_id: 1, away.team_id: 2}
    players = [p for t in (home, away) for p in t.players]
    col = {p.player_id: k for k, p in enumerate(players)}

    offsets = _period_offsets(ds.metadata.periods)
    rel = lambda period, ts: offsets[period.id] + int(round(ts.total_seconds() * HZ))   # ts: time since period start
    idx = np.array([rel(f.period, f.timestamp) for f in ds.frames])
    F, P = int(idx.max()) + 1, len(players)

    xy = np.full((F, P, 2), np.nan)
    ball = np.full((F, 2), np.nan)
    period = np.zeros(F, int)
    possession = np.zeros(F, int)
    for i, f in zip(idx, ds.frames):          # later frames in the same 0.1 s bin overwrite earlier ones
        period[i] = f.period.id
        if f.ball_coordinates is not None and f.ball_coordinates.x is not None:
            ball[i] = f.ball_coordinates.x, f.ball_coordinates.y
        if f.ball_owning_team is not None:
            possession[i] = team_num[f.ball_owning_team.team_id]
        for p, d in f.players_data.items():
            if d.coordinates is not None and p.player_id in col:
                xy[i, col[p.player_id]] = d.coordinates.x, d.coordinates.y

    passes = {}
    if events is not None:
        rows = [(rel(e.period, e.timestamp), team_num[e.team.team_id], col[e.player.player_id])
                for e in events.filter("pass") if e.team is not None and e.player is not None
                and e.player.player_id in col and e.period.id in offsets]
        for team in (1, 2):
            r = sorted((f, pid) for f, t, pid in rows if t == team)
            passes[team] = (np.array([f for f, _ in r], int), np.array([pid for _, pid in r], int))

    return MatchArrays(
        match_id=match_id, frame0=0, xy=xy, detected=~np.isnan(xy[..., 0]), ball=ball,
        ball_detected=~np.isnan(ball[:, 0]), period=period, player_ids=np.arange(P),
        team=np.array([team_num[p.team.team_id] for p in players]), is_gk=np.array([_is_gk(p) for p in players]),
        possession=possession, home_team=1, home_ltr={p.id: True for p in ds.metadata.periods},
        length=length, passes=passes,
    )
