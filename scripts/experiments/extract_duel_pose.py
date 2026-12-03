"""Extract body pose around every on-ball engagement in the two pose matches.

Streams the Hugging Face archives (data/bodypose/raw/<match>.jsonl.zip) and keeps
only frames within 1 s of an engagement, only for the engaging defender and the
ball carrier. Output: outputs/duel_pose_<match>.parquet, one row per
(engagement, pose frame, role) with every joint's x/y/z/error as columns, plus the ball.

Usage: python scripts/experiments/extract_duel_pose.py <match_id>
"""

import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from acup.data import data_root, load_events

POSE_PER_TRACKING = 2.5
PAD_TRACKING_FRAMES = 10          # 1 s either side of the engagement
FRAME_PREFIX = re.compile(rb'^\{"frame":\s*(\d+)')


def engagement_windows(match_id: int) -> pd.DataFrame:
    engagements = load_events(match_id, "on_ball_engagement")
    windows = engagements[["event_id", "frame_start", "frame_end", "player_id", "player_in_possession_id"]].copy()
    windows["pose_start"] = np.floor((windows["frame_start"] - PAD_TRACKING_FRAMES) * POSE_PER_TRACKING).astype(int)
    windows["pose_end"] = np.ceil((windows["frame_end"] + PAD_TRACKING_FRAMES) * POSE_PER_TRACKING).astype(int)
    return windows


def extract(match_id: int) -> pd.DataFrame:
    windows = engagement_windows(match_id)
    # pose frame -> list of (event_id, defender_id, carrier_id)
    wanted: dict[int, list[tuple]] = {}
    for w in windows.itertuples(index=False):
        for frame in range(w.pose_start, w.pose_end + 1):
            wanted.setdefault(frame, []).append((w.event_id, w.player_id, w.player_in_possession_id))

    archive = data_root() / "bodypose" / "raw" / f"{match_id}.jsonl.zip"
    rows = []
    with zipfile.ZipFile(archive) as zf, zf.open(f"{match_id}.jsonl") as handle:
        for line in handle:
            match = FRAME_PREFIX.match(line)
            if not match or int(match.group(1)) not in wanted:
                continue
            record = json.loads(line)
            ball = record.get("ball_data") or {}
            players = {p["player_id"]: p for p in record.get("player_data") or []}
            for event_id, defender_id, carrier_id in wanted[record["frame"]]:
                for role, pid in (("defender", defender_id), ("carrier", carrier_id)):
                    player = players.get(pid)
                    if player is None:
                        continue
                    row = {"match_id": match_id, "event_id": event_id, "frame": record["frame"],
                           "period": record.get("period"), "role": role, "player_id": pid,
                           "x": player.get("x"), "y": player.get("y"),
                           "is_detected": player.get("is_detected"),
                           "ball_x": ball.get("x"), "ball_y": ball.get("y"), "ball_z": ball.get("z")}
                    for joint, value in (player.get("joints") or {}).items():
                        row[f"{joint}_x"], row[f"{joint}_y"], row[f"{joint}_z"] = value["xyz"]
                        row[f"{joint}_err"] = value.get("p90_mae_cm")
                    rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    match_id = int(sys.argv[1])
    frame = extract(match_id)
    out = Path("outputs") / f"duel_pose_{match_id}.parquet"
    out.parent.mkdir(exist_ok=True)
    frame.to_parquet(out)
    posed = frame["neck_x"].notna() if "neck_x" in frame else pd.Series(False, index=frame.index)
    print(f"{match_id}: {len(frame)} rows, {frame['event_id'].nunique()} engagements, "
          f"{posed.mean():.0%} of rows with pose -> {out}")


if __name__ == "__main__":
    main()
