"""Animate one lane-denial moment with body pose and the causal model's counterfactual.

Uses the body-pose sample shipped with the SkillCorner open data (match 1925299,
a 12.3 s Brisbane Roar quick break) and the cross-fitted predictions from
scripts/credit.py. Writes outputs/lane_denial.mp4 (video) and outputs/lane_denial.gif (README).

Usage: python scripts/experiments/animate.py [--stills]
"""

import gzip
import json
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FFMpegWriter
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from acup.data import data_root

MATCH_ID = 1925299
EVENT_ID = "7_2269"          # Brazete -> Waddingham option, covered by Pennington
FRAME_OFFSET = -5            # treatment measured 0.5 s before the pass (tracking frames)
POSE_PER_TRACKING = 2.5      # 25 fps pose vs 10 fps tracking
LANE_SPAN, LANE_RADIUS = (0.1, 0.9), 2.0
FPS = 25
OUT = Path("outputs")
VIEW_HALF_X, VIEW_HALF_Y, VIEW_Z = 20.0, 16.0, 5.0  # camera window around the ball (m)

BONES = [
    ("nose", "neck"), ("nose", "lEye"), ("nose", "rEye"), ("lEye", "lEar"), ("rEye", "rEar"),
    ("neck", "lShoulder"), ("neck", "rShoulder"), ("lShoulder", "lElbow"), ("lElbow", "lWrist"),
    ("rShoulder", "rElbow"), ("rElbow", "rWrist"), ("neck", "midHip"), ("midHip", "lHip"),
    ("midHip", "rHip"), ("lHip", "lKnee"), ("lKnee", "lAnkle"), ("rHip", "rKnee"),
    ("rKnee", "rAnkle"), ("lAnkle", "lHeel"), ("lAnkle", "lBigToe"), ("rAnkle", "rHeel"),
    ("rAnkle", "rBigToe"),
]
GRASS, LINE = "#2f6b3a", "#e8efe9"
HIGHLIGHT, OPEN = "#e63946", "#52d273"


def load_pose() -> list[dict]:
    path = data_root() / "bodypose" / "sample_1925299_phase406.jsonl.gz"
    with gzip.open(path, "rt") as handle:
        return [json.loads(line) for line in handle]


def load_context() -> dict:
    match = json.loads((data_root() / "matches" / str(MATCH_ID) / f"{MATCH_ID}_match.json").read_text())
    predictions = pd.read_parquet(OUT / "predictions.parquet")
    option = predictions[(predictions["match_id"] == MATCH_ID) & (predictions["event_id"] == EVENT_ID)].iloc[0]
    lanes = pd.read_parquet(OUT / "lane_defenders.parquet")
    checks = pd.read_csv(OUT / "checks.csv")  # from scripts/checks.py
    headline = checks[(checks["check"] == "overlap region only") & (checks["outcome"] == "received")]
    defender = int(lanes[(lanes["match_id"] == MATCH_ID) & (lanes["event_id"] == EVENT_ID)]["defender_id"].iloc[0])
    players = {p["id"]: p for p in match["players"]}
    kits = {match["home_team"]["id"]: match["home_team_kit"]["jersey_color"],
            match["away_team"]["id"]: match["away_team_kit"]["jersey_color"]}
    return {
        "match": match, "option": option, "defender": defender,
        "team_of": {pid: p["team_id"] for pid, p in players.items()},
        "name_of": {pid: p["short_name"] for pid, p in players.items()},
        "kits": kits,
        "carrier": int(option["player_in_possession_id"]), "receiver": int(option["player_id"]),
        "freeze_pose_frame": round((option["pass_frame"] + FRAME_OFFSET) * POSE_PER_TRACKING),
        "p_covered": float(option["mu1_received"]), "p_open": float(option["mu0_received"]),
        "headline": -100 * float(headline["ate"].iloc[0]),
        "n_matches": predictions["match_id"].nunique(),
    }


def timeline(poses: list[dict], freeze_index: int) -> list[dict]:
    """Per output frame: which pose frame to show, and the overlay state."""
    steps = [{"i": i, "stage": "play"} for i in range(freeze_index + 1)]
    hold = lambda stage, seconds: [{"i": freeze_index, "stage": stage, "t": k / (seconds * FPS)}
                                   for k in range(int(seconds * FPS))]
    steps += hold("lane", 1.5) + hold("ghost", 1.5) + hold("ghost_hold", 2.0)
    steps += hold("credit", 2.5) + hold("restore", 0.6)
    steps += [{"i": i, "stage": "play"} for i in range(freeze_index + 1, len(poses))]
    steps += [{"i": len(poses) - 1, "stage": "end"}] * FPS
    return steps


def draw_pitch(ax, length: float, width: float, view: tuple[float, float, float, float]) -> None:
    hl = length / 2
    x0, x1, y0, y1 = view
    ground = [[(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0)]]
    ax.add_collection3d(Poly3DCollection(ground, facecolor=GRASS, edgecolor="none", zorder=0))
    segments = [
        [(-hl, -width / 2), (hl, -width / 2), (hl, width / 2), (-hl, width / 2), (-hl, -width / 2)],
        [(0, -width / 2), (0, width / 2)],
        [(hl, -20.16), (hl - 16.5, -20.16), (hl - 16.5, 20.16), (hl, 20.16)],
        [(hl, -9.16), (hl - 5.5, -9.16), (hl - 5.5, 9.16), (hl, 9.16)],
        [(-hl, -20.16), (-hl + 16.5, -20.16), (-hl + 16.5, 20.16), (-hl, 20.16)],
    ]
    for seg in segments:
        xs, ys = zip(*seg)
        xs, ys = np.clip(xs, x0, x1), np.clip(ys, y0, y1)  # segments are axis-aligned
        ax.plot(xs, ys, 0.01, color=LINE, lw=1.2, alpha=0.9, zorder=1)
    theta = np.linspace(0, 2 * np.pi, 80)
    circle_x, circle_y = 9.15 * np.cos(theta), 9.15 * np.sin(theta)
    keep = (circle_x >= x0) & (circle_x <= x1) & (circle_y >= y0) & (circle_y <= y1)
    circle_x, circle_y = np.where(keep, circle_x, np.nan), np.where(keep, circle_y, np.nan)
    ax.plot(circle_x, circle_y, 0.01, color=LINE, lw=1.2, alpha=0.9, zorder=1)
    for side in (-1, 1):  # goals
        x = side * hl
        if x0 <= x <= x1 and y0 <= -3.66 and 3.66 <= y1:
            ax.plot([x, x, x, x], [-3.66, -3.66, 3.66, 3.66], [0, 2.44, 2.44, 0], color="white", lw=2, zorder=1)


def lane_polygon(carrier: np.ndarray, receiver: np.ndarray) -> list:
    lane = receiver - carrier
    normal = np.array([-lane[1], lane[0]]) / np.linalg.norm(lane)
    a, b = carrier + LANE_SPAN[0] * lane, carrier + LANE_SPAN[1] * lane
    corners = [a + LANE_RADIUS * normal, b + LANE_RADIUS * normal,
               b - LANE_RADIUS * normal, a - LANE_RADIUS * normal]
    return [[(x, y, 0.02) for x, y in corners]]


def draw_frame(ax, bar_ax, text, frame: dict, step: dict, ctx: dict, freeze_xy: dict) -> None:
    ax.cla()
    ax.set_axis_off()
    ax.computed_zorder = False  # draw in zorder: grass < lines < lane < players
    length, width = ctx["match"]["pitch_length"], ctx["match"]["pitch_width"]
    view = ctx["views"][step["i"]]
    draw_pitch(ax, length, width, view)
    inside = lambda x, y: view[0] - 1 <= x <= view[1] + 1 and view[2] - 1 <= y <= view[3] + 1
    stage, t = step["stage"], step.get("t", 1.0)
    overlay = stage in ("lane", "ghost", "ghost_hold", "credit", "restore")

    # Ghost: slide the covering defender perpendicular to the lane, away from it.
    shift = np.zeros(2)
    ghosting = stage in ("ghost", "ghost_hold", "credit")
    if ghosting or stage == "restore":
        carrier, receiver = freeze_xy[ctx["carrier"]], freeze_xy[ctx["receiver"]]
        lane = receiver - carrier
        normal = np.array([-lane[1], lane[0]]) / np.linalg.norm(lane)
        side = np.sign((freeze_xy[ctx["defender"]] - carrier) @ normal) or 1.0
        amount = {"ghost": min(1.0, t * 1.4), "ghost_hold": 1.0, "credit": 1.0, "restore": 1.0 - t}[stage]
        shift = side * normal * 5.0 * amount

    for player in frame["player_data"]:
        pid = player["player_id"]
        if pid not in ctx["team_of"] or not inside(player["x"], player["y"]):
            continue
        color = ctx["kits"][ctx["team_of"][pid]]
        is_defender = pid == ctx["defender"]
        offset = shift if is_defender else np.zeros(2)
        alpha = 0.35 if is_defender and ghosting else 1.0
        edge = HIGHLIGHT if is_defender and overlay else color

        if player.get("joints"):
            joints = {k: np.array(v["xyz"]) for k, v in player["joints"].items()}
            for a, b in BONES:
                if a in joints and b in joints:
                    p, q = joints[a], joints[b]
                    ax.plot([p[0] + offset[0], q[0] + offset[0]], [p[1] + offset[1], q[1] + offset[1]],
                            [p[2], q[2]], color=edge, lw=2.2 if is_defender and overlay else 1.6, alpha=alpha, zorder=5)
            if "nose" in joints:
                n = joints["nose"]
                ax.scatter(n[0] + offset[0], n[1] + offset[1], n[2] + 0.1, color=edge, s=14, alpha=alpha, zorder=5)
        else:  # no pose resolved: a faint upright marker at the tracked position
            x, y = player["x"] + offset[0], player["y"] + offset[1]
            ax.plot([x, x], [y, y], [0, 1.8], color=color, lw=3, alpha=0.35 * alpha, zorder=4)

        if is_defender and overlay:  # ring on the ground
            theta = np.linspace(0, 2 * np.pi, 40)
            ax.plot(player["x"] + offset[0] + 1.2 * np.cos(theta), player["y"] + offset[1] + 1.2 * np.sin(theta),
                    0.03, color=HIGHLIGHT, lw=2, alpha=alpha, zorder=3)

    ball = frame.get("ball_data") or {}
    if ball.get("x") is not None and inside(ball["x"], ball["y"]):
        ax.scatter(ball["x"], ball["y"], max(ball.get("z") or 0.11, 0.11), color="white",
                   edgecolor="black", s=28, depthshade=False, zorder=6)

    if overlay:
        lane_color = OPEN if ghosting else HIGHLIGHT
        fade = min(1.0, t * 2) if stage == "lane" else 1.0
        poly = Poly3DCollection(lane_polygon(freeze_xy[ctx["carrier"]], freeze_xy[ctx["receiver"]]),
                                facecolor=lane_color, edgecolor=lane_color, alpha=0.35 * fade, zorder=2)
        ax.add_collection3d(poly)
        for pid, label in ((ctx["carrier"], "passer"), (ctx["receiver"], "option")):
            x, y = freeze_xy[pid]
            ax.text(x, y, 2.6, f"{ctx['name_of'][pid]} ({label})", color="white", fontsize=9, ha="center", zorder=7)
        dx, dy = freeze_xy[ctx["defender"]] + shift
        ax.text(dx, dy, 2.6, ctx["name_of"][ctx["defender"]], color=HIGHLIGHT, fontsize=10,
                ha="center", weight="bold", zorder=7)

    ax.set_xlim(view[0], view[1])
    ax.set_ylim(view[2], view[3])
    ax.set_zlim(0, VIEW_Z)
    ax.set_box_aspect((view[1] - view[0], view[3] - view[2], VIEW_Z), zoom=1.3)
    ax.view_init(elev=20, azim=-72)
    ax.set_proj_type("persp", focal_length=0.55)

    draw_bars(bar_ax, stage, t, ctx)
    text.set_text(caption(stage, ctx))


def draw_bars(ax, stage: str, t: float, ctx: dict) -> None:
    ax.cla()
    ax.set_xlim(0, 0.3)
    ax.set_ylim(-0.6, 1.6)
    ax.axis("off")
    if stage in ("play", "end"):
        return
    ax.set_title("P(option completed)", color="white", fontsize=11, loc="left")
    covered = ctx["p_covered"]
    ax.barh(1, covered, color=HIGHLIGHT, height=0.6)
    ax.text(covered + 0.005, 1, f"{covered:.0%}  defender in lane (actual)", color="white", va="center", fontsize=10)
    if stage in ("ghost", "ghost_hold", "credit", "restore"):
        grow = min(1.0, t * 1.4) if stage == "ghost" else 1.0
        open_p = ctx["p_open"] * grow
        ax.barh(0, open_p, color=OPEN, height=0.6)
        ax.text(open_p + 0.005, 0, f"{open_p:.0%}  lane open (counterfactual)", color="white", va="center", fontsize=10)


def caption(stage: str, ctx: dict) -> str:
    name = ctx["name_of"][ctx["defender"]]
    credit = ctx["p_open"] - ctx["p_covered"]
    return {
        "play": "Brisbane Roar v Perth Glory  ·  SkillCorner tracking + body pose",
        "lane": f"0.5 s before the pass: {name} stands inside the passing lane",
        "ghost": "Counterfactual: same situation, lane left open (model estimate)",
        "ghost_hold": "Counterfactual: same situation, lane left open (model estimate)",
        "credit": f"{name}: +{credit:.2f} completions denied",
        "restore": f"{name}: +{credit:.2f} completions denied",
        "end": f"Across {ctx['n_matches']} matches, a defender in the lane cuts completion "
               f"by {ctx['headline']:.0f} percentage points",
    }[stage]


def camera_path(poses: list[dict], length: float, width: float) -> list[tuple]:
    """A window that follows the smoothed ball, kept inside the pitch surround."""
    ball = np.array([[(f.get("ball_data") or {}).get("x") or np.nan,
                      (f.get("ball_data") or {}).get("y") or np.nan] for f in poses], dtype=float)
    centre = pd.DataFrame(ball).interpolate(limit_direction="both").rolling(
        50, center=True, min_periods=1).mean().to_numpy()
    cx = np.clip(centre[:, 0], -length / 2 + VIEW_HALF_X - 4, length / 2 - VIEW_HALF_X + 4)
    cy = np.clip(centre[:, 1], -width / 2 + VIEW_HALF_Y - 4, width / 2 - VIEW_HALF_Y + 4)
    return [(x - VIEW_HALF_X, x + VIEW_HALF_X, y - VIEW_HALF_Y, y + VIEW_HALF_Y) for x, y in zip(cx, cy)]


def render(stills: bool = False) -> None:
    poses = load_pose()
    ctx = load_context()
    frames_by_number = {f["frame"]: k for k, f in enumerate(poses)}
    freeze_index = frames_by_number[ctx["freeze_pose_frame"]]
    freeze = poses[freeze_index]
    freeze_xy = {p["player_id"]: np.array([p["x"], p["y"]]) for p in freeze["player_data"]}

    ctx["views"] = camera_path(poses, ctx["match"]["pitch_length"], ctx["match"]["pitch_width"])

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="#0f1a12")
    ax = fig.add_axes([-0.12, -0.18, 1.24, 1.32], projection="3d", facecolor="#0f1a12")
    bar_ax = fig.add_axes([0.04, 0.80, 0.30, 0.14], facecolor="none")
    text = fig.text(0.5, 0.04, "", color="white", fontsize=14, ha="center", weight="bold")
    fig.text(0.98, 0.96, "Lane denial, measured causally", color="#9fb3a5", fontsize=10, ha="right")

    steps = timeline(poses, freeze_index)
    if stills:  # last frame of each overlay stage, plus one early play frame
        last = {step["stage"]: k for k, step in enumerate(steps)}
        for k in (60, last["lane"], last["ghost_hold"], last["credit"]):
            draw_frame(ax, bar_ax, text, poses[steps[k]["i"]], steps[k], ctx, freeze_xy)
            fig.savefig(OUT / f"still_{k:03d}_{steps[k]['stage']}.png", facecolor=fig.get_facecolor())
        return

    writer = FFMpegWriter(fps=FPS, bitrate=6000)
    mp4 = OUT / "lane_denial.mp4"
    with writer.saving(fig, str(mp4), dpi=100):
        for k, step in enumerate(steps):
            draw_frame(ax, bar_ax, text, poses[step["i"]], step, ctx, freeze_xy)
            writer.grab_frame(facecolor=fig.get_facecolor())
            if k % 50 == 0:
                print(f"frame {k}/{len(steps)}", flush=True)

    gif = OUT / "lane_denial.gif"
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4), "-vf",
        "fps=12,scale=800:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse",
        str(gif)], check=True)
    print(f"wrote {mp4} and {gif}")


if __name__ == "__main__":
    render(stills="--stills" in sys.argv)
