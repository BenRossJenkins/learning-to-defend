"""Build the README figures from the exported moment (run scripts/export_figure_data.py first).

1. figures/marl_play.html: the interactive replay, made by inserting
   outputs/figures/framework_moment.json into figures/marl_play_template.html.
2. figures/learning_to_defend.gif (with --gif): steps the replay's time scrubber from -3.5 s to
   3 s in a headless browser, screenshots each frame and encodes them with ffmpeg.
   Needs `uv run playwright install chromium` once, and ffmpeg on the PATH.

figures/marl_method.html is a static explainer with no data, so it is not rebuilt.
Usage: python scripts/make_figures.py [--gif]
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

MOMENT = Path("outputs/figures/framework_moment.json")
TEMPLATE = Path("figures/marl_play_template.html")
PLAY = Path("figures/marl_play.html")
GIF = Path("figures/learning_to_defend.gif")
FPS, SPEED, T0, T1 = 15, 0.75, -3.5, 3.0          # 15 fps at 0.75x real time
WIDTH = 1400                                      # GIF width in px
# Capture layout: wider page, the pitch enlarged, the four side cards (danger, pass, what one
# agent sees, RL agent vs real defender) in a 2 x 2 grid beside it, no CSS transitions.
CAPTURE_CSS = """.wrap { max-width: none !important; }
@media (min-width: 1100px) { .stage { grid-template-columns: minmax(0, 1fr) minmax(0, 1fr) !important; align-items: center; } }
.plate { position: static !important; }
.out { display: grid !important; grid-template-columns: 1fr 1fr; gap: 16px; align-content: start; }
.out .card { margin: 0 !important; }
*, *::before, *::after { transition: none !important; animation: none !important; }"""
# The method callouts are explained in the README, so the GIF drops them, moves the key from a
# column left of the pitch to three columns under it, and crops the pitch's viewBox to match.
REFRAME = """(() => {
  const svg = document.getElementById('plate');
  svg.querySelectorAll('path[marker-end]').forEach(e => e.style.display = 'none');
  svg.querySelectorAll('rect[rx="14"]').forEach(r => r.parentNode.style.display = 'none');
  const key = [...svg.children].find(g => [...g.querySelectorAll('text')].some(t => t.textContent === 'Key'));
  for (const e of key.children) {
    const b = e.getBBox(); if (b.x > 300) continue;
    if (e.textContent === 'Key') { e.style.display = 'none'; continue; }
    const cy = b.y + b.height / 2, scaleBar = cy > 530, i = scaleBar ? 7 : Math.round((cy - 317) / 30);
    const dx = 350 + (i % 3) * 305 - 24, dy = 1192 + Math.floor(i / 3) * 34 - (scaleBar ? 548 : 317 + i * 30);
    e.setAttribute('transform', `translate(${dx},${dy})`);
  }
  svg.setAttribute('viewBox', '338 240 932 1040');
})()"""
HIDE_CONTROLS = """(() => {
  for (const id of ['play', 'restart', 'speed']) document.getElementById(id).style.visibility = 'hidden';
  document.querySelectorAll('.seg, [role=group]').forEach(e => e.style.visibility = 'hidden');
})()"""
CLIP = """(() => {
  const boxes = [document.getElementById('scrub').parentElement, document.querySelector('.stage')].map(e => e.getBoundingClientRect());
  const x0 = Math.min(...boxes.map(b => b.left)), y0 = Math.min(...boxes.map(b => b.top)) + scrollY;
  const x1 = Math.max(...boxes.map(b => b.right)), y1 = Math.max(...boxes.map(b => b.bottom)) + scrollY;
  return {x: x0 - 8, y: y0 - 8, width: x1 - x0 + 16, height: y1 - y0 + 16};
})()"""


def build_html() -> None:
    moment = json.loads(MOMENT.read_text())
    PLAY.write_text(TEMPLATE.read_text().replace("__MOMENT__", json.dumps(moment, separators=(",", ":"))))
    print(f"wrote {PLAY}")


def build_gif() -> None:
    from playwright.sync_api import sync_playwright

    n = round((T1 - T0) / SPEED * FPS)
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 2000, "height": 1000}, device_scale_factor=1)
        page.goto(PLAY.resolve().as_uri())
        page.wait_for_timeout(500)
        page.add_style_tag(content=CAPTURE_CSS)
        page.evaluate(REFRAME)
        page.evaluate(HIDE_CONTROLS)
        clip = page.evaluate(CLIP)
        for i in range(n + 1):
            t = T0 + (T1 - T0) * i / n
            page.evaluate(f"(() => {{ const s = document.getElementById('scrub'); s.value = {t}; s.dispatchEvent(new Event('input')); }})()")
            page.screenshot(path=f"{tmp}/f{i:04d}.png", full_page=True, clip=clip)
        browser.close()
        palette = (f"tpad=stop_mode=clone:stop_duration=2,scale={WIDTH}:-1:flags=lanczos,split[a][b];"
                   "[a]palettegen=max_colors=128:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(FPS), "-i", f"{tmp}/f%04d.png",
                        "-vf", palette, "-loop", "0", str(GIF)], check=True)
    print(f"wrote {GIF} ({n + 1} frames)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gif", action="store_true", help="also render the GIF (needs playwright and ffmpeg)")
    args = ap.parse_args()
    build_html()
    if args.gif:
        build_gif()
