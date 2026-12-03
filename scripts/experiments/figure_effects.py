"""Figure 2: the lane-coverage effect and its robustness checks.

Reads outputs/estimates.csv (scripts/estimate.py) and outputs/checks.csv
(scripts/checks.py); writes outputs/effects.png.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

INK, MUTED, GRID, ACCENT = "#1f2328", "#6e7781", "#d8dee4", "#c2410c"

# (label, source, selector) top to bottom; the first row is the headline.
ROWS = [
    ("Comparable situations (headline)", "checks", {"check": "overlap region only"}),
    ("All options", "estimates", {"sample": "all", "radius": 2.0}),
    ("Lane width 1 m", "estimates", {"sample": "all", "radius": 1.0}),
    ("Lane width 3 m", "estimates", {"sample": "all", "radius": 3.0}),
    ("Camera-seen defenders only", "estimates", {"sample": "lane defender detected"}),
    ("Without pressure controls", "checks", {"check": "no pressure controls"}),
    ("Receiver in final third", "estimates", {"sample": "receiver in final third"}),
    ("Placebo: earlier, unrelated pass", "checks", {"check": "placebo: previous option targeted"}),
]
PANELS = [("targeted", "Option played"), ("received", "Option completed")]


def pick(frame: pd.DataFrame, selector: dict, outcome: str) -> pd.Series | None:
    mask = pd.Series(True, index=frame.index)
    for key, value in selector.items():
        mask &= frame[key] == value
    if "placebo" not in str(selector.get("check", "")):
        mask &= frame["outcome"] == outcome
    elif outcome != "targeted":
        return None
    hits = frame[mask]
    return hits.iloc[0] if len(hits) else None


def main() -> None:
    sources = {"estimates": pd.read_csv("outputs/estimates.csv"),
               "checks": pd.read_csv("outputs/checks.csv")}

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True, dpi=200)
    fig.patch.set_facecolor("white")
    positions = list(range(len(ROWS)))[::-1]

    for ax, (outcome, title) in zip(axes, PANELS):
        ax.axvline(0, color=MUTED, lw=1)
        for y, (label, source, selector) in zip(positions, ROWS):
            row = pick(sources[source], selector, outcome)
            if row is None:
                continue
            color = ACCENT if y == positions[0] else INK
            ate, lo, hi = 100 * row["ate"], 100 * row["ci_low"], 100 * row["ci_high"]
            ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round")
            ax.plot(ate, y, "o", color=color, ms=7, mec="white", mew=1.5, zorder=3)
            ax.plot(100 * row["naive"], y, "o", ms=6, mfc="none", mec=MUTED, mew=1.2, zorder=2)
        ax.set_title(title, loc="left", color=INK, fontsize=11, weight="bold")
        ax.set_xlabel("Change in probability (percentage points)", color=MUTED, fontsize=9)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=9, length=0)

    axes[0].set_yticks(positions, [label for label, *_ in ROWS], color=INK, fontsize=9)
    axes[0].get_yticklabels()[0].set_color(ACCENT)  # headline row (top)
    fig.text(0.01, 0.01, "Filled: causal estimate (AIPW) with 95% CI, clustered by match.  "
             "Hollow: unadjusted difference.  Defender within 2 m of the passing lane, 0.5 s before the pass.",
             color=MUTED, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig("outputs/effects.png", facecolor="white")
    print("wrote outputs/effects.png")


if __name__ == "__main__":
    main()
