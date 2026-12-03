# Learning to Defend

**Multi-agent reinforcement learning for defensive positioning, trained and tested on SkillCorner A-League tracking.**

SkillCorner × PySport Analytics Cup 2.0 · USA · Football · Theme: *Defensive Positioning*

When the opposition has the ball, which defenders should step up and which should drop? This project answers that for any moment of a real match. RL agents trained on A-League tracking data take the defenders' place and replay the moment while the attackers react. In 20 matches the models never saw, they cut the chance of a dangerous pass by 17%, and real defences conceded more dangerous passes when they departed from the agents' advice. The lesson for A-League teams is to drop off more.

![Five RL defenders and the real defenders replay the same moment; danger and receiver probabilities update live](figures/learning_to_defend.gif)

*Brisbane FC v Perth Glory, scored by models that never saw the match. Up to 0 s, this is the recorded play. After that, the five defenders nearest the ball make their real moves or follow the agents, with the same random draws. Interactive: `figures/marl_play.html`, `figures/marl_method.html`.*

## What

Defenders are usually judged one frame at a time, but defending happens over time, so this project treats positioning as a **sequential, multi-agent decision**.

## Why

No dataset says where a defender should have been. We only see what they did and what happened next. Defending also unfolds over seconds, the attack responds to every step, and defenders must cover for each other. Snapshot models score one frame and ignore the response, and imitation learning only copies the average defender. Multi-agent RL learns from the delayed outcome, plans over the sequence and trains the defenders together.

## How

One weakness of RL is that agents learn whatever works in their simulator, even moves that would fail in a real match. The steps below are built to prevent that.

1. **Attackers that react.** Behaviour models learned from real play (causal transformers) move the attackers from the last 4 s of play, so the agents can't assume the opposition stands still.
2. **Passing that follows real cause and effect.** A pass model picks the receiver and whether the pass arrives. It is tuned to a causal estimate (AIPW) showing that covering a lane cuts the chance it is used by 10% and completed by 19%, so the agents can't overvalue covering lanes.
3. **A clear goal.** The agents minimise the chance of a dangerous pass in the next 3 s (gradient boosting, AUC 0.70). I also tried EPV and shots, but defenders' positions added little to predicting either.
4. **Defenders that learn together but stay realistic** (MAPPO). They share one policy, are judged on the whole picture of all 22 players, and are penalised for moves no real defender would make.
5. **Checked against real matches.** Every match is scored by models that never saw it (five folds). If the advice is right, real defences that ignored it should concede more dangerous passes soon after. But a dumb rule like "always step up" passes that test too, because big departures from any rule happen in chaotic moments. So the advice must beat such placebo rules head-to-head (joint regression) and 200 fake policies (permutation test).

| Tested on matches the models never saw | Result |
|---|---|
| Chance of a dangerous pass in the next 3 s, real defenders (simulated) | 9.6% |
| … a copy of the average A-League defender (imitation) | 9.2% |
| … RL agents | **8.0% (−17%)** |
| Real matches: more dangerous passes when defenders ignored the advice | yes (p ≈ 0.03) |
| Real matches: more shots | yes (p = 0.01) |
| Real matches: possession value, turnovers | no clear effect |

**What the agents learned:** hold a deeper line, moving about half a metre per second more towards their own goal than a typical defender.

## Implications and limitations

- The advice holds up against **real outcomes** in unseen matches, not only in the simulator.
- **No player rankings.** One-player counterfactual credit was unstable: its split-half correlation was −0.06 at 0.5 s and 0.23 at 2 s, and it mostly reflected the player's role. I report it as a negative result.
- The data has limits. There are 20 matches, about 40% of the tracking is extrapolated, and after 3 s the agents end about 9.5 m from the real positions. The effect on real outcomes is modest, and the effects on EPV and possession loss are null.

## Open-source potential

`acup` is a pip-installable package with pretrained weights (`pip install git+https://github.com/BenRossJenkins/learning-to-defend`). Any provider's tracking loads through **kloppy**:

```python
from acup.api import Simulator
from acup.kloppy_io import from_kloppy

m = from_kloppy(tracking_dataset, events=event_dataset)
sim = Simulator()
result = sim.simulate(m, sim.moments(m)[0])
print(result.summary(), result.advice())
team = sim.evaluate(m)   # every moment
```

Reusable pieces include the reactive simulator (any reward), the calibrated pass model and the placebo-and-fake-policy test for checking any positioning model.

## Reproduce

Requires Python 3.11, [uv](https://docs.astral.sh/uv/) and Git LFS (tracking files). Runs on CPU; uses Apple-silicon MPS when available.

```bash
# 1. Data
git clone https://github.com/SkillCorner/opendata.git
(cd opendata && git lfs pull)
export SKILLCORNER_DATA="$PWD/opendata/data"

# 2. Environment
git clone https://github.com/BenRossJenkins/learning-to-defend.git
cd learning-to-defend
uv sync

# 3. Pipeline
uv run python scripts/estimate.py                  # causal calibration target
uv run python scripts/train_reactive.py --prepare
for k in 0 1 2 3 4; do
  uv run python scripts/pass_model.py --fold $k
  uv run python scripts/train_reactive.py --fold $k  # behaviour models, reward, MAPPO
done
uv run python scripts/crossfit_reactive.py         # results table
uv run python scripts/export_figure_data.py
uv run python scripts/make_figures.py            # optional --gif: needs playwright, ffmpeg
```

Folds are independent and can run in parallel (about an hour on an Apple-silicon laptop). Results go to `outputs/` (untracked).

**Layout**
- `src/acup/`: the package, including `api.py`, `kloppy_io.py` and `weights/`.
- `scripts/`: the pipeline, plus robustness checks and player credit.
- `scripts/experiments/`: earlier approaches, kept for transparency.
- `figures/`: the GIF and the interactive HTML figures.

Uses only the SkillCorner A-League 2024/25 open data. MIT licence (see `LICENSE.md`).
