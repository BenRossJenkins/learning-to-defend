# Learning to Defend

**Multi-agent reinforcement learning for defensive positioning, trained and tested on SkillCorner A-League tracking.**

SkillCorner × PySport Analytics Cup 2.0 · USA · Football · Theme: *Defensive Positioning*

When the opposition has the ball, which defenders should step up and which should drop? This project answers that for any moment of a real match. RL agents trained on A-League tracking data take the defenders' place and replay the moment while the attackers react. In 20 matches the models never saw, they cut the chance of a dangerous pass by 17%, and real defences conceded more dangerous passes when they departed from the agents' advice. The lesson for A-League teams is to drop off more.

![Five RL defenders and the real defenders replay the same moment; danger and receiver probabilities update live](figures/learning_to_defend.gif)

*Brisbane FC v Perth Glory, scored by models that never saw the match. Up to 0 s, this is the recorded play. After that, the five defenders nearest the ball make their real moves or follow the agents, with the same random draws. Interactive: `figures/marl_play.html`, `figures/marl_method.html`.*

## What

Defenders are usually judged one frame at a time, but defending happens over time, so this project treats positioning as a **sequential, multi-agent decision**.

## Why

No dataset says where a defender should have been. We only see what they did and what happened next. Defending also unfolds over seconds, the attack responds to every step, and defenders must cover for each other. Snapshot models score one frame and ignore the response, and imitation learning only copies the average defender. Multi-agent RL learns from the delayed outcome, plans over the sequence and trains the defenders together. It also exploits any flaw in its simulator, so mine uses reactive attackers, a pass model calibrated to causal estimates, and testing on matches the models never saw.

## How

1. **Causal anchor.** An AIPW estimate, cross-fitted by match, measures what covering a passing lane really does. In comparable situations, it cuts the chance an option is played by 10% and completed by 19%.
2. **A reactive world.** Causal transformers trained on real play give behaviour models for defenders and attackers, each reading 4 s of history. A pass model chooses the receiver and whether the pass arrives, and it is **calibrated to the AIPW effects**. The attackers and the ball therefore respond to where the defenders stand.
3. **Reward.** The reward is the probability of a dangerous or line-breaking pass within 3 s, predicted by a gradient-boosted model with history features (AUC 0.70). I also tested EPV and shots as rewards, but defenders added little to predicting either.
4. **Agents.** MAPPO controls the five outfield defenders nearest the ball, with a shared transformer actor and a critic that sees all 22 players. A realism anchor penalises moves unlike real defending.
5. **Honest evaluation.** Five folds over the 20 matches mean every match is scored by models that never saw it (63,457 episodes). Naively, real danger follows departures from the agents' advice, but a placebo rule ("always step up") passes that test too (t = 13). So the advice must beat placebo directions in a joint regression and 200 shuffled or random-direction fake policies.

| Held-out evidence (20 matches, 5 folds) | Result |
|---|---|
| Simulated danger, real defender moves | 9.61 pts per 0.5 s step |
| … imitation of an average A-League defender | 9.18 |
| … **MAPPO agents** | **7.96 (−17%)** |
| Real dangerous passes after defenders departed from the agents' advice, controlling for placebos | t = 2.32, permutation p ≈ 0.03 |
| Real shots, same test | t = 2.39, p = 0.01 |
| Max possession EPV / possession lost | not significant |

**What the agents learned:** on average they "drop off". Relative to imitation, they move 0.5 m/s more towards their own goal, with a smaller sideways adjustment.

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
```

Folds are independent, so they can run in parallel. On an Apple-silicon laptop, all five finished in about an hour. Results go to `outputs/` (untracked).

**Layout**
- `src/acup/`: the package, including `api.py`, `kloppy_io.py` and `weights/`.
- `scripts/`: the pipeline, plus robustness checks and player credit.
- `scripts/experiments/`: earlier approaches, kept for transparency.
- `figures/`: the GIF and the interactive HTML figures.

Uses only the SkillCorner A-League 2024/25 open data. MIT licence (see `LICENSE.md`).
