# Learning to Defend

**Multi-agent reinforcement learning for defensive positioning, trained and tested on SkillCorner A-League tracking.**

SkillCorner × PySport Analytics Cup 2.0 · USA · Football · Theme: *Defensive Positioning*

![Five RL defenders and the real defenders replay the same moment; danger and receiver probabilities update live](figures/learning_to_defend.gif)

*A held-out moment from Brisbane FC v Perth Glory, scored by models that never saw the match. Up to 0 s, this is the recorded play. After that, the five defenders nearest the ball either make their real moves or follow the learned agents, using the same random draws. Interactive versions: `figures/marl_play.html` and `figures/marl_method.html`.*

## What

Defenders are usually judged one frame at a time, but defending happens over time. A defender reads a build-up, moves, and the attack reacts to that movement. This project treats defensive positioning as a **sequential, multi-agent decision**. Five defenders learn together, inside a simulator built from real tracking data, where they should move to make a dangerous pass less likely.

## Why

- **Coaches need advice, not just scores.** "This defender should have dropped two metres" is more useful than a rating.
- **Snapshots aren't enough.** Giving a model the last 3 s of play cuts the error in predicting a defender's next move by about two thirds (0.375 → 0.129 (m/s)²).
- **Learned policies need checking.** An RL agent can learn to exploit its simulator, so I test it against what actually happened next in real matches.

## How

1. **Causal anchor.** An AIPW estimate, cross-fitted by match, measures what covering a passing lane really does. In comparable situations, it cuts the chance an option is played by 10% and completed by 19%.
2. **A reactive world.** Causal transformers trained on real play give behaviour models for defenders and attackers, each reading 4 s of history. A pass model chooses the receiver and whether the pass arrives, and it is **calibrated to the AIPW effects**. The attackers and the ball therefore respond to where the defenders stand.
3. **Reward.** The reward is the probability of a dangerous or line-breaking pass within 3 s, predicted by a gradient-boosted model with history features (AUC 0.70). I also tested EPV and shots as rewards, but defenders added little to predicting either.
4. **Agents.** MAPPO controls the five outfield defenders nearest the ball, with a shared transformer actor and a critic that sees all 22 players. A realism anchor penalises moves unlike real defending.
5. **Honest evaluation.** I used five folds over the 20 matches, so every match is scored by models that never saw it (63,457 episodes). Naively, real danger follows defending that departs from the agents' advice. That signal is confounded, because a placebo rule ("always step up") passes the same test with t = 13. So the agents' advice must beat placebo directions in a joint regression and beat 200 shuffled or random-direction fake policies.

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

- The agents give **position-level advice** that holds up against real outcomes in matches they never saw, not only in the simulator.
- **No player rankings.** One-player counterfactual credit was unstable: its split-half correlation was −0.06 at 0.5 s and 0.23 at 2 s, and it mostly reflected the player's role. I report it as a negative result.
- The data has limits. There are 20 matches, about 40% of the tracking is extrapolated, and after 3 s the agents end about 9.5 m from the real positions. The effect on real outcomes is modest, and the effects on EPV and possession loss are null.

## Open-source potential

The code is a plain Python package, `acup`. Its pieces can be reused separately:
- tracking-to-episode builders;
- history features;
- a reactive simulator that accepts any reward;
- a causally calibrated pass model;
- the placebo-and-fake-policy test, for checking any positioning model.

Natural next steps:
- a `kloppy` loader, so other providers' tracking data works;
- a pip-installable "simulate this moment" API.

## Reproduce

Requires Python 3.11, [uv](https://docs.astral.sh/uv/) and Git LFS. It runs on CPU, and uses an Apple-silicon GPU (MPS) when available.

```bash
# 1. Competition data (tracking uses Git LFS)
git clone https://github.com/SkillCorner/opendata.git
(cd opendata && git lfs pull)
export SKILLCORNER_DATA="$PWD/opendata/data"

# 2. Environment
git clone https://github.com/BenRossJenkins/learning-to-defend.git
cd learning-to-defend
uv sync

# 3. Pipeline
uv run python scripts/estimate.py                  # AIPW lane-coverage effects (calibration target)
uv run python scripts/train_reactive.py --prepare  # episodes and reward data, all 20 matches
for k in 0 1 2 3 4; do
  uv run python scripts/pass_model.py --fold $k      # calibrated pass model
  uv run python scripts/train_reactive.py --fold $k  # behaviour models, reward, MAPPO, evaluation
done
uv run python scripts/crossfit_reactive.py         # the results table above
uv run python scripts/export_figure_data.py        # the moment in the figure
```

Folds are independent, so they can run in parallel. On an Apple-silicon laptop, all five finished in about an hour. Results go to `outputs/` (untracked).

**Layout**
- `src/acup/`: the package (data, causal, sim, history, passing, seqpolicy, reactive, evaluation).
- `scripts/`: the pipeline above, plus lane-coverage robustness checks (`checks.py`), lane credit (`credit.py`) and `player_credit.py`.
- `scripts/experiments/`: earlier approaches, kept for transparency.
- `figures/`: the GIF and the interactive HTML figures.

Uses only the SkillCorner A-League 2024/25 open data. MIT licence (see `LICENSE.md`).
