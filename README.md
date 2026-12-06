# Does feature-distribution shape matter for world models?

**Charles Wang — PushT final project**

This repository studies whether Gaussian, Laplace, and other encoder feature distributions help action-conditioned prediction and visual-goal planning. It includes the data pipeline, encoder ablations, Diffusion Forcing model, predictor diagnostics, a frozen-encoder LeWorldModel-style predictor, and both closed-loop planners.

## Start here

- **[Final report, v3 (PDF)](report/v3/pdf/final-report-v3.pdf)** — four main pages plus references and appendices.
- **[Results overview](results/overview.md)** — completed six-arm prediction/ranking/planning results; [CSV and JSON files](results/).
- **[Setup](docs/setup.md)** and **[reproduction guide](docs/reproduce.md)** — environment, data, training, and evaluation commands.
- **[Experiment map](docs/experiments.md)** — the investigation sequence and where each experiment is implemented.
- **[Metric definitions](docs/metrics.md)** — units, horizons, selection, and success criteria.

To view the recorded result tables, only Python is needed:

```bash
python tools/summarize_results.py
```

## Code map

| Directory | What to read |
| --- | --- |
| [`scripts/data`](scripts/data/) | Dataset preparation, family-isolated splits, aligned frames/actions |
| [`scripts/encoders`](scripts/encoders/) | Shared image encoder, target distributions, losses, probes and feature checks |
| [`scripts/df`](scripts/df/) | Causal transformer, Diffusion Forcing training, known-action prediction |
| [`scripts/ranking`](scripts/ranking/) | Real/predicted feature comparisons, short horizons, repeated sampling |
| [`scripts/planning`](scripts/planning/) | Matched tasks, simulator, guided-diffusion closed-loop planning |
| [`scripts/lewm`](scripts/lewm/) | Deterministic action-conditioned predictor, training and rollout |
| [`scripts/lewm/planning`](scripts/lewm/planning/) | CEM search and closed-loop planning with the frozen predictor |
| [`configs`](configs/) | Shared recipes and editable local data paths |
| [`benchmarks/pusht`](benchmarks/pusht/) | Exact task definitions and candidate actions for the reported benchmark |
| [`results`](results/) | Small, completed experiment summaries and per-task planning measurements |
| [`report/v3`](report/v3/) | Final PDF, LaTeX, vector figures and editable plotting code |

## Experimental design

![Experiment workflow](report/v3/latex/figures/workflow.svg)

A ResNet-18 encoder produces 128-dimensional features. Encoders share architecture and appearance-only augmentation, while their regularization targets differ. Frozen feature caches feed either a causal Diffusion Forcing model or an action-conditioned deterministic transformer adapted from LeWorldModel. Simulator state is used for splitting, probes, and measurement; it is not an input to either world model.

| Code arm | Feature target | Report label |
| --- | --- | --- |
| A | Gaussian | A |
| B | Product Laplace | B |
| C | VICReg variance/covariance regularization; saved train-fitted whitening | C |
| D | Elliptical Laplace; retained raw despite failing the moment gate | D† |
| E | Exponent-0.5 target | E |
| G | Uniform | F |
| A′ | SIGReg Gaussian control; encoder investigation only | A′ |

The evaluation separates known-action prediction, ranking a fixed candidate pool, and closed-loop planning. The six-arm comparison uses seed 0 and 54 paired validation tasks across nine families. Earlier A/B/C diagnostics use a separate two-seed cohort; those results are labeled separately in the report.

## Main observations

The experiments did not establish a robust general Gaussian-over-Laplace advantage. Encoders differ in retained pose information and achieved moments as well as target shape. The deterministic predictor improved short-horizon fixed-candidate selection under its own recipe, but that did not translate into strong closed-loop planning: LeWM+CEM reached the goal at any executed boundary in 0–6 of 54 tasks per arm; DF guided planning reached it in 7–10.

These are descriptive results. Predictor training recipes, history lengths, and planners differ, so the comparison does not isolate a predictor-only or shape-only causal effect. Full horizons and baselines are included in the result files.

## Reproduction and attribution

The grading version separates scientific code from the original server orchestration. Configuration and path checks are readable and local. [Reproduction notes](docs/reproduce.md) explain which recorded random streams are retained and any launch-interface adaptations. Large datasets, feature caches, model weights, and server credentials are not committed. Training and GPU evaluation require those local assets; reading the report and regenerating its result overview do not.

Model and simulator attribution is retained with the relevant code. References include [LeJEPA](https://arxiv.org/abs/2511.08544), [VICReg](https://arxiv.org/abs/2105.04906), [Diffusion Forcing](https://arxiv.org/abs/2407.01392), [DINO-WM](https://arxiv.org/abs/2411.04983), and [LeWorldModel](https://arxiv.org/abs/2603.19312). Full bibliographic entries are in the report.
