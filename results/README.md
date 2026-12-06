# Completed experiment results

These files contain measurements from the completed runs used in the final report. They can be read without downloading the dataset or training a model.

| File | Content |
| --- | --- |
| `benchmark.json` | Six seed-0 encoders: all known-action horizons, ranking summaries, and both planners |
| `prediction.csv` | DF, LeWM, copy-last, and true-feature probe readouts at 1/2/4/8 blocks |
| `ranking.csv` | Expert rank and 63-candidate selection at 1/2/5 blocks |
| `planning.csv` | Six-arm DF and LeWM+CEM closed-loop summaries |
| `planning_tasks.csv` | 648 per-task records: 54 tasks × 6 arms × 2 planners |

A block is five 2-D environment actions. Experiment arm `G` (Uniform) is labeled `F` in report v3. D is the raw elliptical-Laplace encoder that failed its moment gate.

The prediction comparison uses 13,534 validation windows and the same per-encoder probes. Ranking and planning use 54 paired validation tasks from nine families. Tasks are not independent training replicates. Predictor and encoder seed is 0 for this six-arm comparison.

DF prediction uses one sampled draw; the headline DF ranking uses the mean of eight distances. LeWM prediction/ranking is deterministic. DF planning uses guided diffusion; LeWM planning uses CEM. They share tasks and a 50-action execution budget, but the different model recipes and planners prevent attributing differences solely to feature shape.

Empty CSV cells and JSON `null` mean unavailable/not applicable, not zero. Feature-space errors are within-arm diagnostics. Pose-probe errors are normalized MSE, while final planning distance is in pixels. See [metric definitions](../docs/metrics.md).

`benchmark.json` retains all measured horizons so a single favorable horizon is not the only available result. The planning CSV medians are recomputed from the individual task endpoints at full precision; use these for numerical comparisons. Other values were exported from the completed experiment reports; large raw archives, caches, and checkpoints are not bundled.
