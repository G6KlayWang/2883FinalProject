# Experiment map

The investigation proceeded from encoder checks to Diffusion Forcing diagnostics and then a deterministic-predictor follow-up. Each row below is an implemented scientific capability; the report distinguishes completed runs from hypotheses.

| Question / experiment | Code area | Outputs to inspect |
| --- | --- | --- |
| Are frames and action blocks aligned, with no family leakage? | `scripts/data` | Dataset schema, family assignments, split membership and aligned windows |
| Does the encoder target change the achieved feature distribution? | `scripts/encoders/losses.py`, `measure` | Coordinate/projection kurtosis, feature mean and covariance |
| Does regularization strength matter? | `scripts/encoders/train`, `selection` | Shared weight sweep and validation-probe selection |
| Is replacing SIGReg with sliced Wasserstein a reasonable control? | Encoder A′ and A in `scripts/encoders` | Shape, moments and probe readouts; A′ is encoder-only |
| What happens with different non-Gaussian targets? | Encoder D/E/G target samplers | Elliptical Laplace, exponent-0.5 and uniform checks |
| Do results depend on encoder seed? | Shared encoder seed configuration | Original A/B/C seed-1 follow-up; not six-arm replication |
| Did the encoder retain task information? | Encoder probes and transforms | Frozen linear/MLP readouts and training-fitted C transform |
| Does prediction beat repeating the current observation? | `scripts/df/validate`, `scripts/lewm/evaluate` | Copy-last, true-feature probe and predicted-feature errors |
| Is useful information lost between real and predicted features? | `scripts/ranking` | Same-candidate real/predicted distances, rank and selector outcomes |
| Is failure limited to long horizons? | `scripts/ranking` | 5/10/25-action expert ranks and distractor picks |
| Does sampler noise explain the ranking gap? | DF repeated-draw ranking | 1/2/4/8-draw distance averaging before ranking |
| Do imagined plans match their executed outcomes? | Planning task traces | Predicted terminal features versus observed endpoint features |
| Does longer DF training help? | DF continuation/resume configuration | Original 50k versus extended 200k readouts |
| Does changing the predictor change prediction/ranking? | `scripts/lewm` | Deterministic next-feature prediction and fixed-candidate results |
| Does the deterministic predictor support closed-loop control? | `scripts/lewm/planning` | CEM, execute five actions, observe and replan; 54 tasks per arm |

## Shared controls

- A and B use the same sliced-Wasserstein implementation with different target samplers.
- Data split, action units, encoder architecture, and within-predictor recipe are shared across arms.
- Encoders and pose probes stay frozen during downstream evaluation.
- Only training data fit normalizers and the saved whitening transform.
- The test split remains excluded from the reported study.
- D's failed moment gate stays visible in its configuration and results.

## Cohorts

The original DF diagnostics pooled A/B/C at two encoder seeds and 50k updates (324 model-task pairs). The final six-arm comparison uses A/B/C/D/E/G at seed 0, DF at 200k updates, and the final 100-epoch LeWM checkpoints. These are different cohorts, despite both having 324 model-task pairs. Do not pool their medians or interpret pairs as independent training runs.

Prediction evaluates 13,534 held-out windows at 1/2/4/8 blocks. Ranking uses the frozen 54-task pool at 1/2/5 blocks. Closed-loop planning runs all 54 tasks per arm for ten executed five-action blocks. The LeWM predictor uses at most three context frames; the historical DF ranking used up to five.

See [reproduction commands](reproduce.md), [metric definitions](metrics.md), and [the final report](../report/v3/pdf/final-report-v3.pdf) for procedures and interpretation.
