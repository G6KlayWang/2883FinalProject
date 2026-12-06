# Scientific pipeline interfaces

The grading tree keeps the numerical encoders/losses, diffusion schedule and
samplers, LEWM architecture/rollout, pose probes, ranking scorers and CEM update
rule. Historical remote queue, approval and recovery controllers are omitted.
All paths are ordinary CLI options. Relative paths in JSON examples are resolved
from the current working directory; run examples from the repository root.

Data preparation keeps the published seed 42 membership for the 185-family PushT
release as explicit family lists. Other datasets use a NumPy whole-family
permutation with the requested seed. Both readers reject overlapping episode
assignments and families crossing splits; training/evaluation do not read test.
The shared action scale is fitted on unique outgoing train actions in complete
phase-0 blocks, in float64, and broadcast over all five action positions.

`encoders/seeds.json` contains literal reported initialization, target/direction,
loader, 1,024 data epochs, probe, ranking-candidate/noise and planner control seeds.
Per-image augmentation and keys beyond these tables use the explicit arithmetic
rule in `encoders/rng.py`. New encoder training therefore does not claim exact stochastic
reproduction. All seven arms and
weight ablations use the same shared config except arm/rho/seed. No numerical
regularizer or model has been changed.

Encoder extraction writes raw `features.npy`, `ids.npy` and a readable
`config.json`, separately for train and validation. Probing writes
`linear-probe/probe.pt`, `mlp-probe/probe.pt`, `report.json`, and `C-transform.npz`
when the existing C moment policy requires it. Sequence runs must use raw caches
and pass that saved transform once via `--transform`. Other arms remain raw.
The reported D representation failed its encoder moment gate and was used raw;
completed result tables retain this limitation, and fresh encoder gates are
reported honestly by the same function.

All trainers write `step-NNNNNN.pt` plus `metrics.jsonl` and `config.json`.
The default final checkpoints are `step-030000.pt` for encoders,
`step-050000.pt` for DF, and `step-299400.pt` for LEWM. `--steps` bounds a local run without changing its total schedule.
Explicit resume restores model/optimizer/random states. DF `--updates 200000`
with a 50k checkpoint uses its completed update count and the unchanged constant
learning rate after update 2,500, without restarting warmup. Use a new output directory
for continuation to preserve the parent. LEWM computes its update budget from
full batches per epoch; defaults are 100 epochs, batch size 128, and 1% linear warmup followed by
cosine decay. CUDA training uses BF16 forward passes with FP32 parameters,
optimizer state and loss. Evaluation uses FP32 and `model.eval()`.

Old local project checkpoints can be loaded using their model/config/RNG fields;
extra archival metadata is ignored. Tensor shapes and model settings must match.
Old result directories are never automatically edited or migrated. GPU platform,
PyTorch version and arithmetic-seed adaptation can affect exact rerun equality.
No full training/evaluation was repeated for this integration.

Known-action prediction keeps two real context frames, eight known future action
blocks, horizons of 1, 2, 4 and 8 blocks and the saved pose probe. It reports feature error within
an arm, dimensionless train-variance-normalized pose errors, copy-last and
true-feature probe references with visible-row denominators. Ranking retains
expert ranks among 64 recorded sequences, selection among 63 distractors and
physical outcomes, secondary correlations across 68 candidates, horizons of
1, 2 and 5 blocks and optional eight-draw DF diagnostics.
One deterministic LEWM pass replaces sampler averaging. CEM uses 300 candidates,
30 iterations, 30 elites, sample standard deviation, final mean, warm start and
terminal feature cost. Full 5-block open-loop evaluation is a separate command;
closed-loop executes one block then observes/replans for 10 blocks. Both report
existing pixel/radian errors and native success. Same benchmark, different action
proposal methods for DF versus LEWM; no independent-replicate or winner claim.

For the paper benchmark, `planning.tasks --definitions` replays the bundled 54
saved starts/goals and refuses state differences beyond 1e-4 absolute per state
coordinate. It preserves definitions and renders goal PNGs. `ranking.prepare --candidates`
uses the exact supplied pool of 68 action sequences per task. Omitting those options
explicitly generates a new benchmark, which must not be described as the paper's.
The simulator is supplied with `--simulator-source`; `setup_simulator` is a small
optional source downloader. Its `--ref` is a source choice, not a runtime approval
check. For numerical replay, supply the same PushT dynamics and the versions in
`requirements-simulator.txt`. Do not substitute gym-pusht without checking physics.
