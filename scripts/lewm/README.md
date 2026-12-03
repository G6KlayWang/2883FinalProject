# LEWM-001 frozen feature predictor

This package trains the fixed six-run seed-0 predictor matrix on existing frozen
feature caches. It does not fit encoders, probes, normalizers, or transforms.

## Module map and interfaces

- `model.py`: LeWorldModel-compatible action embedder, causal AdaLN-zero
  transformer, and flattened prediction projection. `Predictor(features,
  actions)` accepts `(B,T,128)` features and `(B,T,10)` normalized outgoing
  action blocks and returns `(B,T,128)` next-feature predictions.
- `data.py`: validates existing `SequenceDataset(horizon=3)` lineage, then
  builds compact episode-contained row-index tensors. For each window the
  predictor inputs are `[e0, tokens[:-1,10:]]`, conditions are
  `tokens[:,:10]`, and targets are `tokens[:,10:]`; no same-token target
  feature is exposed as its own input.
- `config.py`: strict shared recipe and run-ID mapping for A/B/C then G/E/D.
- `training.py` and `train.py`: deterministic epoch permutations, BF16 CUDA
  autocast with FP32 model/optimizer/loss, per-update 1% warmup then cosine
  decay, epoch-boundary resume checkpoints and low-frequency progress records.
- Evaluation is a later source revision so the training checkout can be
  frozen and reviewed independently before launch.
- `tests/`: alignment/causality, exact checkpoint resume, and deterministic
  sliding-rollout tests.
- `NOTICE.md`: attribution and upstream pin for the adapted architecture.

## Fixed recipe and upstream adaptation

The reference is `lucas-maes/le-wm` commit
`8edfeb336732b5f3ce7b8b210d0ba370a09e2cac` (MIT; see `NOTICE.md`). The
adapted architecture uses native feature width 128, while keeping upstream's
16 heads × 64 inner attention width, depth 6, MLP width 2048, dropout 0.1,
zero-initialized AdaLN gates, 10→10→512→128 action Embedder, and flattened
`(B*T,128)→2048` BatchNorm prediction projection. The resulting model should
have 7.51M parameters. Unlike the upstream 192-wide model, input/condition/
output projections are identities at width 128. `pred_proj` receives the
flattened batch/time axes so BatchNorm matches the reference layout.

All six runs use seed 0, batch 128, AdamW (5e-5, weight decay 1e-3), global
gradient clipping 1.0, 100 epochs, and drop-last batches. The verified horizon-3
population has 383,295 train windows and 18,988 validation windows: 2,994
updates per epoch, 63 dropped train windows per epoch, 299,400 total updates.
BF16 autocast is used for CUDA
forward operations; parameters, optimizer state, and MSE are FP32; no
GradScaler. Evaluation runs `model.eval()` in FP32.

The LR schedule is a declared adaptation: linear warmup from zero over the
first 1% of updates, followed by cosine decay to zero at update 299,400,
stepped per optimizer update. Upstream config requests
`LinearWarmupCosineAnnealingLR` but steps it per epoch; its unpinned training
library makes the authors' effective schedule uncertain. The approved recipe
uses the scheduler's apparent intent, not a claim that upstream trained this
way. Schedule state is saved in every resume checkpoint.

Cache and transforms stay as prepared: A/B/D/E/G raw, C's existing saved
transform applied once. D remains marked as the approved raw-feature exception
despite its failed encoder moment gate. Training and validation are the only
splits opened; test remains closed.

## CLI contract (training)

The production CLI takes `--run-id`, `--assets`, `--output`,
`--code-revision`, and `--expected-gpu-uuid`; the assigned UUID must also be
the sole value in `CUDA_VISIBLE_DEVICES`. `--ready-file` is optional and
`--resume` may only name the same output's `checkpoints/latest.pt` at an
epoch boundary. Fresh runs refuse existing output directories. Production
always executes the full 299,400-update budget; there is no production stop
or device-index flag.

For readiness only, `--smoke` is a separate, non-resumable mode restricted to
`A-seed0` and the DF-001 asset index. It performs 1,000 optimizer updates
from the first production-schedule batches, saves `smoke-checkpoint.pt`,
reloads it into a fresh model, and checks that one more update produces exact
model, optimizer, and scheduler state equality. It then makes one finite
eval-mode prediction. Thus the receipt reports 1,000 smoke updates, one
continuation probe update, and 1,001 optimizer updates total. It writes only
`smoke-checkpoint.pt` and `smoke_report.json`; its output root must be fresh
and must never be used as a production run directory. The smoke report is
labeled `smoke-completed` and does not claim a completed run.

The six production IDs are `A-seed0`, `B-seed0`, `C-seed0`, then `G-seed0`,
`E-seed0`, and `D-seed0`; round two starts only after round one completes
successfully. See the frozen handoff for exact asset map, report schemas,
commands, dependency declaration, and source manifest.

## Runtime dependencies

No packages are added or installed by this implementation. It uses the
existing project environment: PyTorch, NumPy, h5py, hdf5plugin, and Pillow.
The LeWM model is implemented with PyTorch primitives, so `einops`, Hydra,
Lightning, and upstream training packages are not runtime requirements.
