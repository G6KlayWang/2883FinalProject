# Cached Diffusion Forcing readiness

This package implements the user-authorized readiness stage for selected A10,
B10 and C0.25 encoders at seeds0/1. Encoder training, selection and evaluation are
complete and reused. Production DF training is separately gated; the default
launcher prints a plan and runs no model. No planner, test split, grid extension
or A-prime run is implemented/authorized here.

## Reference and adaptations

Reference: [official Diffusion Forcing](https://github.com/buoyancy99/diffusion-forcing),
main `475e0bcab87545e48b24b39fb46a81fe59d80594` (temporal-attention reimplementation),
not a claim to reproduce the paper branch's RNN. Paper provenance:
`dd65516a470b0eda08dcc0f9cb55c87d6527eb9e`.
Reference files: `algorithms/diffusion_forcing/{df_base.py,df_planning.py,
models/diffusion.py,models/transformer.py,models/utils.py}` and
`configurations/algorithm/{df_base.yaml,df_planning.yaml}`. Full custom MIT license
is retained in [LICENSE](LICENSE) and [DFNOTICE](DFNOTICE).

This repo is forked from [Boyuan Chen](https://boyuan.space/)'s research template
[repo](https://github.com/buoyancy99/research-template). By its MIT license, you
must keep the above sentence in `README.md` and the `LICENSE` file to credit the author.

Followed: pred_x0, independent uniform per-token levels, cosine1000 with s=.008,
noise clamp20, min(SNR,5) weighting, post-norm ReLU/dropout0 transformer layout,
initial normalized-zero-action token,50-step DDIM and clean-context stabilization9.
SNR/alpha-derived buffers are computed in float64 then cast as upstream. The
observed upstream forward always weights pred_x0 by clippedSNR despite an unused
`use_snr:False` YAML flag; this describes code behaviour, not a claim about which
code produced published results.

Project adaptations: causal attention/cosine base defaults instead of the maze
noncausal/linear override;138-d tokens, W10, width256/4layers/8heads/FF1024;
equal separately reduced action10 and feature128 MSE;50k updates/warmup2500;
strictFP32/noTF32/deterministic; no EMA or gradient clipping; CPU-owned independent
noise streams for portable identical draws; action-conditioned prediction via
noised known-action replacement; unscaled A/B and saved train-ZCA C features.
LR is set **before** update n to `5e-4*min(n/2500,1)`; it is not upstream's
manual after-step LR quirk. Torch/NumPy/std-lib only; reuse existing pinned encoder
environment without installing the upstream Lightning/Hydra/WandB stack.

## Data and identity

`prepare` verifies all six actual selected checkpoints/ledgers/reports/caches,
seed0 membership in the full selected record, seed1 generated config hashes and
immutable queue selection-file SHA. It fits one float64 population2D mean/std on
unique outgoing actions in complete training phase0 blocks, floor1e-8, then
broadcasts over five2D actions. No clipping or validation fitting. Normalizer,
manifest, encoder/probe/transform/cache hashes are retained in `assets.json`.
Selected seed0 B10 is entirely encoder revision8625; C0.25 carries its saved source
succession. Unselected B2.5's old-revision report repair is not a selected asset.

Windows use9 consecutive action blocks plus initial `[0,e0]`: model shape(B,10,138).
Features pair with the image **following** each five-action block. All windows
stay inside episodes/families. Source train282093/validation13534 windows,275
full1024-window batches per shuffled epoch. Sampler uses one DFseed0 across all
six, independent of encoder seed. Simulator labels enter prediction metrics only.

Action-only arrays are loaded once per split, read-only, about17MB for train;
no HDF open/image decode per training sample. Cached features use mmap; C applies
its exact saved transform once in host memory. Same-process train/validation reuse
one verified PreparedData/full-HDF hash; no cross-process trust bypass.
Window-weighted means/covariance and coordinate/projection kurtosis are recorded
without renormalizing/gating features. Weights cover equal mass on every declared
window, explicitly distinct from the finite-run permutation/drop-last realization.

## Preparation and bounded smoke

Server coordinator owns actual commands and its detached nohup/setsid wrapper.
Run from the exact reviewed checkout, with its actual `NEW_SHA`; no old-SHA claim.
Set thread limits **before Python imports**, then Torch uses2 intra-op/1 inter-op:

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BLOSC_NTHREADS=1
export PYTHONDONTWRITEBYTECODE=1
PY=/root/autodl-tmp/.venvs/pusht-encoder001/bin/python
CFG=scripts/df/configs/readiness.json
ENCODER_ROOT=/root/autodl-tmp/encoder002
H5=/root/autodl-tmp/pusht-prepared/data001-d4c1d5cd0935762ba6c7bd2fbacf995d9c63b66e/pusht_expert_train.h5
MAN=/root/autodl-tmp/pusht-prepared/data001-d4c1d5cd0935762ba6c7bd2fbacf995d9c63b66e/family_split_manifest.json
# Coordinator chooses fresh writable DF_ROOT; no source/cache overwrite.
"$PY" -B -u -m scripts.df.prepare --hdf5 "$H5" --manifest "$MAN" \
  --encoder-root "$ENCODER_ROOT" --output "$DF_ROOT/assets"
ASSETS="$DF_ROOT/assets/assets.json"
DF_PYTHON="$PY" bash scripts/df/launch.sh --config "$CFG" --assets "$ASSETS" \
  --output "$DF_ROOT/production-plan" --code-revision "$NEW_SHA"
```

The second command is plan-only. Readiness smoke, only after exact review/sync:

```sh
DF_PYTHON="$PY" bash scripts/df/launch.sh --config "$CFG" --assets "$ASSETS" \
  --output "$DF_ROOT/readiness-smoke" --code-revision "$NEW_SHA" \
  --gpu-uuids "$GPU_A" "$GPU_B" "$GPU_C" --smoke
```

Exactly sequential A-seed0 to8, B-seed0 to8, C-seed0 to8, then same A checkpoint
resumed to16:32 optimizer attempts maximum, including unsuccessful/replayed work.
The shared assets-directory smoke budget prevents a second automatic allowance.
Each arm gets one fixed validation-window prediction (A after resume16), with all
50DDIM steps for each of8 generated tokens. No full13534-window sweep. Reports
are visibly `untrained-readiness-smoke-not-scientific-results`. Actual mean update
seconds, GPU peak and exits are recorded; never infer success from dispatch.
Do not repeat/reset a failed smoke or overwrite artifacts. The branch never
falls through to a production run. All six artifacts were preflighted first.

Direct explicit A resume interface (the smoke launcher already supplies this):

```sh
CUDA_VISIBLE_DEVICES="$GPU_A" "$PY" -B -u -m scripts.df.train \
  --config "$CFG" --assets "$ASSETS" --run-id A-seed0 \
  --output "$DF_ROOT/readiness-smoke/runs/diagnostic-A-seed0" \
  --code-revision "$NEW_SHA" --stop-at 16 --smoke --prediction-check \
  --resume "$DF_ROOT/readiness-smoke/runs/diagnostic-A-seed0/step-000008.pt"
```

No default full budget exists.

## Resume and prediction validation

Checkpoints retain model/optimizer, LR/sampler next update, separate noise-level/
noise and global RNG states, identities and cumulative observed time. Initial
state is committed before startup diagnostics. SIGINT/TERM checkpoint at a clean
update boundary; signal only the owned trainer PID, never DataLoader groups.
Explicit resume archives metrics/ledger tails ahead of the last committed binary,
restores its exact state/order, retains persisted model time/work attempts and
reports discarded logical updates. A pending journal makes rollback itself
recoverable after interruption; history replacement is atomic. Original archived
bytes/hashes and receipts remain. Nonfinite/inconsistent identity/history stops
closed; no silent fallback/restart-from-zero. Unknown crash-time tails stay unknown.
Resume SHA is captured before checkpoint retention can prune that input.
Validation uses independent generators and restores model mode, so it does not
advance training streams/order or change frozen weights. Current scopes keep test
closed. Manual full prediction validation is a **later explicit** command:

```sh
CUDA_VISIBLE_DEVICES="$GPU_A" "$PY" -B -u -m scripts.df.validate \
  --config "$CFG" --assets "$ASSETS" --run-id A-seed0 \
  --checkpoint "$FINAL_DF_CHECKPOINT" --output "$PREDICTION_REPORT" \
  --code-revision "$NEW_SHA" --all-validation-windows
```

This requires the final50000-update production checkpoint. `--smoke-one` is the
bounded one-window alternative. Autoregressive context tokens0/1 are clean and
stabilized; future action coordinates are q-noised at the current level using one
epsilon per token, then set exactly when clean. Earlier generated features feed
later tokens. Horizons1/2/4/8 use the fixed saved MLP probe, beside its true-feature
baseline in identical pose units. Latent error is within-arm only. No-visible-row
pusher metrics are null, not a fabricated zero or a failed readiness check.

## Production queue gate and verification scope

Full training remains unlaunched. A future production receipt must contain
`permission:"full-df-training"`, exact `code_revision`, `recipe_digest` printed by
plan mode, and `run_ids:["A-seed0","B-seed0","C-seed0","A-seed1","B-seed1","C-seed1"]`.
Only explicit `--execute --authorization PATH` launches that six-run queue.
Production supports 1..4 distinct leased GPU UUIDs; smoke remains exactly3.
One job/GPU, refill a freed leased slot with the next pending declared run;
startup hashing is staggered by ready handshakes. Resume adds `--resume` and keeps
each run's original DF GPU UUID. Failure requests graceful stops of owned jobs,
records actual exits and never automatically retries. Existing reviewed queue/
lease/resource code is reused; no extra scheduler framework. Live metrics-tail
updates/loss/time are separate from queue-recorded checkpoint counts.

24h/run is a resource guard, not training adequacy or a throughput promise. After
bounded GPU smoke, `50000*observed_mean_update_seconds` is only an early estimate;
report warm-up/startup/validation and contention limitations. No current GPU-time
claim is made by CPU tests. Production controls are batch1024,50k updates,
AdamW5e-4/wd1e-4/betas.9,.999, warmup2500 then constant, final fixed step result.
Checkpoint every5000, keep2; validation-loss diagnostics every1000 on64 fixed rows
are not model selection. No empirical time extension or per-arm early stop.

Five focused synthetic groups cover: cached alignment/identity; train-only scaler;
analytic diffusion/causality; finite cached update/prediction isolation; exact
resume/crash-tail/interrupted-recovery. Reuse previous data/encoder tests. Server
smoke and independent research/PR review remain required; these docs do not claim
those actions occurred.


### Final-checkpoint report recovery

A final checkpoint count alone does not complete a queue run. On explicit queue
resume, the launcher requires a final report matching the committed hash, source,
recipe, run/GPU, counts, time and work-attempt record. A missing/stale report sets
`needs_finalization` while preserving the actual completed count, then dispatches
`train --resume FINAL_CHECKPOINT --stop-at 50000 --finalize-only` before the normal
queue loop (which otherwise excludes count==target). This path validates the full
final state, constructs no model and takes zero optimizer updates. It preserves
any previous report as an immutable byte copy, writes a new finalization report
with null unavailable telemetry, and leaves checkpoint/ledger/history untouched.
Historical queue attempts keep their original exit codes. Production authorization
is still required; smoke never uses this path.
