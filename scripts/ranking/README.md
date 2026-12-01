# Validation action-ranking diagnostic

This package implements Step 1 of the reviewed RANKING-001 protocol. It scores
the same frozen 54 matched validation tasks for all six completed DF models. It
does not train, open the test split, change the guided planner, select an arm, or
retune a model. The separate fixed CEM comparison is delivered only after this
ranking candidate is frozen and reviewed.

## Pinned inputs and outputs

Use the `assets.json`, matched-v2 `tasks.json`, task directory, HDF5, feature
caches, selected encoder checkpoints, final DF checkpoints, and simulator source
already prepared for planning-v2. `--code-revision` is the exact clean ranking
checkout revision. `tasks.json` remains bound to planning revision
`3368e757bdc40cd6549e1a5d34ecbf857ac58105`; do not rewrite it. The candidate
builder uses the same v2 planning recipe and pinned stable-worldmodel simulator.
Only the new `scripts/ranking` package differs from the planning checkout.

The one-time preparation command builds and hashes candidates before any model
call, then simulates each candidate once and saves common states and terminal
frames:

```bash
python -m scripts.ranking.prepare \
  --config scripts/planning/recipe.json \
  --assets "$ASSETS" --tasks "$TASKS" \
  --simulator-source "$SIM_SOURCE" \
  --output "$CANDIDATES" --code-revision "$NEW"
```

`$CANDIDATES` must be a fresh directory. It contains:

- `candidates.json`: canonical deterministic action sequences, labels, source
  episodes/offsets, train-range diagnostics, and full task/assets/simulator
  provenance. Order is E, 63 distinct-episode D, N-0.1, N-0.3, N-1.0, H.
- `outcomes.npz`: `states` float32 `(54,68,6,7)` containing the start and five
  block boundaries, and `terminal_images` uint8 `(54,68,96,96,3)` containing
  exact Pillow-bilinear resize inputs used by the encoders.
- `index.json`: candidate/outcome hashes and shapes, source identities, exact
  start-state match count, expert exact-goal replay count, and finite-state check.

The builder requires all 54 starts to reproduce exactly, all 54 expert sequences
to reach the frozen goal state exactly, and all simulator states to be finite.
Any failure aborts preparation before model inference.

## Per-model ranking and pooled triage

Run one worker per frozen run ID (`A-seed0`, `B-seed0`, `C-seed0`, `A-seed1`,
`B-seed1`, `C-seed1`) on an owned idle GPU. The existing child acquires its own
GPU lease. Give every run a fresh output directory and unique ready-file:

```bash
CUDA_VISIBLE_DEVICES="$GPU_UUID" \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BLOSC_NTHREADS=1 \
python -m scripts.ranking.evaluate \
  --config scripts/planning/recipe.json \
  --df-config scripts/df/configs/readiness.json \
  --assets "$ASSETS" --tasks "$TASKS" --simulator-source "$SIM_SOURCE" \
  --candidates "$CANDIDATES" --checkpoint "$DF_CHECKPOINT" \
  --encoder-checkpoint "$ENCODER_CHECKPOINT" --run-id "$RUN_ID" \
  --output "$RUNS/$RUN_ID" --ready-file "$READY/$RUN_ID.json" \
  --code-revision "$NEW"
```

The DF path must name `step-050000.pt`; the existing planning artifact loaders
verify both model identities and the selected encoder binding. Each run writes
one task JSON with 68 scores, all six simulator states per candidate, ranks,
correlations, physical distances and success; `progress.jsonl`; and a `report.json`
or `failure.json`. No automatic retry or overwrite is supported.

The external controller records an actual exit receipt at
`$RUNS/exits/$RUN_ID.json` after the worker exits:

```json
{"run_id":"A-seed0","exit_code":0,"report_sha256":"<sha256>","candidate_sha256":"<sha256>"}
```

Only after six exit-zero receipts and matching reports, run the pooled summary:

```bash
python -m scripts.ranking.summarize \
  --runs-root "$RUNS" --output "$FRESH_SUMMARY.json" \
  --code-revision "$NEW"
```

The summary verifies six reports and all 324 per-task hashes, then applies the
fixed resource-allocation rule: pooled median one-based average-tie expert rank
among E plus 63 D candidates `<= 6.4` authorizes the fixed CEM comparison. A
larger median stops the sequence for user notification. This threshold is a
triage rule only, not causal evidence or model selection. CEM execution is a
later reviewed immutable source delta; no training command exists here.

## Sampler and score details

`sample_known_actions` adapts `scripts.df.diffusion.sample_action_conditioned`
for one-to-five observed context tokens and five generated future tokens. Each
candidate receives its known normalized actions in the ten action coordinates;
no future feature is exposed. For each generated token, one original CPU noise
row is expanded across the candidate batch. The same keyed seed is reused for
all six models on a task. Two-context output is checked against generated tokens
1–5 of the existing sampler.

Predicted score is squared 128-D terminal feature distance to the encoder output
of the frozen simulator goal image. The true-feature control uses the same
encoder on each saved candidate terminal image. Ties use average ranks; the
expert rank is one-based among the 64 recorded sequences (E and 63 D). Spearman
correlations are reported for the 64-sequence primary population and all 68
sequences as a secondary population. Results remain per model and per task;
the pooled 324 pairs are descriptive and do not treat model-task rows as
independent training replications.
