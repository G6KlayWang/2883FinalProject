# Fixed CEM comparison

This package implements PLANNING-003 over the already frozen planning pilot
and matched validation tasks. It performs inference only: no training, test
split access, guided-planner change, candidate tuning, or automatic retry.

## Fixed search

Every model uses the same CEM settings: 25 normalized 2-D actions, population
256, four iterations, 32 elites, and a per-coordinate standard-deviation floor
of 0.05. Search starts from zero mean/unit standard deviation; subsequent
replans shift the previous mean left by five actions, zero the last five, and
reset standard deviation to one. The optimizer refits the mean and population
standard deviation (`ddof=0`) from the lowest-scoring elites.

Candidates are scored by the shared `scripts.ranking.sampling.sample_known_actions`
adapter. It generates five future tokens conditioned on up to five observed
tokens, with known candidate actions and no future feature input. The score is
the squared 128-D terminal feature distance to the frozen goal feature. Every
candidate shares sampler noise within an iteration; the same keyed sampler
seed is reset for all four iterations and all six models. Population draws use
a separate per-task/per-replan generator. The first five actions of the final
mean are inverse-normalized, clipped to the shared train-split min/max, and
executed as five simulator actions. There are ten replans per task.

The nine-task pilot for each model is a function and timing readout only. It
records finite completion, clip fraction, and mean search time per replan.
Neither a numerical clipping/time threshold nor success-based tuning is
applied. Matched evaluation requires all six pilot reports plus exit-zero
receipts that bind their report hashes; it does not select or retune models.

## Worker command

Run one process per selected run ID on an exclusively leased idle GPU. Use the
same clean reviewed CEM revision for all workers, fresh per-run outputs, and
unique ready files. Set thread limits before Python starts:

```bash
CUDA_VISIBLE_DEVICES="$GPU_UUID" \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BLOSC_NTHREADS=1 \
python -m scripts.ranking.cem.evaluate \
  --config scripts/planning/recipe.json \
  --df-config scripts/df/configs/readiness.json \
  --assets "$ASSETS" --tasks "$TASKS" \
  --simulator-source "$SIMULATOR_SOURCE" \
  --checkpoint "$DF_CHECKPOINT" \
  --encoder-checkpoint "$ENCODER_CHECKPOINT" \
  --run-id "$RUN_ID" --scope pilot \
  --output "$PILOT_ROOT/$RUN_ID" \
  --ready-file "$READY_ROOT/$RUN_ID.json" \
  --code-revision "$CEM_REVISION"
```

Repeat for all six frozen run IDs. The task file is the existing immutable
planning-v2 `tasks.json`; `--scope pilot` selects its nine tasks per validation
family, while `--scope matched` selects its 54 matched tasks. No task file is
rewritten. Each worker verifies source revision, task/assets/simulator
identity, selected encoder, final 50,000-update DF checkpoint, and runtime
controls before inference.

After every pilot worker exits, the external controller writes
`$PILOT_ROOT/exits/<RUN_ID>.json` atomically, for example:

```json
{
  "run_id": "A-seed0",
  "exit_code": 0,
  "report_sha256": "<sha256 of A-seed0/report.json>",
  "cem_recipe_digest": "<digest printed in report.json>",
  "gpu_uuid": "<GPU UUID from report.json>"
}
```

Only after all six exit-zero receipts exist may matched workers start. Supply
`--pilot-reports "$PILOT_ROOT"` to each matched worker. The worker checks each
report and receipt against the current revision, task/assets/recipe digests,
expected run ID, finite readouts, and exact report hash.

Each fresh output directory contains `identity.json`, `progress.jsonl`, one
JSON result per task, and a final `report.json`; failures preserve partial
progress and add `failure.json`. The controller, not the worker, records the
actual process exit receipt. Pilot reports include the pooled clip fraction
and mean search seconds per replan. Matched reports retain the hash-bound pilot
readout. These values describe runtime and behavior; they do not trigger
retuning.
