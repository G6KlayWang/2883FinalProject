# LEWM closed-loop CEM planning

This is the shared fixed CEM planner for six original final LEWM predictors.
No learned parameter changes. The frozen task/goal, simulator, native success,
physical error units, best-boundary rule and 50-env-step budget are the same as
DF. Action proposal is different: LEWM uses CEM, DF used guided diffusion.

The solver rule follows lucas-maes/le-wm@8edfeb336732b5f3ce7b8b210d0ba370a09e2cac
config/eval/solver/cem.yaml and jepa.py criterion, plus stable-worldmodel
solver/cem.py@64673b0bceffb3787c5fb1bdc17a4ebb2c9bcc9b (SHA256
a6662e7f1f2c6ecaf0a8527255d531aa05ed583339aabdf2798d0206382ef51b).
The upstream class is reimplemented with project component interfaces; no new
package is required. See the parent LEWM NOTICE.md for architecture attribution.

Exactly300 candidates in a batch,30 iterations,30 elites; initial mean0/std1,
candidate0=currentmean, elite mean/sample std(ddof1), no floor/smoothing/candidate
clipping/early exit. Return final mean, not best sampled candidate. Ties use
stable ascending argsort. Goal cost sums squared terminal128D feature errors.
CEM receives normalized5x10 actions; only execution is inverted/clipped to frozen
train bounds. Shift previous final mean one block, zero-pad last block, resetstd1.

Per-task/replan noise = NumPy default_rng(keyed_seed(20261130,
"lewm-cem-population",task_index,replan)).standard_normal((30,300,5,10)),
one CPU call castfloat32. Thus all arms and shard layouts share populations.
Use <=3 REAL observed feature frames, joined by normalized EXECUTED action
blocks. Generated rollout features remain local to candidate scoring. C saved
transform once; other armsraw. D's failed-gate raw-feature exception is retained.
All calls are FP32 model.eval inference, no autocast or gradients.

Upstream PushT evaluation uses5-block lookahead/executes5 blocks, two solves in
50steps, default history1, zero restart each solve and50 seeded episodes. This
benchmark uses5-block lookahead/executes1block,10solves, warmstart active, <=3real
frames,54frozen tasks, train-range clipping and keyed noise. Report this adaptation.

From the reviewed/published clean planning checkout:

    python -m scripts.lewm.planning.evaluate --run-id A-seed0 --assets ASSETS --df001-assets DF001 --training-run RUN --checkpoint RUN/checkpoints/epoch-100.pt --encoder-checkpoint ENCODER --tasks TASKS --simulator-source SOURCE --output FRESH --code-revision HEAD_SHA --expected-gpu-uuid UUID --shard-index 0 --shard-count 2

Set CUDA_VISIBLE_DEVICES to the exact UUID. All input/output paths can be
absolute. --task-ids matched-000 matched-001 is an alternative to --shard-index
and --shard-count. Omitting both selects54. Each worker loads its checkpoint
once. No resume/retry/overwriting. User authorizes direct full evaluation; no
smoke/pilot. The optional reference comparison was omitted per direct-start
instruction. Source guard is planning-specific, existing source remains exact.

Each fresh shard writes identity.json, progress.jsonl, per-task -started.json
and task JSON, then report.json on success; failure.json on an exception.
Report has identity, task_report_sha256, selected_task_ids, tasks, both success
counts, optimizer_updates0, GPU/runtime/environment and per-taskclip/runtime.
Per-replan trace: seed, initialmean cost, finalelite mean cost, finalmean cost,
raw/executed first block, fullnormalizedplan, clippedcount and seconds.
Boundary states are measurements only and never enter model/optimizer inputs.

CPU merge:

    python -m scripts.lewm.planning.merge --inputs SHARDS.json --output NEW.json --code-revision HEAD_SHA

SHARDS.json = {"shards":[{"report":"/path/report.json","report_sha256":"...",
"exit_receipt":"/path/exit.json","exit_receipt_sha256":"..."}, ...]}.
Exit receipt must bind run_id, integerexit_code0, and report_sha256. Exactly54
unique tasks per each of6arms and common source/recipe/task provenance are
required. Split/shard assignment does not change seeds. No winner/independent
replicate claim; one seed per arm,54paired tasks in9families.
