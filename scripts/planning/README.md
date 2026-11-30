# Fixed visual-goal closed-loop evaluation

Inference only, validation only, six completed A/B/C × encoder-seed0/1 models.
Training revision is `cd3ced5140fd7a14b696bac8d6e17d46bc7d3e7b`; reports also
record the actual new evaluation revision. Existing DF/data/encoder source must
be byte-identical to that training revision. No training, test, A-prime, probe
refitting or setting selection is performed. Existing training-history summaries
are collected separately by the orchestrator, not recomputed by this package.

## Pinned simulator and environment

Use an isolated evaluation environment with the existing eight encoder dependency
pins/CUDA12.8 setup, adding only `requirements-simulator.txt`. Preserve the original
training environment. Local replay used Python3.13.10; server Python3.12 is the
execution target, not claimed tested here. Thread variables must be1 before
Python imports; `launch.sh` sets them. Existing runtime controls enforce FP32,
no TF32, Torch intra-op2/inter-op1 and resource guards.

`simulator-source.json` pins stable-worldmodel
`21446f1ede6d5284e981bd7b47f432b994e6d812`, four exact source files and five simulator
dependency versions. Create an external namespace source directory with precisely
those four modules at their declared relative paths, obtained from
`https://raw.githubusercontent.com/galilai-group/stable-worldmodel/21446f1ede6d5284e981bd7b47f432b994e6d812/<relative-path>`.
Include its upstream LICENSE; retain the unmodified module bytes. Do not add package
`__init__.py` files: unrelated upstream training imports are deliberately excluded.
The loader validates every source hash and simulator dependency before import.
No gym-pusht substitution or mid-episode state reset is supported.

Bounded local replay evidence is in the original repository's
`doc/team/handoffs/planning001-replay-checkpoint.md` and companion JSON/image.
Eighteen validation episodes,2110 prefix transitions: max pusher/block position
errors2.71e-5/2.88e-5px and wrapped angle2.95e-7rad. Thirty-six same-pose render
comparisons average0.483/255 absolute error. Root accepted engineering continuation
after raw inspection; this is not a preregistered or exhaustive parity claim.
Direct midstate resets drift and are disallowed. Feature-space render parity
remains unmeasured and is not a gate. Historical converter provenance is unresolved.

## Recipe version2: shared highest-level numerical repair

The original16fed937 pilot and its one-replan diagnostic are retained unchanged.
That diagnostic showed finite inputs/x0/return but nonfinite input gradient after
large input growth from highest-level guidance. Version2 uses the actual plain
DDIM modelx0/noise path for tokens whose current label is999. Other labels retain
upstream guidance and adjusted-noise x0 reconstruction, with g=1 unchanged.
The shared objective, tasks, seeds, candidates, model checkpoints and schedule
remain fixed. This is a declared common protocol amendment, not a proven completed
pilot or a claim that all backward numerical hazards are resolved. No retuning.

For this continuation, **do not regenerate tasks**. Operations creates a fresh
copy of the original task directory, leaves all PNG bytes/scopes/bounds/source/
simulator unchanged, and rebinds only evaluation code revision and recipe digest,
with explicit original task hash/source/recipe provenance. Original tasks remain
immutable. The source's strict task identity checks are unchanged. Run one fresh
six-model pilot after review; any further failure is a blocker, not a ladder.

## Initial task preparation (already completed)


Set `PY` to the isolated Python executable and `NEW` to the reviewed clean checkout
revision. Paths below are arguments, not shell defaults. Run from that checkout.

```bash
"$PY" -B -u -m scripts.planning.tasks \
  --config scripts/planning/recipe.json --assets "$ASSETS" \
  --simulator-source "$SIM_SOURCE" --output "$FRESH_TASKS" --code-revision "$NEW"
```

This verifies the HDF5 once, computes min/max on the *same unique complete phase0
TRAIN action rows* used by the saved shared2D normalizer, and freezes63 tasks in
`tasks.json`:54 matched (six distinct episodes per nine validation families,
seed20261130) and9 disjoint pilot (one/family,seed20261201). Offsets are phase0,
with25 following actions available. Already-native-success start/goal pairs are
redrawn during this model-free construction. Start and goal are obtained by exact
episode-start reset plus recorded action prefixes; hidden velocity/contact state
is never inferred from future labels. The goal is the simulator render25 actions
after start; the green target remains fixed. Rendered/stored/difference PNGs and
hashes are saved for every goal. Task selection order/identities and render MAE
are recorded before any model outcomes.

Recorded-action reference executes exactly25 actions and must reproduce the goal
and native success at block5; block10 is not applicable. No-action executes50 zero
relative commands, preserving initial prefix velocity; any successes are reported.
State enters reset/replay and measurement only, never a planner input or objective.

## Copy-last feature reference

```bash
"$PY" -B -u -m scripts.planning.baseline \
  --config scripts/df/configs/readiness.json --assets "$ASSETS" --run-id A-seed0 \
  --prediction-report "$EXISTING_FINAL_PREDICTION_REPORT" \
  --training-run "$PRODUCTION/runs/A-seed0" --output "$FRESH_BASELINE_JSON" \
  --code-revision "$NEW"
```

Repeat for the fixed six IDs. This CPU-only reference copies effective token1
(last observed context) to horizons1/2/4/8, on exactly all13534 existing validation
windows. It reuses cached features and the saved probe/scaling/visibility/error
units. C is transformed once by the existing dataset; A/B remain raw. No image,
encoder or DF checkpoint is loaded, no sampling or fitting. The report binds the
original final prediction report, ledger, encoder/assets and new evaluator source.
It can run independently of simulator/planner outcomes.

## Pilot, then matched evaluation

`ENCODER_PATHS` is a JSON object mapping exactly
`A-seed0,B-seed0,C-seed0,A-seed1,B-seed1,C-seed1` to their selected encoder final
checkpoint paths. Selected seed0 encoders are A-rho10/B-rho10/C-rho0.25; seed1 IDs
are A/B/C-selected-seed1. The child verifies binary checkpoint hashes/configs
against existing assets once, preserving their original source lineage.

```bash
PYTHON="$PY" scripts/planning/launch.sh \
  --config scripts/planning/recipe.json --df-config scripts/df/configs/readiness.json \
  --assets "$ASSETS" --tasks "$FRESH_TASKS/tasks.json" --simulator-source "$SIM_SOURCE" \
  --production "$PRODUCTION" --encoder-checkpoints "$ENCODER_PATHS" \
  --output "$FRESH_PILOT" --scope pilot --gpu-uuids "$GPU1" "$GPU2" "$GPU3" "$GPU4" \
  --code-revision "$NEW" --execute
```

The fixed pool supports1..4 distinct GPU UUIDs, one child/GPU with freed-slot refill.
The child owns the existing nontruncating lease and idle check; the parent holds
no GPU lease. Startup-ready handshakes serialize heavy verification, then inference
overlaps. An operational wrapper should only detach this pool using existing
nohup/setsid/direct-log/DEVNULL conventions, never add a second scheduler. Without
`--execute`, the launcher prints commands only. Outputs must be fresh; no overwrite,
automatic retry or resume/restart framework. Errors stop owned child PIDs gracefully
and preserve partial task/progress/log/exit evidence; no process-group kill/SIGKILL.

After the six successful pilot exits and pooled engineering checks, use the same
command with `--scope matched --pilot-reports "$FRESH_PILOT"` and a fresh matched
output. Both launcher and direct evaluation CLI enforce pilot report and actual
exit-receipt hashes/identities. Gates: finite outputs/nonzero guidance gradient and
same-noise sample effect in all six; pooled clip fraction<=0.5; estimated54-task
runtime<=3600s/model including startup. Distance improvement and simulator success
are reported, never used to tune or gate arms. Any blocker is escalated, not adjusted.
Guidance remains1: no ladder, retuning or extra model trials.

Child CLI is `python -m scripts.planning.evaluate` with the same config/assets/tasks/
simulator/source/scope flags plus `--run-id`, `--checkpoint`, `--encoder-checkpoint`,
`--output`; matched additionally needs `--pilot-reports`. Optional `--ready-file` is
for the pool. Checkpoints stay final50000 and retain the original training revision.

The frozen `recipe.json` specifies H5, up to5 retained observed phase0 context
frames, W<=10, first retained action slot zero. The guided joint action+feature
sampler uses55 pyramid rows/54 transitions,50 actual decreases per future token,
DDIM eta0, stabilization9 (level10 convention), initial noise clamp20 and16 candidates.
Return is terminal-only `-.5*sum((feature-goal)**2)`, guidance1 through predictedx0.
For current labels below999, adjusted noise is used to reconstructx0 before DDIM;
label999 keeps the original plain x0/noise exactly. Unchanged tokens
are restored. Select smallest final terminal distance, de-normalize the first
five-action block with the shared2D scale and clip to frozen TRAIN min/max. Execute
five simulator actions and replan, ten blocks without early stopping. CPU noise
seeds derive from `(20261130,'planning',task_index,replan)` through existing
`keyed_seed`, identical across models. No probe-state objective or future true feature.

Per-run outputs: `identity.json`, fsynced `progress.jsonl`, task started/result JSON,
`report.json` or `failure.json`. Pool outputs logs, actual exits, ready receipts,
`launch.json` and `summary.json` with report hashes. Report native success at any
block boundary and block10; T-position px, wrapped T-angle rad and pusher distance
at final/best boundaries. Best minimizes native4D pusher+T position distance, earliest
tie; full7D native state distance is saved only as a diagnostic. All boundaries,
replan times, proposed/executed actions, clipping and pilot unguided distances remain
visible. Only nine held-out start families and one DF/planner seed limit inference.

## Focused verification and attribution

Three new focused test files cover cached copy-last/C-once alignment, analytic guided
DDIM/pyramid/RNG and metadata refusal/history assembly. Reuse the completed old
DF/data/encoder suites and bounded actual replay evidence; no broad suite rerun.
No trained-model/GPU execution is claimed by these local checks.

Guidance/scheduling adapt the official Diffusion Forcing temporal Transformer main
`475e0bcab87545e48b24b39fb46a81fe59d80594` (`df_base.py`, `df_planning.py`, guided
`models/diffusion.py`); `DFNOTICE` preserves the full custom MIT text. The paper RNN
revision is provenance only, not this architecture. Terminal visual likelihood,
causal H5 token layout, candidate choice/action clipping and task/budget settings are
project adaptations; the upstream maze's noncausal model is not substituted.

This repo is forked from [Boyuan Chen](https://boyuan.space/)'s research template
[repo](https://github.com/buoyancy99/research-template). By its license,
you must keep the above sentence in `README.md` and the `LICENSE` file to
credit the author.

Pinned simulator modules remain unmodified external source, MIT Copyright2026
GalilAI-group; full notice in `SIMULATOR_LICENSE`. DINO-WM's pinned simulator was
read as corroboration only and is not the runtime replacement.
