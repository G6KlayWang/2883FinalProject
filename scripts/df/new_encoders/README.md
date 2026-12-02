# DF-003 D/E/G fresh runs

This package runs the user-approved D/E/G seed-0 DF models from initialization
to update 200,000. It reads the final ENCODER-003 raw projector feature caches
and the existing DF001 action normalizer. It does not rewrite source assets,
refit action statistics, transform encoder features, resume an old run, or
change the DF update path.

## Prepare the immutable input index

Use the verified DF-003 input map from the operations handoff and the existing
DF001 `assets.json`. The output must not exist.

```sh
python -m scripts.df.new_encoders.prepare \
  --input-map "$DF003_INPUT_MAP" \
  --shared-assets /root/autodl-tmp/df001/assets/assets.json \
  --output /root/autodl-tmp/df003/assets \
  --code-revision "$DF003_SOURCE_REVISION"
```

The command verifies the pinned ENCODER-003 checkpoint, training/evaluation
reports, both split feature/ID caches, MLP pose probe and manifest, family split,
HDF5, and shared normalizer. It writes `assets/assets.json` with `identity_sha256`.
Each `runs/{D,E,G}-seed0` entry binds encoder checkpoint/config/revision and gate
status, feature manifests and row digests for train/validation, the report and
probe hashes, and the null transform; `encoder_feature_space` is explicitly
`raw-projector-output`. D's one approved eligibility exception is
recorded against its exact checkpoint and plan digest; its encoder gate remains
failed.

## Bounded D smoke

The only smoke is eight D-seed0 optimizer updates followed by an exact
checkpoint reload and one fixed known-action prediction window. It requires a
new output path containing `smoke`; its checkpoint/report are marked diagnostic
and cannot serve as a production candidate.

```sh
CUDA_VISIBLE_DEVICES=GPU-7b9849eb-3af9-f27a-4532-ff084aadb39f \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -m scripts.df.new_encoders.train \
  --config scripts/df/new_encoders/configs/deg200k.json \
  --assets /root/autodl-tmp/df003/assets/assets.json \
  --run-id D-seed0 \
  --output /root/autodl-tmp/df003/smoke/runs/D-seed0 \
  --code-revision "$DF003_SOURCE_REVISION" \
  --stop-at 8 --smoke --prediction-check \
  --ready-file /root/autodl-tmp/df003/smoke/ready/D-seed0.json
```

## Production authorization and launch

The one write-once authorization JSON has these fields:

```json
{
  "version": 1,
  "permission": "df003-deg-200k",
  "plan_sha256": "4f837dd00f0c1f383cecc636a2915d703440ebba80eab6a7f773b5e399f3c746",
  "code_revision": "<reviewed DF-003 source revision>",
  "recipe_digest": "<deg200k.json canonical config digest>",
  "assets_sha256": "<assets/assets.json sha256>",
  "run_ids": ["D-seed0", "E-seed0", "G-seed0"],
  "target_updates": 200000,
  "encoder_checkpoint_sha256": {
    "D-seed0": "ac0b2db1d2f6e7793a17d1d387685cd5986458dced12727b8a2ac766993b58bb",
    "E-seed0": "bc0dd200735c10f317b4850618c431560241c2ca9a848437739ee1ace57fad74",
    "G-seed0": "712066156f5f9e729f5bbdc8fcf5ac230585d1f1400fed38ed75d46cc82610c6"
  },
  "gpu_uuid_by_run": {
    "D-seed0": "GPU-7b9849eb-3af9-f27a-4532-ff084aadb39f",
    "E-seed0": "GPU-77a3c1e2-0dbf-f6e4-dedc-2201c54ad598",
    "G-seed0": "GPU-787d7cf7-9845-2011-2645-12e7d9710bc0"
  }
}
```

For each run the wrapper sets its assigned GPU UUID and the three math-thread
environment variables before Python starts. Run IDs and outputs are fixed;
outputs are fresh siblings. There is no resume or partial-target option.

```sh
CUDA_VISIBLE_DEVICES="$RUN_GPU_UUID" \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -m scripts.df.new_encoders.train \
  --config scripts/df/new_encoders/configs/deg200k.json \
  --assets /root/autodl-tmp/df003/assets/assets.json \
  --run-id "$RUN_ID" \
  --output "/root/autodl-tmp/df003/production/runs/$RUN_ID" \
  --code-revision "$DF003_SOURCE_REVISION" --stop-at 200000 \
  --authorization /root/autodl-tmp/df003/production-operations/authorization.json \
  --ready-file "/root/autodl-tmp/df003/production-operations/ready/$RUN_ID.json"
```

The train process independently takes the physical-GPU lease, verifies the
receipt and assets, checks resource limits, and writes checkpoints at every
5,000 updates. Retention is 41 checkpoints, preserving initialization and all
100k/150k/200k milestones. The 24-hour per-run cap is a guard, not an adequacy
claim.

## Durable outputs

Each run directory contains the standard `run_record.json`, `run_state.json`,
`metrics.jsonl`, and `step-*.pt` files, plus window-weighted feature
statistics, timestamped attempt records, and `training_report.json`. The
training report fields include `status`, `run_id`, `code_revision`,
`config_hash`, `recipe_digest`, `assets_sha256`, `authorization_sha256`, the
encoder checkpoint/config/revision and eligibility exception, `gpu_uuid`,
environment/runtime controls, train/validation dataset identities,
`completed_updates`, `attempted_updates`, `work_attempts`, `model_seconds`,
`checkpoint_path`, `checkpoint_sha256`, `checkpoint_role`,
`encoder_feature_space=raw-projector-output`, null
`encoder_feature_transform_sha256`, and optional smoke `prediction_check`. A
matching `attempt-*-report.json` is written for the
completed invocation. Smoke reports have `status=diagnostic` and a diagnostic
checkpoint role; production reports have `status=completed` and a final role.
