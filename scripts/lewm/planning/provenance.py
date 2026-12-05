"""Planning-specific source and final predictor lineage; no legacy guard bypass."""

import json
from pathlib import Path
import subprocess

import torch

from scripts.data.file_io import sha256_file
from scripts.lewm.evaluate import _load_run_dataset, _load_final_predictor
from scripts.lewm.evaluation_provenance import (
    TRAINING_REVISION, validate_final_training_artifacts, validate_validation_dataset_identity,
)
from scripts.lewm.config import ACTION_NORMALIZER_DIGEST

BASE_REVISION = '4d357567a51a207b8d943e3f64faa30d2df493ae'
NEW_FILES = {
    'scripts/lewm/planning/__init__.py', 'scripts/lewm/planning/config.py',
    'scripts/lewm/planning/cem.py', 'scripts/lewm/planning/planner.py',
    'scripts/lewm/planning/provenance.py', 'scripts/lewm/planning/evaluate.py',
    'scripts/lewm/planning/merge.py', 'scripts/lewm/planning/README.md',
    'scripts/lewm/planning/tests/test_planning.py',
}


def verify_source(revision):
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    delta = set(subprocess.check_output(['git', 'diff', '--name-only', BASE_REVISION + '...HEAD'], text=True).splitlines())
    if head != revision or delta != NEW_FILES:
        raise ValueError('Planning source differs from the declared additive revision')
    if subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=all'], text=True).strip():
        raise ValueError('Planning requires a clean reviewed checkout')


def select_tasks(tasks, task_ids=None, shard_index=None, shard_count=None):
    if len(tasks) != 54 or [row['task_index'] for row in tasks] != list(range(54)):
        raise ValueError('Require frozen ordered 54 matched tasks')
    if task_ids is not None:
        if shard_index is not None or shard_count is not None or not task_ids or len(set(task_ids)) != len(task_ids):
            raise ValueError('Task IDs must be unique and cannot be combined with sharding')
        selected = [row for row in tasks if row['task_id'] in task_ids]
        if len(selected) != len(task_ids):
            raise ValueError('Unknown task ID')
        return selected
    if shard_index is None and shard_count is None:
        return list(tasks)
    if type(shard_count) is not int or type(shard_index) is not int or not 1 <= shard_count <= 54 or not 0 <= shard_index < shard_count:
        raise ValueError('Shard index/count invalid')
    return [row for row in tasks if row['task_index'] % shard_count == shard_index]


def load_predictor_inputs(training_run, checkpoint, assets, run_id):
    """Read the original final checkpoint and validate the horizon3->9 cache binding."""
    if checkpoint != training_run / 'checkpoints/epoch-100.pt':
        raise ValueError('Only original final epoch100 checkpoint is accepted')
    hashes = {str(path): sha256_file(path) for path in (
        checkpoint, training_run / 'training_report.json', training_run / 'run_state.json',
        training_run / 'run_record.json', assets,
    )}
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    report = json.loads((training_run / 'training_report.json').read_text())
    ledger = json.loads((training_run / 'run_state.json').read_text())
    record = json.loads((training_run / 'run_record.json').read_text())
    identity = validate_final_training_artifacts(
        run_id=run_id, code_revision=TRAINING_REVISION, assets_sha256=hashes[str(assets)],
        checkpoint_sha256=hashes[str(checkpoint)], state=state, report=report, ledger=ledger,
        run_record=record, identity_sha256=state['identity']['run_identity_sha256'], checkpoint_path=checkpoint,
    )
    dataset, encoder = _load_run_dataset(assets, run_id)
    for stored in (identity, report):
        validate_validation_dataset_identity(stored['validation_dataset_identity'], dataset.identity)
        if stored['encoder_assets'] != encoder:
            raise ValueError('Original encoder/cache lineage changed')
    if dataset.normalizer.digest != ACTION_NORMALIZER_DIGEST:
        raise ValueError('Shared action normalizer changed')
    if (run_id.startswith('C-')) != (dataset.transform is not None):
        raise ValueError('C transform must be applied once; other arms raw')
    if run_id == 'D-seed0' and (encoder.get('encoder_eligible') is not False or not encoder.get('eligibility_exception')):
        raise ValueError('D failed-gate raw-feature exception must remain explicit')
    return state, identity, dataset, encoder, hashes


def require_unchanged(hashes):
    for path, digest in hashes.items():
        if sha256_file(Path(path)) != digest:
            raise ValueError('Frozen input changed: ' + path)


def build_model(state, device):
    return _load_final_predictor(state, device=device)
