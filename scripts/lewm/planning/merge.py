"""Merge successful matched-task shards with exact six-arm 54-task coverage."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.data.file_io import sha256_file, write_json_new
from scripts.lewm.config import RUN_IDS
from scripts.lewm.planning.provenance import verify_source


def validate_coverage(rows):
    if len(rows) != 54 or sorted(row['task_index'] for row in rows) != list(range(54)) or {row['task_id'] for row in rows} != {f'matched-{i:03d}' for i in range(54)}:
        raise ValueError('Exactly once-only matched54 coverage is required')
    if any(row['task_id'] != f"matched-{row['task_index']:03d}" for row in rows):
        raise ValueError('Task ID/index mismatch')


def aggregate(rows):
    return {
        'tasks': len(rows), 'families': len({row['family_id'] for row in rows}),
        'success_any_count': sum(row['success_any'] for row in rows),
        'success_final_count': sum(row['final']['native_success'] for row in rows),
        'final_medians': {key: float(np.median([row['final'][key] for row in rows])) for key in (
            'native_position_distance', 'native_state_distance', 'T_position_px', 'T_angle_rad', 'pusher_position_px')},
        'best_medians': {key: float(np.median([row['best'][key] for row in rows])) for key in (
            'native_position_distance', 'T_position_px', 'T_angle_rad', 'pusher_position_px')},
        'clipped_components': sum(row['clipped_components'] for row in rows),
        'action_components': sum(row['action_components'] for row in rows),
        'task_seconds_sum': sum(row['task_seconds'] for row in rows),
    }


def merge(shards, revision):
    by_run = {run_id: [] for run_id in RUN_IDS}
    identities, evidence = {}, {}
    common = None
    for item in shards:
        report_path, exit_path = Path(item['report']), Path(item['exit_receipt'])
        if sha256_file(report_path) != item['report_sha256'] or sha256_file(exit_path) != item['exit_receipt_sha256']:
            raise ValueError('Shard report/exit byte hash changed')
        report, receipt = json.loads(report_path.read_text()), json.loads(exit_path.read_text())
        identity = report['identity']
        run_id = identity['run_id']
        if run_id not in RUN_IDS or report.get('status') != 'completed' or identity['code_revision'] != revision or report.get('optimizer_updates') != 0:
            raise ValueError('Unsuccessful or incompatible planning shard')
        if receipt.get('run_id') != run_id or type(receipt.get('exit_code')) is not int or receipt['exit_code'] != 0 or receipt.get('report_sha256') != item['report_sha256']:
            raise ValueError('Shard lacks matching actual successful exit')
        shared = {key: identity[key] for key in ('code_revision', 'tasks_sha256', 'df001_assets_sha256', 'recipe', 'recipe_digest', 'simulator')}
        if common is None:
            common = shared
        if shared != common:
            raise ValueError('Shard common provenance mismatch')
        if run_id in identities and identities[run_id] != identity:
            raise ValueError('Shard checkpoint/asset/run provenance mismatch')
        identities[run_id] = identity
        paths = report['task_report_sha256']
        if len(paths) != report['tasks'] or set(paths) != set(report['selected_task_ids']):
            raise ValueError('Shard task coverage differs from its receipt')
        for task_id, digest in paths.items():
            path = report_path.parent / (task_id + '.json')
            if sha256_file(path) != digest:
                raise ValueError('Per-task report byte hash changed')
            row = json.loads(path.read_text())
            if row.get('run_id') != run_id or row.get('task_id') != task_id or len(row.get('boundaries', [])) != 10 or len(row.get('replans', [])) != 10:
                raise ValueError('Partial or incompatible per-task result')
            by_run[run_id].append(row)
        evidence[str(report_path)] = item['report_sha256']
        evidence[str(exit_path)] = item['exit_receipt_sha256']
    for rows in by_run.values():
        validate_coverage(rows)
    populations = {tuple(sorted((r['task_index'], r['episode_id'], r['family_id'], r['offset']) for r in rows)) for rows in by_run.values()}
    if len(populations) != 1:
        raise ValueError('Six arms do not share the same tasks')
    return {'status': 'completed', 'code_revision': revision, 'common_identity': common,
            'input_sha256': evidence, 'identities': identities,
            'runs': {run_id: aggregate(rows) for run_id, rows in by_run.items()},
            'tasks_per_run': 54, 'optimizer_updates': 0,
            'limits': 'One seed per arm;54 paired validation tasks in9families;no independent replicate or winner claim. LEWM uses shared CEM, DF used guided diffusion; same tasks/metrics, different planner. D raw failed gate exception retained.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--code-revision', required=True)
    args = parser.parse_args()
    verify_source(args.code_revision)
    if args.output.exists():
        raise FileExistsError('Fresh merged output required')
    result = merge(json.loads(args.inputs.read_text())['shards'], args.code_revision)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json_new(args.output, result)
    print('LEWM_PLANNING_MERGED', args.output, flush=True)


if __name__ == '__main__':
    main()
