"""Run a fixed arm/task shard of LEWM CEM MPC on the frozen matched benchmark."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from scripts.data.file_io import sha256_file, write_json_new
from scripts.df.runtime import gpu_ownership
from scripts.encoders.environment import environment_record
from scripts.encoders.interruptions import StopRequest, stop_signals
from scripts.encoders.runtime import require_single_gpu
from scripts.lewm.config import RUN_IDS
from scripts.lewm.evaluate import RANKING_INPUT_HASHES
from scripts.lewm.planning.cem import Solver
from scripts.lewm.planning.config import RECIPE, digest
from scripts.lewm.planning.merge import aggregate
from scripts.lewm.planning.planner import run_task
from scripts.lewm.planning.provenance import (
    build_model, load_predictor_inputs, require_unchanged, select_tasks, verify_source,
)
from scripts.planning.artifacts import load_visual_encoder
from scripts.planning.config import PlanningConfig
from scripts.planning.simulator import PIN, simulator_class
from scripts.planning.tasks import episode_data
from scripts.planning.validation import goal_image_path, validate_tasks
from scripts.ranking.prepare import PLANNING_TASK_REVISION


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    for name in ('assets', 'df001-assets', 'training-run', 'checkpoint',
                 'encoder-checkpoint', 'tasks', 'simulator-source', 'output'):
        result.add_argument('--' + name, type=Path, required=True)
    result.add_argument('--run-id', choices=RUN_IDS, required=True)
    result.add_argument('--code-revision', required=True)
    result.add_argument('--expected-gpu-uuid', required=True)
    result.add_argument('--ready-file', type=Path)
    result.add_argument('--task-ids', nargs='+')
    result.add_argument('--shard-index', type=int)
    result.add_argument('--shard-count', type=int)
    return result


def main():
    args = parser().parse_args()
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.resolve())
    verify_source(args.code_revision)
    if args.output.exists():
        raise FileExistsError('Planning shard output must be fresh; do not retry in place')
    checkout = Path(__file__).resolve().parents[3]
    protected = (checkout, args.training_run, args.assets.parent, args.df001_assets.parent,
                 args.encoder_checkpoint.parent, args.tasks.parent, args.simulator_source)
    if any(p == args.output or p in args.output.parents or args.output in p.parents for p in protected):
        raise ValueError('Output overlaps source or frozen input root')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != args.expected_gpu_uuid:
        raise ValueError('CUDA_VISIBLE_DEVICES must equal the assigned GPU UUID')
    tasks_hash = sha256_file(args.tasks)
    df001_hash = sha256_file(args.df001_assets)
    if tasks_hash != RANKING_INPUT_HASHES['tasks'] or df001_hash != RANKING_INPUT_HASHES['df001_assets']:
        raise ValueError('Planning requires the frozen matched-v2 tasks and DF001 binding')
    tasks_record = json.loads(args.tasks.read_text())
    selected = select_tasks(tasks_record['scopes']['matched'], args.task_ids,
                            args.shard_index, args.shard_count)
    args.output.mkdir(parents=True, exist_ok=False)
    completed, task_hashes = [], {}
    started = time.monotonic()
    try:
        state, training, dataset, encoder_identity, hashes = load_predictor_inputs(
            args.training_run, args.checkpoint, args.assets, args.run_id)
        hashes.update({str(args.tasks): tasks_hash, str(args.df001_assets): df001_hash,
                       str(args.encoder_checkpoint): sha256_file(args.encoder_checkpoint)})
        if hashes[str(args.encoder_checkpoint)] != encoder_identity['encoder_checkpoint_sha256']:
            raise ValueError('Encoder checkpoint differs from original training assets')
        validate_tasks(tasks_record, dataset.prepared, PlanningConfig(),
                       assets_sha256=df001_hash, revision=PLANNING_TASK_REVISION,
                       normalizer=dataset.normalizer)
        identity = {
            'run_id': args.run_id, 'code_revision': args.code_revision,
            'training_revision': training['code_revision'], 'training_identity': training,
            'checkpoint_sha256': hashes[str(args.checkpoint)],
            'assets_sha256': hashes[str(args.assets)], 'encoder_identity': encoder_identity,
            'tasks_sha256': tasks_hash, 'df001_assets_sha256': df001_hash,
            'recipe': RECIPE, 'recipe_digest': digest(), 'simulator': PIN,
            'dataset_identity': dataset.identity,
            'disclosure': 'Same54 validation tasks and metrics as DF; different planner (CEM vs guided diffusion); LEWM history<=3. D raw failed-gate exception retained.',
        }
        write_json_new(args.output / 'identity.json', identity)
        with ExitStack() as stack:
            stack.enter_context(gpu_ownership(args.expected_gpu_uuid))
            uuid = require_single_gpu()
            if uuid != args.expected_gpu_uuid:
                raise ValueError('Visible GPU differs from the assigned UUID')
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.benchmark = False
            torch.set_float32_matmul_precision('highest')
            model = build_model(state, 'cuda:0')
            encoder = load_visual_encoder(args.encoder_checkpoint, encoder_identity,
                                          dataset, device='cuda:0')
            solver = Solver(model)
            env = simulator_class(args.simulator_source)(resolution=224, relative=True)
            stack.callback(env.close)
            stop = StopRequest()
            stack.enter_context(stop_signals(stop))
            stream = stack.enter_context((args.output / 'progress.jsonl').open('x'))
            torch.cuda.reset_peak_memory_stats()
            def progress(row):
                stream.write(json.dumps(row, allow_nan=False) + '\n')
                stream.flush()
                print('LEWM_PLANNING_BLOCK', args.run_id, row['task_id'],
                      row['boundary']['block'], flush=True)
            if args.ready_file is not None:
                args.ready_file.parent.mkdir(parents=True, exist_ok=True)
                write_json_new(args.ready_file, {
                    'run_id': args.run_id, 'code_revision': args.code_revision,
                    'gpu_uuid': uuid, 'pid': os.getpid(),
                    'task_ids': [t['task_id'] for t in selected], 'recipe_digest': digest(),
                })
            for original in selected:
                if stop():
                    raise InterruptedError('Planning stop requested; no automatic retry')
                task = dict(original, _bounds=tasks_record['action_bounds'])
                initial, actions = episode_data(dataset.prepared, task['episode_id'])
                with Image.open(goal_image_path(args.tasks.parent, task)) as image:
                    goal = np.asarray(image.convert('RGB'))
                write_json_new(args.output / (task['task_id'] + '-started.json'), {
                    'run_id': args.run_id, 'task_id': task['task_id'],
                    'started_at_unix': time.time(), 'tasks_sha256': tasks_hash,
                })
                result = run_task(env, encoder, dataset, task, initial, actions, goal,
                                  solver, device='cuda:0', progress=progress, stop_requested=stop)
                result['run_id'] = args.run_id
                path = args.output / (task['task_id'] + '.json')
                write_json_new(path, result)
                task_hashes[task['task_id']] = sha256_file(path)
                completed.append(result)
                print('LEWM_PLANNING_TASK_DONE', args.run_id, task['task_id'],
                      'completed', len(completed), '/', len(selected), flush=True)
            require_unchanged(hashes)
            report = {
                'status': 'completed', 'identity': identity,
                'run_id': args.run_id, 'code_revision': args.code_revision,
                'selected_task_ids': [task['task_id'] for task in selected],
                'task_report_sha256': task_hashes, 'optimizer_updates': 0,
                **aggregate(completed),
                'shard_index': args.shard_index, 'shard_count': args.shard_count,
                'evaluation_gpu_uuid': uuid, 'evaluation_gpu_name': torch.cuda.get_device_name(0),
                'environment': environment_record(), 'input_sha256': hashes,
                'peak_gpu_memory_bytes': torch.cuda.max_memory_allocated(),
                'evaluation_seconds': time.monotonic() - started,
                'runtime_expert_comparison': 'omitted; no smoke/pilot per latest direct-start instruction',
            }
            write_json_new(args.output / 'report.json', report)
            print('LEWM_PLANNING_REPORT', args.output / 'report.json', flush=True)
    except BaseException as error:
        write_json_new(args.output / 'failure.json', {
            'status': 'failed', 'run_id': args.run_id, 'code_revision': args.code_revision,
            'completed_tasks': len(completed), 'task_report_sha256': task_hashes,
            'exception': type(error).__name__, 'message': str(error),
        })
        raise


if __name__ == '__main__':
    main()
