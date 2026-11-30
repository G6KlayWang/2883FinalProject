"""Fixed six-run inference pool; child owns the existing GPU lease, no retry."""

from pathlib import Path
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from scripts.data.file_io import sha256_file, write_json_new
from scripts.df.runtime import RUN_IDS
from scripts.encoders.interruptions import StopRequest, stop_signals
from scripts.encoders.queue import latest_metrics
from scripts.planning.artifacts import verify_evaluation_source
from scripts.planning.config import PlanningConfig
from scripts.planning.validation import pilot_summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "config",
        "df-config",
        "assets",
        "tasks",
        "simulator-source",
        "production",
        "encoder-checkpoints",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--scope", choices=("pilot", "matched"), required=True)
    parser.add_argument("--pilot-reports", type=Path)
    parser.add_argument("--gpu-uuids", nargs="+", required=True)
    parser.add_argument("--code-revision", required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    verify_evaluation_source(args.code_revision)
    config = PlanningConfig.load(args.config)
    uuids = args.gpu_uuids
    if (
        not 1 <= len(uuids) <= 4
        or len(set(uuids)) != len(uuids)
        or any(not re.fullmatch(r"GPU-[A-Za-z0-9-]+", u) for u in uuids)
    ):
        raise ValueError("Inference pool requires1..4 distinct GPU UUIDs")
    encoders = json.loads(args.encoder_checkpoints.read_text())
    if set(encoders) != set(RUN_IDS):
        raise ValueError("Provide exactly the six selected encoder checkpoint paths")
    if args.scope == "matched":
        if args.pilot_reports is None:
            raise ValueError("Matched launch requires completed six-model pilot")
        pilot_summary(
            args.pilot_reports,
            task_sha256=sha256_file(args.tasks),
            assets_sha256=sha256_file(args.assets),
            revision=args.code_revision,
            config=config,
        )
    commands = {}
    for run_id in RUN_IDS:
        argv = [
            sys.executable,
            "-B",
            "-u",
            "-m",
            "scripts.planning.evaluate",
            "--config",
            str(args.config),
            "--df-config",
            str(args.df_config),
            "--assets",
            str(args.assets),
            "--tasks",
            str(args.tasks),
            "--simulator-source",
            str(args.simulator_source),
            "--run-id",
            run_id,
            "--checkpoint",
            str(args.production / "runs" / run_id / "step-050000.pt"),
            "--encoder-checkpoint",
            str(encoders[run_id]),
            "--output",
            str(args.output / run_id),
            "--scope",
            args.scope,
            "--code-revision",
            args.code_revision,
            "--ready-file",
            str(args.output / "ready" / (run_id + ".json")),
        ]
        if args.pilot_reports is not None:
            argv += ["--pilot-reports", str(args.pilot_reports)]
        commands[run_id] = argv
    if not args.execute:
        print(
            json.dumps(
                {"run_ids": RUN_IDS, "gpu_slots": uuids, "commands": commands}, indent=2
            )
        )
        return
    if args.output.exists():
        raise FileExistsError("Fresh inference queue required; preserve prior outputs")
    args.output.mkdir(parents=True)
    for folder in ("logs", "ready", "exits"):
        (args.output / folder).mkdir()
    write_json_new(
        args.output / "launch.json",
        {
            "scope": args.scope,
            "run_ids": RUN_IDS,
            "code_revision": args.code_revision,
            "gpu_slots": uuids,
            "tasks_sha256": sha256_file(args.tasks),
            "assets_index_sha256": sha256_file(args.assets),
            "encoder_paths_sha256": sha256_file(args.encoder_checkpoints),
            "commands": commands,
            "retry": False,
            "started_at": time.time(),
        },
    )
    pending, active, exits, report_hashes = list(RUN_IDS), {}, {}, {}
    ready_pending = None
    stop, failed, shown = StopRequest(), False, 0.0
    try:
        with stop_signals(stop):
            while pending or active:
                for uuid, child in list(active.items()):
                    process, run_id, log = child
                    code = process.poll()
                    if code is None:
                        continue
                    log.close()
                    write_json_new(
                        args.output / "exits" / (run_id + ".json"),
                        {
                            "run_id": run_id,
                            "exit_code": code,
                            "pid": process.pid,
                            "gpu_uuid": uuid,
                            "finished_at": time.time(),
                        },
                    )
                    if code == 0:
                        report_path = args.output / run_id / "report.json"
                        try:
                            report = json.loads(report_path.read_text())
                            valid = (
                                report["status"] == "completed"
                                and report["run_id"] == run_id
                                and report["code_revision"] == args.code_revision
                                and report["scope"] == args.scope
                                and report["tasks"]
                                == (9 if args.scope == "pilot" else 54)
                                and report["tasks_sha256"] == sha256_file(args.tasks)
                                and report["assets_index_sha256"]
                                == sha256_file(args.assets)
                                and report["planning_recipe_digest"] == config.digest()
                            )
                            if not valid:
                                failed = True
                            else:
                                report_hashes[run_id] = sha256_file(report_path)
                        except (OSError, ValueError, KeyError, TypeError) as error:
                            print(
                                "PLANNING_INVALID_REPORT",
                                run_id,
                                str(error),
                                flush=True,
                            )
                            failed = True
                    exits[run_id] = code
                    del active[uuid]
                    if ready_pending == run_id:
                        ready_pending = None
                    failed = failed or code != 0
                    print("PLANNING_EXIT", run_id, code, flush=True)
                if ready_pending is not None:
                    path = args.output / "ready" / (ready_pending + ".json")
                    if path.exists():
                        record = json.loads(path.read_text())
                        if (
                            record["run_id"] != ready_pending
                            or record["code_revision"] != args.code_revision
                        ):
                            failed = True
                        ready_pending = None
                if failed or stop():
                    pending.clear()
                    for process, run_id, log in active.values():
                        if process.poll() is None:
                            # PID only: process-group signals can kill DataLoader workers.
                            os.kill(process.pid, signal.SIGTERM)
                    # Wait for owned children; no automatic SIGKILL/restart.
                    for process, run_id, log in active.values():
                        process.wait()
                    continue
                free = next((uuid for uuid in uuids if uuid not in active), None)
                if pending and free is not None and ready_pending is None:
                    run_id = pending.pop(0)
                    log = (args.output / "logs" / (run_id + ".log")).open("xb")
                    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=free)
                    try:
                        process = subprocess.Popen(
                            commands[run_id],
                            env=environment,
                            stdin=subprocess.DEVNULL,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            start_new_session=True,
                        )
                    except BaseException:
                        log.close()
                        raise
                    active[free] = (process, run_id, log)
                    ready_pending = run_id
                    print("PLANNING_STARTED", run_id, process.pid, free, flush=True)
                if time.monotonic() - shown >= 15:
                    for process, run_id, log in active.values():
                        row = latest_metrics(args.output / run_id / "progress.jsonl")
                        print(
                            "PLANNING_PROGRESS",
                            run_id,
                            row.get("task_id"),
                            row.get("boundary", {}).get("block"),
                            flush=True,
                        )
                    shown = time.monotonic()
                time.sleep(0.5)
    finally:
        for process, run_id, log in active.values():
            if process.poll() is None:
                os.kill(process.pid, signal.SIGTERM)
        for process, run_id, log in active.values():
            process.wait()
            log.close()
    complete = (
        not failed
        and set(exits) == set(RUN_IDS)
        and set(report_hashes) == set(RUN_IDS)
        and all(code == 0 for code in exits.values())
    )
    receipt = {
        "status": "completed" if complete else "failed",
        "scope": args.scope,
        "exits": exits,
        "report_sha256": report_hashes,
        "finished_at": time.time(),
    }
    if complete and args.scope == "pilot":
        try:
            receipt["pilot_summary"] = pilot_summary(
                args.output,
                task_sha256=sha256_file(args.tasks),
                assets_sha256=sha256_file(args.assets),
                revision=args.code_revision,
                config=config,
            )
        except ValueError as error:
            receipt.update(status="blocked", blocker=str(error))
            complete = False
    write_json_new(args.output / "summary.json", receipt)
    if not complete:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
