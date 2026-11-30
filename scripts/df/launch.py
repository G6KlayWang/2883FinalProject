"""Six declared independent runs with slot refill; explicit32-update smoke branch."""

import argparse
import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace
from scripts.data.file_io import sha256_file, write_json_new
from scripts.encoders.checkpoints import load_checkpoint
from scripts.encoders.devices import GpuLeases, verify_idle_gpus
from scripts.encoders.environment import environment_record
from scripts.encoders.interruptions import StopRequest, stop_signals
from scripts.encoders.queue import QueueRunner, latest_metrics
from scripts.encoders.queue_state import QueueStore
from scripts.df.config import load_config
from scripts.df.runtime import RUN_IDS, configure, validate_authorization
from scripts.df.train import DEFAULT_CONFIG, run_identity
from scripts.df.runtime import verify_source
from scripts.df.recovery import recover_tail


def valid_final_report(directory: Path, run: dict) -> bool:
    """A committed count alone never proves final reporting completed."""
    try:
        ledger = json.loads((directory / "run_state.json").read_text())
        report = json.loads((directory / "training_report.json").read_text())
        checkpoint = directory / ledger["last_checkpoint_name"]
        return (
            checkpoint.is_file()
            and report["status"] == "completed"
            and report["run_id"] == run["run_id"]
            and report["code_revision"] == run["code_revision"]
            and report["config_hash"] == run["config_hash"]
            and report["gpu_uuid"] == run["gpu_uuid"]
            and report["checkpoint_sha256"] == ledger["last_checkpoint_sha256"]
            and Path(report["checkpoint"]).resolve() == checkpoint.resolve()
            and report["model_seconds"] == ledger["model_seconds"]
            and report["work_attempts"] == ledger["work_attempts"]
            and all(
                item[key] == run["max_updates"]
                for item in (ledger, report)
                for key in ("completed_updates", "attempted_updates")
            )
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


class DFQueueRunner(QueueRunner):
    def _poll(self) -> bool:
        failed = super()._poll()
        for run in self.store.state["runs"]:
            if run["state"] != "completed":
                continue
            if not valid_final_report(self.store.root / "runs" / run["run_id"], run):
                run["state"] = "failed"
                self.store.save()
                self.store.event("df-final-report-invalid", run_id=run["run_id"])
                failed = True
            elif run.pop("needs_finalization", False):
                self.store.save()
        return failed

    def run(self, stop: StopRequest | None = None) -> int:
        stop = stop if stop is not None else StopRequest()
        try:
            # The generic queue excludes count==target. Dispatch this explicit
            # report-only path first, with the true committed count unchanged.
            for run in self.store.state["runs"]:
                if not run.get("needs_finalization"):
                    continue
                if stop():
                    return 130
                self._launch(run, run["gpu_uuid"], run["max_updates"], None)
                run["attempts"][-1]["purpose"] = "zero-update-finalization"
                self.store.save()
                while self.active:
                    if self._poll():
                        self._stop_owned("finalization failure")
                        return 2
                    if stop():
                        self._stop_owned("supervisor stopped during finalization")
                        return 130
                    time.sleep(self.poll)
            return super().run(stop)
        except BaseException:
            self._stop_owned("finalization exception")
            raise

    def _show(self, force: bool = False) -> None:
        if not self.display_enabled or (
            not force and time.monotonic() - self.last_display < 15
        ):
            return
        self.last_display = time.monotonic()
        try:
            rows = []
            for run in self.store.state["runs"]:
                metric = latest_metrics(
                    self.store.root / "runs" / run["run_id"] / "metrics.jsonl"
                )
                rows.append(
                    {
                        "run_id": run["run_id"],
                        "state": run["state"],
                        "live_update": metric.get("update", run["completed_updates"]),
                        "queue_recorded_updates": run["completed_updates"],
                        "target": run["max_updates"],
                        "action_loss": metric.get("action"),
                        "feature_loss": metric.get("feature"),
                        "total_loss": metric.get("total"),
                        "model_seconds": metric.get("model_seconds"),
                        "last_update_seconds": metric.get("update_seconds"),
                        "gpu_uuid": run["gpu_uuid"],
                    }
                )
            print(
                json.dumps({"phase": self.store.state["phase"], "runs": rows}),
                file=self.stream,
                flush=True,
            )
        except (BrokenPipeError, OSError, ValueError):
            self.display_enabled = False


def command(
    args,
    run_id: str,
    output: Path,
    target: int,
    resume: Path | None,
    *,
    lease_fd: int,
    ready: Path | None = None,
    prediction: bool = False,
    finalize_only: bool = False,
) -> list[str]:
    result = [
        sys.executable,
        "-B",
        "-u",
        "-m",
        "scripts.df.train",
        "--config",
        str(args.config),
        "--assets",
        str(args.assets),
        "--run-id",
        run_id,
        "--output",
        str(output),
        "--code-revision",
        args.code_revision,
        "--stop-at",
        str(target),
        "--lease-fd",
        str(lease_fd),
    ]
    result += (
        ["--smoke"] if args.smoke else ["--authorization", str(args.authorization)]
    )
    if resume:
        result += ["--resume", str(resume)]
    if ready:
        result += ["--ready-file", str(ready)]
    if prediction:
        result += ["--prediction-check"]
    if finalize_only:
        result += ["--finalize-only"]
    return result


def reconcile(store: QueueStore, args, config) -> None:
    """No live owner after leases+idle check; explicit resume preserves failed attempts."""
    for run in store.state["runs"]:
        directory = store.root / "runs" / run["run_id"]
        if run["state"] == "pending":
            continue
        if (directory / "nonfinite-failure.json").exists():
            raise ValueError("Nonfinite DF run preserved; no automatic fallback")
        ledger = json.loads((directory / "run_state.json").read_text())
        checkpoint = directory / ledger["last_checkpoint_name"]
        if sha256_file(checkpoint) != ledger["last_checkpoint_sha256"]:
            raise ValueError("DF queue checkpoint hash mismatch")
        state = load_checkpoint(checkpoint)
        expected = run_identity(
            SimpleNamespace(**{**vars(args), "run_id": run["run_id"]}), run["gpu_uuid"]
        )
        if (
            state.get("kind") != "diffusion-forcing"
            or state["identity"]["recipe"] != config.digest()
            or state["identity"]["run"] != expected
            or ledger["identity"] != state["identity"]
            or json.loads((directory / "run_record.json").read_text())["identity"]
            != state["identity"]
        ):
            raise ValueError("DF queue resume identity mismatch")
        ledger = recover_tail(directory, ledger, state, checkpoint)
        count = state["completed_updates"]
        if (
            state["attempted_updates"] != count
            or state["sampler_next_update"] != count
            or state["scheduler_next_update"] != count
        ):
            raise ValueError("DF checkpoint cursor mismatch")
        needs_finalization = count == config.max_updates and not valid_final_report(
            directory, run
        )
        run.update(
            completed_updates=count,
            state=(
                "completed"
                if count == config.max_updates and not needs_finalization
                else "paused"
            ),
            needs_finalization=needs_finalization,
        )
        store.event(
            "df-reconciled-checkpoint",
            run_id=run["run_id"],
            completed_updates=count,
            checkpoint_sha256=ledger["last_checkpoint_sha256"],
            model_seconds=ledger["model_seconds"],
        )
    store.save()


def smoke(args, leases) -> int:
    """A8/B8/C8/A-resume16; the branch returns and never enters production."""
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "logs").mkdir()
    stop = StopRequest()
    plan = [
        ("A-seed0", 8, False),
        ("B-seed0", 8, True),
        ("C-seed0", 8, True),
        ("A-seed0", 16, True),
    ]
    write_json_new(
        args.output / "smoke-plan.json",
        {
            "optimizer_update_cap": 32,
            "plan": plan,
            "assets_sha256": sha256_file(args.assets),
            "source_revision": args.code_revision,
        },
    )
    with stop_signals(stop):
        for number, (run_id, target, prediction) in enumerate(plan):
            gpu = args.gpu_uuids[("A-seed0", "B-seed0", "C-seed0").index(run_id)]
            output = args.output / "runs" / ("diagnostic-" + run_id)
            resume = None
            if output.exists():
                ledger = json.loads((output / "run_state.json").read_text())
                resume = output / ledger["last_checkpoint_name"]
            argv = command(
                args,
                run_id,
                output,
                target,
                resume,
                lease_fd=leases.fd(gpu),
                prediction=prediction,
            )
            log = args.output / "logs" / f"{number}-{run_id}.log"
            with log.open("xb") as handle:
                child = subprocess.Popen(
                    argv,
                    stdin=subprocess.DEVNULL,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    env={
                        **os.environ,
                        "CUDA_VISIBLE_DEVICES": gpu,
                        "PYTHONDONTWRITEBYTECODE": "1",
                    },
                    pass_fds=(leases.fd(gpu),),
                    start_new_session=True,
                )
                signalled = False
                while child.poll() is None:
                    if stop() and not signalled:
                        os.kill(child.pid, signal.SIGTERM)
                        signalled = True
                    time.sleep(0.25)
                code = child.returncode
            write_json_new(
                args.output / "logs" / f"{number}-{run_id}.exit.json",
                {"exit_code": code, "argv": argv},
            )
            if code or stop():
                return code or 130
    write_json_new(
        args.output / "smoke-completion.json",
        {
            "status": "completed-readiness-only",
            "optimizer_updates": 32,
            "scientific_result": False,
            "source_revision": args.code_revision,
        },
    )
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--code-revision", required=True)
    parser.add_argument("--gpu-uuids", nargs="+")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Production additionally needs exact authorization receipt",
    )
    parser.add_argument("--authorization", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    for key in ("config", "assets", "output", "authorization"):
        if getattr(args, key) is not None:
            setattr(args, key, getattr(args, key).resolve())
    config = load_config(args.config)
    index = json.loads(args.assets.read_text())
    if [run["run_id"] for run in index["runs"]] != list(RUN_IDS):
        raise ValueError("Assets must bind exactly six selected runs")
    if not args.smoke and not args.execute:
        print(
            json.dumps(
                {
                    "status": "PLAN_ONLY_NO_TRAINING",
                    "run_ids": list(RUN_IDS),
                    "recipe_digest": config.digest(),
                    "updates_per_run": config.max_updates,
                    "separate_production_authorization_required": True,
                },
                indent=2,
            )
        )
        return
    if args.smoke and (args.resume or args.execute or args.authorization):
        parser.error(
            "Smoke is one explicit fresh bounded sequence, never production/retry"
        )
    gpu_count = len(args.gpu_uuids or [])
    if (
        (args.smoke and gpu_count != 3)
        or (not args.smoke and not 1 <= gpu_count <= 4)
        or len(set(args.gpu_uuids or [])) != gpu_count
    ):
        parser.error(
            "Smoke requires exactly 3 distinct GPU UUIDs; production requires 1..4"
        )
    verify_source(args.code_revision)
    configure(config)
    if not args.smoke:
        if args.authorization is None:
            parser.error("Production requires separate --authorization receipt")
        validate_authorization(
            args.authorization,
            revision=args.code_revision,
            recipe_digest=config.digest(),
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    import fcntl

    with (args.output.parent / ("." + args.output.name + ".df-supervisor.lock")).open(
        "ab"
    ) as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with GpuLeases(Path("/tmp/pusht-encoder-gpu-locks"), args.gpu_uuids) as leases:
            verify_idle_gpus(args.gpu_uuids)
            if args.smoke:
                raise SystemExit(smoke(args, leases))
            identity = {
                "code_revision": args.code_revision,
                "recipe_digest": config.digest(),
                "assets_index_sha256": sha256_file(args.assets),
                "authorization_sha256": sha256_file(args.authorization),
                "environment": environment_record(),
            }
            specs = [
                {
                    "run_id": run_id,
                    "arm": run_id[0],
                    "seed": int(run_id[-1]),
                    "config_hash": config.digest(),
                    "code_revision": args.code_revision,
                    "max_updates": config.max_updates,
                    "max_seconds": config.max_seconds,
                    "memory_limit_gib": 200.0,
                }
                for run_id in RUN_IDS
            ]
            store = QueueStore(args.output, identity, specs, resume=args.resume)
            if args.resume:
                if any(
                    run["gpu_uuid"] is not None
                    and run["gpu_uuid"] not in args.gpu_uuids
                    for run in store.state["runs"]
                ):
                    raise ValueError(
                        "Resume must retain original DF physical GPU UUIDs"
                    )
                reconcile(store, args, config)
            else:
                store.state["phase"] = "S3"
                store.save()

            def build(run, gpu, target, resume, ready, gate):
                return command(
                    args,
                    run["run_id"],
                    args.output / "runs" / run["run_id"],
                    target,
                    resume,
                    lease_fd=leases.fd(gpu),
                    ready=ready,
                    finalize_only=run.get("needs_finalization", False),
                )

            runner = DFQueueRunner(
                store, leases, build, execution_revision=args.code_revision
            )
            stop = StopRequest()
            with stop_signals(stop):
                raise SystemExit(runner.run(stop))


if __name__ == "__main__":
    main()
