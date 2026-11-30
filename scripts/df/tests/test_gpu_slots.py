"""Launcher input boundary only: no device lookup, model or subprocess execution."""

from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from scripts.df import launch
from scripts.df.runtime import RUN_IDS


class AcceptedBoundary(Exception):
    pass


class GpuSlotTests(unittest.TestCase):
    def test_production_one_to_four_distinct_gpus_and_smoke_exactly_three(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            assets = root / "assets.json"
            assets.write_text(
                json.dumps({"runs": [{"run_id": run_id} for run_id in RUN_IDS]})
            )
            cases = [(False, count, True) for count in range(1, 5)]
            cases += [
                (False, 0, False),
                (False, 5, False),
                (True, 2, False),
                (True, 3, True),
                (True, 4, False),
            ]
            for smoke, count, accepted in cases:
                with self.subTest(smoke=smoke, count=count):
                    argv = [
                        "launch",
                        "--assets",
                        str(assets),
                        "--output",
                        str(root / "output"),
                        "--code-revision",
                        "fixture",
                        "--smoke" if smoke else "--execute",
                    ]
                    if count:
                        argv += [
                            "--gpu-uuids",
                            *[f"GPU-fixture-{i}" for i in range(count)],
                        ]
                    with patch.object(sys, "argv", argv), patch.object(
                        launch, "load_config", return_value=SimpleNamespace()
                    ), patch.object(
                        launch, "verify_source", side_effect=AcceptedBoundary
                    ), redirect_stderr(
                        io.StringIO()
                    ):
                        if accepted:
                            with self.assertRaises(AcceptedBoundary):
                                launch.main()
                        else:
                            with self.assertRaises(SystemExit) as error:
                                launch.main()
                            self.assertEqual(error.exception.code, 2)
            for smoke in (False, True):
                with self.subTest(smoke=smoke, duplicate=True):
                    argv = [
                        "launch",
                        "--assets",
                        str(assets),
                        "--output",
                        str(root / "output"),
                        "--code-revision",
                        "fixture",
                        "--smoke" if smoke else "--execute",
                        "--gpu-uuids",
                        "GPU-fixture-0",
                        "GPU-fixture-0",
                        "GPU-fixture-1",
                    ]
                    with patch.object(sys, "argv", argv), patch.object(
                        launch, "load_config", return_value=SimpleNamespace()
                    ), patch.object(
                        launch, "verify_source", side_effect=AcceptedBoundary
                    ), redirect_stderr(
                        io.StringIO()
                    ):
                        with self.assertRaises(SystemExit) as error:
                            launch.main()
                        self.assertEqual(error.exception.code, 2)
