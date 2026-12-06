"""Readable configuration validation shared by scientific components."""

import json
from pathlib import Path


def validate_fields(value, expected, name):
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"{name} requires fields {sorted(expected)}")


def load_config(path):
    value = json.loads(Path(path).read_text())
    if (
        value["arm"] not in ("A", "B", "C", "Aprime", "D", "E", "G")
        or value["rho"] <= 0
    ):
        raise ValueError("Unknown arm or nonpositive regularization weight")
    return value
