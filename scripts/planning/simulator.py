"""Dataset-pinned simulator loading and episode-prefix initialization only."""

from pathlib import Path
import importlib
import importlib.metadata
import json
import os
import sys
import numpy as np
from scripts.data.file_io import sha256_file

PIN = json.loads(Path(__file__).with_name("simulator-source.json").read_text())


def simulator_class(source_root: Path):
    root = source_root.resolve()
    for name, digest in PIN["files"].items():
        if sha256_file(root / name) != digest:
            raise ValueError("Pinned simulator source changed: " + name)
    for name, version in PIN["dependencies"].items():
        if importlib.metadata.version(name) != version:
            raise ValueError("Simulator dependency differs: " + name)
    # Only the four verified modules are loaded. Upstream package initialization
    # imports unrelated training integrations and is deliberately not installed.
    for directory in (
        "stable_worldmodel",
        "stable_worldmodel/envs",
        "stable_worldmodel/envs/pusht",
    ):
        if (root / directory / "__init__.py").exists():
            raise ValueError("Simulator source must be the verified namespace subset")
    existing = sys.modules.get("stable_worldmodel")
    if existing is not None and list(existing.__path__) != [
        str(root / "stable_worldmodel")
    ]:
        raise ValueError("A different stable_worldmodel package is already imported")
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    importlib.import_module("stable_worldmodel.utils")
    return importlib.import_module("stable_worldmodel.envs.pusht.env").PushT


def reset_prefix(
    env, initial: np.ndarray, actions: np.ndarray, offset: int
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Return phase0 images/preceding blocks through offset; preserve physics history."""
    if initial.shape != (7,) or offset < 0 or offset % 5 or offset > len(actions):
        raise ValueError(
            "Prefix initialization requires initial7D state and phase0 offset"
        )
    if not np.isfinite(initial).all() or not np.isfinite(actions).all():
        raise ValueError("Nonfinite replay state/actions")
    env.reset(seed=0, options={"variation": [], "state": initial.astype(np.float64)})
    frames, blocks = [env.render().copy()], []
    for index in range(offset):
        env.step(actions[index].astype(np.float64))
        if (index + 1) % 5 == 0:
            frames.append(env.render().copy())
            blocks.append(np.array(actions[index - 4 : index + 1], copy=True))
    return frames, blocks


def state_errors(state: np.ndarray, goal: np.ndarray) -> dict:
    position = float(np.linalg.norm(state[2:4] - goal[2:4]))
    angle = float(abs((state[4] - goal[4] + np.pi) % (2 * np.pi) - np.pi))
    pusher = float(np.linalg.norm(state[:2] - goal[:2]))
    return {
        "T_position_px": position,
        "T_angle_rad": angle,
        "pusher_position_px": pusher,
        "native_position_distance": float(np.linalg.norm(state[:4] - goal[:4])),
        "native_state_distance": float(np.linalg.norm(state - goal)),
        "native_success": bool(
            np.linalg.norm(state[:4] - goal[:4]) < 20 and angle < np.pi / 9
        ),
    }
