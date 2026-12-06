"""Portable model/data configuration, semantic compatibility and checkpoints."""

from pathlib import Path
import json
import random
from types import SimpleNamespace
import numpy as np
import torch
from scripts.data.file_io import read_json
from scripts.data.loader import PreparedData
from scripts.df.normalization import ActionNormalizer
from scripts.encoders.feature_cache import FeatureCache
from scripts.df.data import SequenceDataset
from scripts.encoders.transforms import ZcaTransform, EffectiveEncoder


def device_name(value="auto"):
    return (
        ("cuda" if torch.cuda.is_available() else "cpu") if value == "auto" else value
    )


def configure(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def prepared_data(path):
    config = read_json(path)
    return PreparedData(
        Path(config["hdf5"]), read_json(config["splits"])
    ), ActionNormalizer.load(config["normalizer"])


def dataset(args, split, horizon, prepared=None):
    prepared, normalizer = prepared or prepared_data(args.data_config)
    transform = (
        ZcaTransform.load(args.transform) if getattr(args, "transform", None) else None
    )
    cache = FeatureCache(Path(args.features) / split, split)
    if transform is not None and cache.config.get("arm") not in ("C", "unspecified"):
        raise ValueError("Only arm C uses the saved training ZCA")
    return SequenceDataset(
        prepared, cache, normalizer, horizon=horizon, transform=transform
    )


def save_checkpoint(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def rng_state():
    return {
        "torch": torch.get_rng_state(),
        "numpy": np.random.get_state(),
        "python": random.getstate(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(state):
    torch.set_rng_state(state["torch"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    if torch.cuda.is_available() and state.get("cuda"):
        torch.cuda.set_rng_state_all(state["cuda"])


def load_encoder(path, device, transform=None):
    from scripts.encoders.model import build_encoder

    state = torch.load(path, map_location="cpu", weights_only=False)
    config = state.get("config", {})
    model = build_encoder(
        int(config.get("seed", 0)), int(config.get("projector_hidden", 2048))
    )
    model.load_state_dict(state["model"], strict=True)
    if transform:
        if config.get("arm") != "C":
            raise ValueError("Only C accepts a saved ZCA")
        model = EffectiveEncoder(model, ZcaTransform.load(transform))
    return model.to(device).eval().requires_grad_(False), config


def load_predictor(path, device):
    state = torch.load(path, map_location="cpu", weights_only=False)
    kind = state.get("kind", "")
    if kind in ("lewm", "lewm-frozen-feature-predictor"):
        from scripts.lewm.model import Predictor

        config = state.get("config", state.get("recipe", {}))
        architecture = config.get("architecture", {})
        model = Predictor(
            depth=architecture.get("depth", 6), dropout=architecture.get("dropout", 0.1)
        )
        kind = "lewm"
    elif kind in ("df", "diffusion-forcing"):
        from scripts.df.model import CausalTransformer

        raw = state["config"]
        config = {
            k: raw[k]
            for k in (
                "width",
                "layers",
                "heads",
                "feedforward",
                "window",
                "timesteps",
                "sampling_steps",
            )
            if k in raw
        }
        model = CausalTransformer(
            **{
                k: config[k]
                for k in ("width", "layers", "heads", "feedforward")
                if k in config
            }
        )
        kind = "df"
    else:
        raise ValueError("Checkpoint is not a supported frozen predictor")
    model.load_state_dict(state["model"], strict=True)
    model.to(device).eval().requires_grad_(False)
    return model, kind, config, state


def add_data_arguments(parser, features=True):
    parser.add_argument("--data-config", type=Path, required=True)
    if features:
        parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--transform", type=Path)
    parser.add_argument("--device", default="auto")


def validate_representation(
    windows, encoder_config=None, probe=None, predictor_state=None
):
    """Check the arm/space labels available in portable cache and model records."""
    expected = {
        "arm": windows.cache.config.get("arm", "unspecified"),
        "feature_dim": 128,
        "feature_space": "C-ZCA" if windows.transform is not None else "raw",
    }
    if encoder_config is not None and expected["arm"] not in (
        "unspecified",
        encoder_config.get("arm"),
    ):
        raise ValueError("Feature cache and visual encoder arms differ")
    if (
        encoder_config is not None
        and "seed" in windows.cache.config
        and windows.cache.config["seed"] != encoder_config.get("seed", 0)
    ):
        raise ValueError("Feature cache and visual encoder seeds differ")
    if probe is not None:
        representation = getattr(probe, "representation", None)
        if representation is not None:
            for key in ("arm", "feature_dim", "feature_space"):
                if key == "arm" and expected[key] == "unspecified":
                    continue
                if representation.get(key) != expected[key]:
                    raise ValueError("Saved probe representation differs: " + key)
    if predictor_state is not None:
        stored = predictor_state.get("dataset", {})
        for key in ("arm", "effective_transform", "feature_dim"):
            if key in stored and stored[key] != windows.identity.get(key):
                raise ValueError("Predictor feature representation differs: " + key)
