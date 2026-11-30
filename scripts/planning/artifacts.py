"""Read-only binding of new evaluation source to completed original artifacts."""

from pathlib import Path
import json
import subprocess
import numpy as np
import torch
from scripts.data.file_io import sha256_file
from scripts.data.loader import resize_rgb
from scripts.encoders.checkpoints import load_checkpoint
from scripts.encoders.config import RunConfig
from scripts.encoders.model import build_encoder
from scripts.encoders.transforms import EffectiveEncoder, ZcaTransform
from scripts.df.runtime import verify_source
from scripts.df.model import CausalTransformer
from scripts.planning.baseline import TRAINING_REVISION


def verify_evaluation_source(revision: str) -> None:
    verify_source(revision)
    status = subprocess.check_output(
        [
            "git",
            "status",
            "--porcelain",
            "--untracked-files=all",
            "--",
            "scripts/planning",
        ],
        text=True,
    )
    if status.strip():
        raise ValueError(
            "Modified/untracked planning source violates reviewed checkout"
        )
    changed = subprocess.check_output(
        [
            "git",
            "diff",
            "--name-only",
            TRAINING_REVISION,
            revision,
            "--",
            "scripts/df",
            "scripts/data",
            "scripts/encoders",
        ],
        text=True,
    )
    if changed.strip():
        raise ValueError(
            "Evaluation must preserve trained DF/data/encoder source byte-for-byte"
        )


def validate_final_identity(
    state: dict,
    ledger: dict,
    *,
    digest: str,
    run_id: str,
    assets_sha256: str,
    recipe_digest: str
) -> None:
    identity = state["identity"]
    if (
        state.get("kind") != "diffusion-forcing"
        or state.get("checkpoint_role") != "final"
        or identity != ledger["identity"]
        or identity["recipe"] != recipe_digest
        or identity["run"]["code_revision"] != TRAINING_REVISION
        or identity["run"]["run_id"] != run_id
        or identity["run"]["assets_index_sha256"] != assets_sha256
        or ledger["last_checkpoint_sha256"] != digest
        or any(
            record.get(field) != 50000
            for record in (state, ledger)
            for field in ("attempted_updates", "completed_updates")
        )
        or state["sampler_next_update"] != 50000
        or state["scheduler_next_update"] != 50000
    ):
        raise ValueError("Final DF checkpoint/ledger/source/assets identity mismatch")


def load_final_model(
    path: Path, config, *, run_id: str, assets_sha256: str, device: str
):
    if path.name != "step-050000.pt":
        raise ValueError("Planning requires the final50000 checkpoint")
    ledger_path = path.parent / "run_state.json"
    ledger = json.loads(ledger_path.read_text())
    digest = sha256_file(path)
    state = load_checkpoint(path)
    validate_final_identity(
        state,
        ledger,
        digest=digest,
        run_id=run_id,
        assets_sha256=assets_sha256,
        recipe_digest=config.digest(),
    )
    if ledger["last_checkpoint_name"] != path.name:
        raise ValueError("Final checkpoint filename differs from ledger")
    from scripts.df.launch import valid_final_report

    run = {
        "run_id": run_id,
        "code_revision": TRAINING_REVISION,
        "config_hash": config.digest(),
        "gpu_uuid": ledger["identity"]["run"]["gpu_uuid"],
        "max_updates": config.max_updates,
    }
    if not valid_final_report(path.parent, run):
        raise ValueError("Final DF training report is missing/stale/incompatible")
    model = CausalTransformer(
        width=config.width,
        layers=config.layers,
        heads=config.heads,
        feedforward=config.feedforward,
    ).to(device)
    model.load_state_dict(state["model"])
    model.eval().requires_grad_(False)
    return model, {
        "checkpoint_sha256": digest,
        "training_revision": TRAINING_REVISION,
        "training_identity": state["identity"],
        "training_ledger_sha256": sha256_file(ledger_path),
    }


def load_visual_encoder(path: Path, run: dict, dataset, *, device: str):
    digest = sha256_file(path)
    if digest != run["encoder_checkpoint_sha256"]:
        raise ValueError("Selected encoder checkpoint differs from assets")
    state = load_checkpoint(path)
    config = RunConfig.from_dict(state["config"])
    if (
        state["checkpoint_role"] != "final"
        or state["completed_updates"] != 30000
        or config.digest() != run["encoder_config_hash"]
        or config.arm != run["arm"]
        or config.seed != run["encoder_seed"]
        or state["identity"]["run_identity"]["code_revision"]
        != run["encoder_code_revision"]
    ):
        raise ValueError("Selected encoder config/role/revision mismatch")
    model = build_encoder(config.seed, config.projector_hidden)
    model.load_state_dict(state["model"])
    if run["arm"] == "C":
        # load_dataset has validated the saved train transform and its exact identity.
        if (
            dataset.transform is None
            or dataset.transform_sha256 != run["transform_sha256"]
        ):
            raise ValueError("C requires exactly the bound saved training transform")
        model = EffectiveEncoder(model, dataset.transform)
    elif dataset.transform is not None:
        raise ValueError("A/B must remain raw feature spaces")
    return model.to(device).eval().requires_grad_(False)


@torch.no_grad()
def encode_images(model, images: list[np.ndarray], *, device: str) -> torch.Tensor:
    batch = torch.from_numpy(np.stack([resize_rgb(image) for image in images])).to(
        device
    )
    result = model(batch)
    if result.shape != (len(images), 128) or not torch.isfinite(result).all():
        raise FloatingPointError("Invalid effective visual features")
    return result
