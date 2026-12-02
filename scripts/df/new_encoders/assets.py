"""Bind the three frozen ENCODER-003 outputs to one new DF asset index."""

from pathlib import Path
import json

import numpy as np

from scripts.data.file_io import sha256_file, write_json_new
from scripts.data.loader import PreparedData
from scripts.encoders.artifacts import identity_digest, new_directory
from scripts.encoders.checkpoints import load_checkpoint
from scripts.encoders.config import RunConfig
from scripts.encoders.feature_cache import FeatureCache
from scripts.encoders.frames import population_ids
from scripts.df.data import SequenceDataset
from scripts.df.normalization import ActionNormalizer
from scripts.df.new_encoders.provenance import (
    ENCODER_REVISION,
    ENCODER_SOURCE_AGGREGATE,
    ENCODER_SELECTOR_REVISION,
    INPUT_MAP_SHA256,
    NORMALIZER_DIGEST,
    PLAN_SHA256,
    PUSHT_HDF5_SHA256,
    RUNS,
    SPLIT_MANIFEST_SHA256,
    validate_encoder_report,
)


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def _encoder_run_metadata_matches(record: dict, checkpoint_identity: dict) -> bool:
    """Compare the encoder trainer's top-level ledger/record identity fields."""
    if (
        not isinstance(checkpoint_identity, dict)
        or not checkpoint_identity.get("config_hash")
        or not isinstance(checkpoint_identity.get("run_identity"), dict)
    ):
        return False
    return all(
        key in record and record[key] == checkpoint_identity[key]
        for key in ("config_hash", "run_identity")
    )


def _validate_source_inputs(input_map: dict, input_map_path: Path) -> tuple[Path, dict]:
    if sha256_file(input_map_path) != INPUT_MAP_SHA256:
        raise ValueError("DF-003 encoder input map hash is not the reviewed value")
    if (
        input_map.get("format") != "df003-encoder-input-paths-v1"
        or input_map.get("plan", {}).get("sha256") != PLAN_SHA256
        or input_map.get("encoder_revision") != ENCODER_REVISION
        or input_map.get("encoder_selector_revision") != ENCODER_SELECTOR_REVISION
        or input_map.get("encoder_source_aggregate") != ENCODER_SOURCE_AGGREGATE
        or set(input_map.get("encoder_runs", {}))
        != {run["encoder_run_id"] for run in RUNS.values()}
    ):
        raise ValueError("DF-003 encoder input map identity mismatch")
    inputs = input_map.get("inputs", {})
    hdf5 = Path(inputs.get("hdf5_path", ""))
    manifest_path = Path(inputs.get("split_manifest_path", ""))
    if inputs.get("hdf5_sha256") != PUSHT_HDF5_SHA256:
        raise ValueError("Input map HDF5 digest differs from the approved dataset")
    if inputs.get("split_manifest_sha256") != SPLIT_MANIFEST_SHA256:
        raise ValueError("Input map split-manifest digest differs from approved split")
    if sha256_file(manifest_path) != SPLIT_MANIFEST_SHA256:
        raise ValueError("PushT split manifest does not match the approved split")
    manifest = read_json(manifest_path)
    if manifest.get("source", {}).get("hdf5_sha256") != PUSHT_HDF5_SHA256:
        raise ValueError("Split manifest source hash differs from the pinned HDF5")
    return hdf5, manifest


def _validate_training_checkpoint(
    run_id: str, encoder_run: dict, report: dict, input_record: dict
) -> dict:
    report_provenance = validate_encoder_report(run_id, input_record, report)
    checkpoint = Path(input_record["checkpoint_path"])
    digest = sha256_file(checkpoint)
    if digest != RUNS[run_id]["checkpoint_sha256"]:
        raise ValueError(f"Encoder checkpoint hash mismatch: {run_id}")
    state = load_checkpoint(checkpoint)
    config = RunConfig.from_dict(state["config"])
    run_identity = state.get("identity", {}).get("run_identity", {})
    if (
        state.get("checkpoint_role") != "final"
        or state.get("completed_updates") != 30_000
        or state.get("attempted_updates") != 30_000
        or config.digest() != RUNS[run_id]["config_hash"]
        or config.arm != RUNS[run_id]["arm"]
        or config.seed != 0
        or config.rho != RUNS[run_id]["rho"]
        or run_identity.get("code_revision") != ENCODER_REVISION
        or state.get("data_identity", {}).get("split") != "train"
        or run_identity.get("images") != state.get("data_identity")
        or state["identity"].get("config_hash") != config.digest()
    ):
        raise ValueError(f"Encoder checkpoint/config/source mismatch: {run_id}")
    run_directory = checkpoint.parent
    ledger_path = run_directory / "run_state.json"
    record_path = run_directory / "run_record.json"
    training_report_path = run_directory / "training_report.json"
    ledger, record = read_json(ledger_path), read_json(record_path)
    training_report = read_json(training_report_path)
    expected_identity = state["identity"]
    if (
        any(
            not _encoder_run_metadata_matches(item, expected_identity)
            for item in (ledger, record)
        )
        or record.get("config") != state["config"]
        or ledger.get("completed_updates") != 30_000
        or ledger.get("attempted_updates") != 30_000
        or ledger.get("last_checkpoint_name") != checkpoint.name
        or ledger.get("last_checkpoint_sha256") != digest
        or training_report.get("status") != "candidate"
        or training_report.get("completed_updates") != 30_000
        or training_report.get("attempted_updates") != 30_000
        or training_report.get("checkpoint_sha256") != digest
        or training_report.get("config_hash") != config.digest()
        or training_report.get("reporting_revision") != ENCODER_REVISION
        or training_report.get("run_declaration", {}).get("run_id")
        != RUNS[run_id]["encoder_run_id"]
        or sha256_file(training_report_path) != input_record["training_report_sha256"]
    ):
        raise ValueError(f"Encoder checkpoint/ledger/report disagreement: {run_id}")
    if report.get("effective_transform_sha256") is not None:
        raise ValueError(f"DF-003 requires raw encoder features: {run_id}")
    return {
        **report_provenance,
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": digest,
        "config_hash": config.digest(),
        "training_revision": run_identity["code_revision"],
        "training_report": str(training_report_path.resolve()),
        "training_report_sha256": sha256_file(training_report_path),
        "run_record_sha256": sha256_file(record_path),
        "run_state_sha256": sha256_file(ledger_path),
        "training_identity": expected_identity,
    }


def _validate_probe(run_id: str, input_record: dict, feature_hashes: dict) -> dict:
    manifest_path = Path(input_record["mlp_pose_probe_manifest_path"])
    probe_path = Path(input_record["mlp_pose_probe_path"])
    metadata = read_json(manifest_path)
    expected_metadata = input_record["mlp_pose_probe_manifest"]
    expected_identity = {
        "checkpoint_sha256": RUNS[run_id]["checkpoint_sha256"],
        "effective_transform_sha256": None,
        "protocol_digest": expected_metadata["identity"]["protocol_digest"],
        "train_feature_cache_sha256": feature_hashes["train"],
        "validation_feature_cache_sha256": feature_hashes["validation"],
    }
    if (
        sha256_file(manifest_path) != input_record["mlp_pose_probe_manifest_sha256"]
        or metadata != expected_metadata
        or metadata.get("fit_split") != "train"
        or metadata.get("identity") != expected_identity
        or sha256_file(probe_path) != metadata.get("probe_sha256")
    ):
        raise ValueError(f"Bound train-fitted MLP pose probe mismatch: {run_id}")
    return {
        "path": str(probe_path.resolve().parent),
        "probe_path": str(probe_path.resolve()),
        "manifest_path": str(manifest_path.resolve()),
        "manifest_sha256": sha256_file(manifest_path),
        "probe_sha256": sha256_file(probe_path),
        "identity": expected_identity,
    }


def _validate_feature_cache(
    run_id: str,
    split: str,
    cache: FeatureCache,
    report: dict,
    input_cache: dict,
    manifest: dict,
) -> None:
    cache.require_candidate(split)
    identity = cache.identity
    frame = identity["frame_identity"]
    expected_rows, _ = population_ids(manifest, split, "phase0")
    if (
        cache.digest != input_cache["manifest_sha256"]
        or cache.digest != report["source_feature_caches"][split]
        or cache.identity != input_cache["manifest_identity"]
        or len(cache.features) != input_cache["count"]
        or not input_cache["finite"]
        or input_cache["extraction_status"] != "clean-final-features"
        or frame.get("split") != split
        or frame.get("frame_policy") != "phase0"
        or frame.get("manifest_digest") != identity_digest(manifest)
        or frame.get("source", {}).get("hdf5_sha256") != PUSHT_HDF5_SHA256
        or identity.get("effective_transform_sha256") is not None
        or identity.get("checkpoint_sha256") != RUNS[run_id]["checkpoint_sha256"]
        or identity.get("config_hash") != RUNS[run_id]["config_hash"]
        or not np.array_equal(cache.ids, expected_rows)
        or cache.metadata["files"] != input_cache["files"]
        or sha256_file(cache.path / "extraction_report.json")
        != input_cache["extraction_report_sha256"]
    ):
        raise ValueError(f"Feature cache/split/row identity mismatch: {run_id}/{split}")


def prepare_assets(
    input_map_path: Path,
    shared_assets_path: Path,
    output: Path,
    *,
    code_revision: str,
) -> Path:
    """Create a new D/E/G asset index while leaving source assets untouched."""
    input_map_path, shared_assets_path, output = map(
        lambda path: Path(path).resolve(), (input_map_path, shared_assets_path, output)
    )
    if output.exists():
        raise FileExistsError(f"Preserve existing DF-003 assets: {output}")
    input_map = read_json(input_map_path)
    hdf5, manifest = _validate_source_inputs(input_map, input_map_path)
    inputs = input_map["inputs"]
    if (
        shared_assets_path != Path(inputs["assets_index_path"]).resolve()
        or sha256_file(shared_assets_path) != inputs["assets_index_sha256"]
        or inputs.get("normalizer_digest") != NORMALIZER_DIGEST
    ):
        raise ValueError("Shared DF001 action-normalizer assets differ from input map")
    shared_assets = read_json(shared_assets_path)
    normalizer_path = Path(inputs["action_normalizer_path"]).resolve()
    if (
        normalizer_path
        != (shared_assets_path.parent / "action-normalizer.json").resolve()
        or sha256_file(normalizer_path) != inputs["action_normalizer_sha256"]
        or shared_assets.get("normalizer_sha256") != inputs["action_normalizer_sha256"]
        or shared_assets.get("normalizer_digest") != NORMALIZER_DIGEST
    ):
        raise ValueError("Existing shared action normalizer identity mismatch")
    normalizer = ActionNormalizer.load(
        normalizer_path, shared_assets["normalizer_identity"]
    )
    if normalizer.digest != NORMALIZER_DIGEST:
        raise ValueError("Existing shared action normalizer digest mismatch")
    prepared = PreparedData(hdf5, manifest)
    if prepared.manifest != manifest:
        raise ValueError("Prepared HDF5 manifest changed during validation")

    runs = {}
    for df_run_id, expected in RUNS.items():
        input_record = input_map["encoder_runs"][expected["encoder_run_id"]]
        report_path = Path(input_record["evaluation_report_path"])
        report = read_json(report_path)
        if sha256_file(report_path) != input_record["evaluation_report_sha256"]:
            raise ValueError(f"Encoder evaluation report hash mismatch: {df_run_id}")
        training = _validate_training_checkpoint(
            df_run_id, expected, report, input_record
        )
        caches = {}
        cache_hashes = {}
        for split in ("train", "validation"):
            cache_input = input_record["features"][split]
            cache = FeatureCache(Path(cache_input["directory"]))
            _validate_feature_cache(
                df_run_id, split, cache, report, cache_input, manifest
            )
            caches[split] = {
                "path": str(cache.path.resolve()),
                "sha256": cache.digest,
                "count": len(cache.features),
                "row_digest": cache.identity["row_digest"],
                "split": split,
            }
            cache_hashes[split] = cache.digest
        probe = _validate_probe(df_run_id, input_record, cache_hashes)
        runs[df_run_id] = {
            "run_id": df_run_id,
            "encoder_run_id": expected["encoder_run_id"],
            "arm": expected["arm"],
            "encoder_seed": 0,
            "rho": expected["rho"],
            "encoder_eligible": training["encoder_eligible"],
            "eligibility_exception": training["eligibility_exception"],
            "encoder_checkpoint_sha256": training["checkpoint_sha256"],
            "encoder_config_hash": training["config_hash"],
            "encoder_code_revision": training["training_revision"],
            "encoder_feature_space": "raw-projector-output",
            "training_identity": training["training_identity"],
            "checkpoint": training["checkpoint"],
            "training_report": training["training_report"],
            "training_report_sha256": training["training_report_sha256"],
            "run_record_sha256": training["run_record_sha256"],
            "run_state_sha256": training["run_state_sha256"],
            "evaluation_report": str(report_path.resolve()),
            "evaluation_report_sha256": input_record["evaluation_report_sha256"],
            "evaluation_eligible": report["eligible"],
            "features": caches,
            "transform_path": None,
            "transform_sha256": None,
            "probe": probe,
        }

    index = {
        "version": 1,
        "purpose": "DF-003 fresh D/E/G seed0 200k",
        "plan_sha256": PLAN_SHA256,
        "df_training_revision": code_revision,
        "encoder_training_revision": ENCODER_REVISION,
        "encoder_selector_revision": ENCODER_SELECTOR_REVISION,
        "input_map_path": str(input_map_path),
        "input_map_sha256": sha256_file(input_map_path),
        "hdf5_path": str(hdf5.resolve()),
        "hdf5_sha256": PUSHT_HDF5_SHA256,
        "split_manifest_path": str(Path(inputs["split_manifest_path"]).resolve()),
        "split_manifest_sha256": SPLIT_MANIFEST_SHA256,
        "normalizer_path": str(normalizer_path.resolve()),
        "normalizer_sha256": sha256_file(normalizer_path),
        "normalizer_digest": normalizer.digest,
        "normalizer_identity": normalizer.identity,
        "source_assets_index_path": str(shared_assets_path),
        "source_assets_index_sha256": sha256_file(shared_assets_path),
        "runs": runs,
    }
    index["identity_sha256"] = identity_digest(index)
    with new_directory(output) as temporary:
        write_json_new(temporary / "assets.json", index)
    return output / "assets.json"


def load_dataset(
    assets_path: Path,
    run_id: str,
    split: str,
    *,
    horizon: int = 9,
    prepared: PreparedData | None = None,
) -> tuple[SequenceDataset, dict]:
    """Load cached raw features and same shared action scale for one split."""
    assets_path = Path(assets_path).resolve()
    assets = read_json(assets_path)
    if assets.get("version") != 1 or split not in ("train", "validation"):
        raise ValueError("DF-003 asset index/split is not supported")
    identity = dict(assets)
    saved_identity_sha256 = identity.pop("identity_sha256", None)
    if not saved_identity_sha256 or identity_digest(identity) != saved_identity_sha256:
        raise ValueError("DF-003 asset index changed")
    run = assets.get("runs", {}).get(run_id)
    if run is None:
        raise ValueError(f"Unknown DF-003 run: {run_id}")
    if prepared is None:
        manifest = read_json(Path(assets["split_manifest_path"]))
        if (
            sha256_file(Path(assets["split_manifest_path"]))
            != assets["split_manifest_sha256"]
        ):
            raise ValueError("Pinned DF-003 split manifest changed")
        prepared = PreparedData(Path(assets["hdf5_path"]), manifest)
    else:
        if (
            prepared.path != Path(assets["hdf5_path"]).resolve()
            or sha256_file(Path(assets["split_manifest_path"]))
            != assets["split_manifest_sha256"]
            or identity_digest(prepared.manifest)
            != identity_digest(read_json(Path(assets["split_manifest_path"])))
        ):
            raise ValueError("Prepared source differs from the DF-003 asset index")
    normalizer_path = Path(assets["normalizer_path"])
    if sha256_file(normalizer_path) != assets["normalizer_sha256"]:
        raise ValueError("Shared action-normalizer file changed")
    normalizer = ActionNormalizer.load(normalizer_path, assets["normalizer_identity"])
    if normalizer.digest != assets["normalizer_digest"]:
        raise ValueError("Shared action-normalizer digest changed")
    cache_info = run["features"][split]
    cache = FeatureCache(Path(cache_info["path"]))
    cache.require_candidate(split)
    expected_rows, _ = population_ids(prepared.manifest, split, "phase0")
    if (
        cache.digest != cache_info["sha256"]
        or cache.identity["frame_identity"]["split"] != split
        or cache.identity.get("effective_transform_sha256") is not None
        or not np.array_equal(cache.ids, expected_rows)
    ):
        raise ValueError(
            f"DF-003 cache split/transform/row identity mismatch: {run_id}/{split}"
        )
    dataset = SequenceDataset(
        prepared,
        cache,
        normalizer,
        horizon=horizon,
        transform=None,
        transform_sha256=None,
    )
    return dataset, run
