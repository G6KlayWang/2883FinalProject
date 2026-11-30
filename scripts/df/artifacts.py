"""Bind the six completed selected encoders; never fit or reselect an encoder."""

from pathlib import Path
import json
import numpy as np
from scripts.data.file_io import sha256_file, write_json_new
from scripts.data.families import PUSHT_HDF5_SHA256
from scripts.data.loader import PreparedData
from scripts.encoders.artifacts import identity_digest
from scripts.encoders.config import RunConfig
from scripts.encoders.feature_cache import FeatureCache
from scripts.encoders.frames import population_ids
from scripts.encoders.transforms import ZcaTransform
from scripts.df.normalization import fit_normalizer, ActionNormalizer
from scripts.df.data import SequenceDataset

SELECTED_WEIGHTS = {"A": 10.0, "B": 10.0, "C": 0.25}
ENCODER_REVISION = "8625dbc8c98fca44855f146749b3230917469510"


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def validate_cache(
    cache: FeatureCache,
    report: dict,
    *,
    arm: str,
    encoder_seed: int,
    split: str,
    manifest: dict,
    transform_path: Path | None,
) -> ZcaTransform | None:
    cache.require_candidate(split)
    identity, protocol = cache.identity, report["protocol"]
    require(
        report["eligible"] is True
        and report["checkpoint_role"] == "final"
        and report["arm"] == arm
        and report["seed"] == encoder_seed
        and float(report["rho"]) == SELECTED_WEIGHTS[arm],
        "Unselected/ineligible encoder report identity",
    )
    require(
        identity["arm"] == arm
        and identity["config_hash"] == report["config_hash"]
        and identity["checkpoint_sha256"] == report["checkpoint_sha256"]
        and cache.digest == report["source_feature_caches"][split],
        "Feature/checkpoint/report identity mismatch",
    )
    frame = identity["frame_identity"]
    require(
        frame["source"] == protocol["source"] == manifest["source"]
        and frame["manifest_digest"]
        == protocol["manifest_digest"]
        == identity_digest(manifest)
        and frame["frame_policy"] == protocol["frame_policy"] == "phase0"
        and identity["row_digest"]
        == protocol["train_rows" if split == "train" else "validation_rows"],
        "Feature source/manifest/population identity mismatch",
    )
    expected, _ = population_ids(manifest, split, "phase0")
    require(np.array_equal(cache.ids, expected), "Incomplete/reordered cache rows")
    require(
        identity.get("effective_transform_sha256") is None,
        "Require raw cache before one effective transform",
    )
    transform_sha = report["effective_transform_sha256"]
    if arm != "C":
        require(
            transform_path is None and transform_sha is None,
            "A/B transforms are forbidden",
        )
        return None
    require(
        transform_path is not None and transform_sha is not None,
        "C requires its saved training transform",
    )
    require(
        sha256_file(transform_path / "manifest.json") == transform_sha,
        "C transform manifest hash mismatch",
    )
    return ZcaTransform.load(
        transform_path,
        {
            "checkpoint_sha256": report["checkpoint_sha256"],
            "source": manifest["source"],
            "frame_policy": "phase0",
            "training_row_digest": protocol["train_rows"],
        },
    )


def validate_selection_binding(
    selection: dict,
    report: dict,
    *,
    encoder_seed: int,
    config_hash: str,
    queue_selection_sha256: str | None,
    selection_sha256: str,
) -> None:
    arm = report["arm"]
    if encoder_seed == 0:
        selected = selection["selected"][arm]
        require(
            all(selected.get(key) == value for key, value in report.items()),
            "Actual seed0 report is not the selected report/checkpoint",
        )
    else:
        require(
            config_hash == selection["repeat_config_hashes"][arm]
            and queue_selection_sha256 == selection_sha256,
            "Seed1 config/queue is not bound to the actual selection receipt",
        )


def prepare_assets(
    hdf5: Path,
    manifest_path: Path,
    encoder_root: Path,
    output: Path,
    *,
    std_floor: float = 1e-8,
) -> Path:
    require(not output.exists(), "Asset output exists; preserve and inspect")
    manifest = read(manifest_path)
    require(
        manifest["source"]["hdf5_sha256"] == PUSHT_HDF5_SHA256,
        "DF CLI requires the pinned PushT source",
    )
    prepared = PreparedData(hdf5, manifest)
    selection_path = encoder_root / "seed0-evaluation-8625dbc8/selection.json"
    selection = read(selection_path)
    require(
        selection["status"] == "approved-policy"
        and set(selection["selected"]) == set(SELECTED_WEIGHTS),
        "Approved three-arm selection required",
    )
    for arm, weight in SELECTED_WEIGHTS.items():
        require(
            float(selection["selected"][arm]["rho"]) == weight,
            "Selected weight changed",
        )
    repeat_queue_root = encoder_root / "queues/8625dbc8-selected-seed1"
    repeat_queue = read(repeat_queue_root / "queue_state.json")
    require(
        repeat_queue["identity"]
        == read(repeat_queue_root / "queue_record.json")["identity"]
        and repeat_queue["identity"]["selection_sha256"] == sha256_file(selection_path),
        "Selection receipt differs from the immutable completed repeat queue",
    )
    normalizer = fit_normalizer(prepared, std_floor=std_floor)
    runs = []
    for seed in (0, 1):
        evaluation_root = encoder_root / f"seed{seed}-evaluation-8625dbc8"
        queue_root = (
            encoder_root
            / "queues"
            / ("ba914f6b-seed0" if seed == 0 else "8625dbc8-selected-seed1")
        )
        queue = read(queue_root / "queue_state.json")
        require(queue["phase"] == "completed", "Encoder queue incomplete")
        for arm, weight in SELECTED_WEIGHTS.items():
            encoder_run = (
                f"{arm}-rho{weight:g}-seed0" if seed == 0 else f"{arm}-selected-seed1"
            )
            directory = queue_root / "runs" / encoder_run
            report_path = evaluation_root / "evaluation" / encoder_run / "report.json"
            report = read(report_path)
            ledger, record = read(directory / "run_state.json"), read(
                directory / "run_record.json"
            )
            config = RunConfig.from_dict(record["config"])
            entry = next(run for run in queue["runs"] if run["run_id"] == encoder_run)
            require(
                entry["state"] == "completed"
                and entry["completed_updates"] == 30000
                and ledger["completed_updates"] == ledger["attempted_updates"] == 30000
                and config.arm == arm
                and config.seed == seed
                and config.rho == weight
                and config.digest() == ledger["config_hash"] == report["config_hash"],
                "Selected encoder configuration mismatch",
            )
            validate_selection_binding(
                selection,
                report,
                encoder_seed=seed,
                config_hash=config.digest(),
                queue_selection_sha256=queue["identity"].get("selection_sha256"),
                selection_sha256=sha256_file(selection_path),
            )
            if seed == 1:
                emitted = RunConfig.from_dict(
                    read(
                        encoder_root
                        / "seed0-evaluation-8625dbc8/repeat-configs"
                        / f"{encoder_run}.json"
                    )
                )
                require(
                    emitted.digest() == config.digest()
                    and ledger["run_identity"]["selection_report_sha256"]
                    == sha256_file(selection_path),
                    "Seed1 ledger/emitted config selection binding differs",
                )
            checkpoint = directory / ledger["last_checkpoint_name"]
            require(
                checkpoint.name == "step-030000.pt"
                and sha256_file(checkpoint)
                == ledger["last_checkpoint_sha256"]
                == report["checkpoint_sha256"]
                and ledger["run_identity"]["code_revision"] == ENCODER_REVISION,
                "Selected final encoder checkpoint/provenance mismatch",
            )
            transform_path = report_path.parent / "C-transform" if arm == "C" else None
            cache_paths = {}
            for split in ("train", "validation"):
                path = evaluation_root / "features" / encoder_run / split
                cache = FeatureCache(path)
                validate_cache(
                    cache,
                    report,
                    arm=arm,
                    encoder_seed=seed,
                    split=split,
                    manifest=manifest,
                    transform_path=transform_path,
                )
                cache_paths[split] = {
                    "path": str(path.resolve()),
                    "sha256": cache.digest,
                }
            probe = report_path.parent / "mlp-probe"
            probe_manifest = read(probe / "manifest.json")
            expected_probe = {
                "checkpoint_sha256": report["checkpoint_sha256"],
                "effective_transform_sha256": report["effective_transform_sha256"],
                "train_feature_cache_sha256": cache_paths["train"]["sha256"],
                "validation_feature_cache_sha256": cache_paths["validation"]["sha256"],
                "protocol_digest": report["protocol_digest"],
            }
            require(
                probe_manifest["identity"] == expected_probe
                and probe_manifest["fit_split"] == "train"
                and sha256_file(probe / "probe.pt") == probe_manifest["probe_sha256"],
                "Fixed probe identity mismatch",
            )
            runs.append(
                {
                    "run_id": f"{arm}-seed{seed}",
                    "arm": arm,
                    "encoder_seed": seed,
                    "encoder_run_id": encoder_run,
                    "encoder_checkpoint_sha256": report["checkpoint_sha256"],
                    "encoder_config_hash": config.digest(),
                    "encoder_source_succession": ledger["run_identity"].get(
                        "source_succession"
                    ),
                    "encoder_code_revision": ledger["run_identity"]["code_revision"],
                    "report": {
                        "path": str(report_path.resolve()),
                        "sha256": sha256_file(report_path),
                    },
                    "caches": cache_paths,
                    "transform_path": (
                        str(transform_path.resolve()) if transform_path else None
                    ),
                    "transform_sha256": report["effective_transform_sha256"],
                    "probe": {
                        "path": str(probe.resolve()),
                        "manifest_sha256": sha256_file(probe / "manifest.json"),
                        "identity": expected_probe,
                    },
                }
            )
    output.mkdir(parents=True)
    normalizer.save(output / "action-normalizer.json")
    index = {
        "version": 1,
        "hdf5": str(hdf5.resolve()),
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": sha256_file(manifest_path),
        "selection_sha256": sha256_file(selection_path),
        "normalizer_sha256": sha256_file(output / "action-normalizer.json"),
        "normalizer_digest": normalizer.digest,
        "normalizer_identity": normalizer.identity,
        "runs": runs,
    }
    write_json_new(output / "assets.json", index)
    return output / "assets.json"


def load_dataset(
    index_path: Path,
    run_id: str,
    split: str,
    *,
    horizon: int,
    prepared: PreparedData | None = None,
) -> tuple[SequenceDataset, dict]:
    index = read(index_path)
    require(
        index["version"] == 1 and split in ("train", "validation"),
        "DF assets/test policy mismatch",
    )
    matches = [run for run in index["runs"] if run["run_id"] == run_id]
    require(len(matches) == 1, "Unknown/duplicate DF run")
    run = matches[0]
    manifest_path = Path(index["manifest"])
    require(
        sha256_file(manifest_path) == index["manifest_sha256"], "Split manifest changed"
    )
    normalizer_path = index_path.parent / "action-normalizer.json"
    require(
        sha256_file(normalizer_path) == index["normalizer_sha256"],
        "Action normalizer file changed",
    )
    normalizer = ActionNormalizer.load(normalizer_path, index["normalizer_identity"])
    require(
        normalizer.digest == index["normalizer_digest"], "Common action scale changed"
    )
    report_path = Path(run["report"]["path"])
    require(
        sha256_file(report_path) == run["report"]["sha256"],
        "Bound encoder evaluation changed",
    )
    report = read(report_path)
    if prepared is None:
        prepared = PreparedData(Path(index["hdf5"]), read(manifest_path))
    else:
        require(
            prepared.path == Path(index["hdf5"]).resolve()
            and prepared.manifest == read(manifest_path),
            "Shared prepared source differs from DF assets",
        )
    cache = FeatureCache(Path(run["caches"][split]["path"]))
    require(
        cache.digest == run["caches"][split]["sha256"], "Bound feature manifest changed"
    )
    transform = validate_cache(
        cache,
        report,
        arm=run["arm"],
        encoder_seed=run["encoder_seed"],
        split=split,
        manifest=prepared.manifest,
        transform_path=Path(run["transform_path"]) if run["transform_path"] else None,
    )
    dataset = SequenceDataset(
        prepared,
        cache,
        normalizer,
        horizon=horizon,
        transform=transform,
        transform_sha256=run["transform_sha256"],
    )
    return dataset, run
