"""Pinned ENCODER-003 identities and the one approved D eligibility exception."""

import json
from pathlib import Path

PLAN_SHA256 = "4f837dd00f0c1f383cecc636a2915d703440ebba80eab6a7f773b5e399f3c746"
ENCODER_REVISION = "b6f533fa665091ed8d923f95446aaad97faac373"
ENCODER_SELECTOR_REVISION = "e77e88c344222e8c688cbb7a81ea01d03c03f824"
INPUT_MAP_SHA256 = "df3df5514b674048c8dfd33a35ef0b4f72a324cf9422fd8e5b8156837035f3d1"
ENCODER_SOURCE_AGGREGATE = (
    "288f51615977e57cb19b755fb549e2db6c18981f873b4febbd4ca35f0eaa7f67"
)
PUSHT_HDF5_SHA256 = "b6ebd9ac94bbe9e383f6e7a9cd92d74e9aa665ea57b758ed3717b0ee7df8d4fb"
SPLIT_MANIFEST_SHA256 = (
    "c19df78b23a15207cec7892f73a8d4cdecfc0ea5ca157312564ae9d82d65171f"
)
NORMALIZER_DIGEST = "7bad008937ab42403551d8b288c3674da60a3e1cad9afb58e29468027677d018"

RUNS = {
    "D-seed0": {
        "encoder_run_id": "D-rho10-seed0",
        "arm": "D",
        "encoder_seed": 0,
        "rho": 10.0,
        "checkpoint_sha256": "ac0b2db1d2f6e7793a17d1d387685cd5986458dced12727b8a2ac766993b58bb",
        "config_hash": "92095161dc9f1ef2795ffddda992a5da7fe572c49c805ba706b75fde558a630b",
        "eligible": False,
    },
    "E-seed0": {
        "encoder_run_id": "E-rho10-seed0",
        "arm": "E",
        "encoder_seed": 0,
        "rho": 10.0,
        "checkpoint_sha256": "bc0dd200735c10f317b4850618c431560241c2ca9a848437739ee1ace57fad74",
        "config_hash": "6c232daf6a6ba4b837546b8efcd9f8c1d70ef0760a578167e5feed8b8c66bdae",
        "eligible": True,
    },
    "G-seed0": {
        "encoder_run_id": "G-rho10-seed0",
        "arm": "G",
        "encoder_seed": 0,
        "rho": 10.0,
        "checkpoint_sha256": "712066156f5f9e729f5bbdc8fcf5ac230585d1f1400fed38ed75d46cc82610c6",
        "config_hash": "2597ac0d2774823b03ce7b4ec376d5cab8de7d17249220c30d1a28c6be9f0160",
        "eligible": True,
    },
}

GPU_UUIDS = {
    "D-seed0": "GPU-7b9849eb-3af9-f27a-4532-ff084aadb39f",
    "E-seed0": "GPU-77a3c1e2-0dbf-f6e4-dedc-2201c54ad598",
    "G-seed0": "GPU-787d7cf7-9845-2011-2645-12e7d9710bc0",
}


def validate_authorization(
    path: Path,
    *,
    code_revision: str,
    recipe_digest: str,
    assets_sha256: str,
    run_id: str,
) -> dict:
    receipt = json.loads(Path(path).read_text())
    checkpoint_hashes = {
        name: value["checkpoint_sha256"] for name, value in RUNS.items()
    }
    if (
        type(receipt.get("version")) is not int
        or receipt.get("version") != 1
        or receipt.get("permission") != "df003-deg-200k"
        or receipt.get("plan_sha256") != PLAN_SHA256
        or receipt.get("code_revision") != code_revision
        or receipt.get("recipe_digest") != recipe_digest
        or receipt.get("assets_sha256") != assets_sha256
        or receipt.get("run_ids") != list(RUNS)
        or receipt.get("target_updates") != 200_000
        or receipt.get("encoder_checkpoint_sha256") != checkpoint_hashes
        or receipt.get("gpu_uuid_by_run") != GPU_UUIDS
        or run_id not in RUNS
    ):
        raise ValueError("DF-003 authorization does not match the frozen run inputs")
    return receipt


def validate_gpu_assignment(run_id: str, gpu_uuid: str) -> None:
    if GPU_UUIDS.get(run_id) != gpu_uuid:
        raise ValueError(f"DF-003 GPU assignment mismatch for {run_id}")


def validate_encoder_report(run_id: str, encoder_run: dict, report: dict) -> dict:
    """Require exact arm/seed/checkpoint/config and preserve D's failed gate status."""
    expected = RUNS.get(run_id)
    if expected is None:
        raise ValueError(f"Unsupported DF-003 encoder run: {run_id}")
    input_fields = {
        "checkpoint_sha256": expected["checkpoint_sha256"],
        "config_hash": expected["config_hash"],
        "evaluation_eligible": expected["eligible"],
        "encoder_revision": ENCODER_REVISION,
    }
    if any(encoder_run.get(key) != value for key, value in input_fields.items()):
        raise ValueError(f"Encoder input map identity mismatch: {run_id}")
    config_hash = encoder_run.get("config_hash")
    if config_hash != expected["config_hash"]:
        raise ValueError(f"Encoder config hash is not pinned: {run_id}")
    report_fields = {
        "run_id": expected["encoder_run_id"],
        "arm": expected["arm"],
        "seed": expected["encoder_seed"],
        "rho": expected["rho"],
        "checkpoint_role": "final",
        "checkpoint_sha256": expected["checkpoint_sha256"],
        "eligible": expected["eligible"],
    }
    if any(report.get(key) != value for key, value in report_fields.items()):
        raise ValueError(f"Encoder evaluation report identity mismatch: {run_id}")
    report_config_hash = report.get("config_hash")
    if not isinstance(report_config_hash, str) or not report_config_hash:
        raise ValueError(f"Encoder report is missing config hash: {run_id}")
    if config_hash != report_config_hash:
        raise ValueError(f"Encoder report config differs from input map: {run_id}")
    if run_id == "D-seed0":
        gate = report.get("gate")
        if not isinstance(gate, dict) or gate.get("eligible") is not False:
            raise ValueError("Pinned D encoder report must preserve its failed gate")
        exception = {
            "approved_by_plan_sha256": PLAN_SHA256,
            "checkpoint_sha256": expected["checkpoint_sha256"],
            "encoder_eligible": False,
            "reason": "User-approved downstream diagnostic despite failed encoder gate; no threshold or feature transform changed.",
        }
    else:
        if (
            report.get("eligible") is not True
            or report.get("gate", {}).get("eligible") is not True
        ):
            raise ValueError(f"E/G encoder must remain eligible: {run_id}")
        exception = None
    return {
        "encoder_eligible": expected["eligible"],
        "eligibility_exception": exception,
        "encoder_config_hash": report_config_hash,
    }
