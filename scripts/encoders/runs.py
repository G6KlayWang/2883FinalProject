"""Bind production execution to a declared candidate or selection-generated repeat."""

from dataclasses import replace
from scripts.encoders.config import RunConfig, run_matrix, shared_training_controls


ENCODER003_PROTOCOL_SHA256 = (
    "35cf5e3585428e683455970563bdd072852469fd03f82cef3b01dad6953c191d"
)
ENCODER003_ADDENDUM_SHA256 = (
    "680d6ed8c6561f03933cac16c231483ce1e1ecdad2b6b50ef5bfdfb3e7784e43"
)
ENCODER003_ADDENDUM_2_SHA256 = (
    "50649287302896b1864f1908d4a22c4e12c455746b684a2fa082c84f893565bd"
)
ENCODER003_RUNS = {f"{arm}-rho10-seed0": arm for arm in ("D", "E", "G")}


def resolve_run(
    config: RunConfig, *, candidate: str | None, selection_report: dict | None
) -> tuple[RunConfig, dict]:
    config.validate()
    config.require_execution_approval()
    if config.profile == "smoke":
        if candidate is not None or selection_report is not None:
            raise ValueError(
                "Diagnostic smoke cannot declare a production candidate/repeat"
            )
        return config, {"run_id": "diagnostic-armA-seed0", "stage": "diagnostic"}
    if candidate in ENCODER003_RUNS:
        arm = ENCODER003_RUNS[candidate]
        if (
            selection_report is not None
            or config.seed != 0
            or config.arm != "A"
            or config.rho != 10.0
        ):
            raise ValueError(
                "ENCODER-003 requires the approved ArmA rho10 seed0 base config"
            )
        resolved = replace(config, arm=arm, rho=10.0, seed=0)
        resolved.validate()
        declaration = {
            "run_id": candidate,
            "stage": "candidate",
            "protocol": "ENCODER-003",
            "protocol_sha256": ENCODER003_PROTOCOL_SHA256,
            "protocol_addendum_sha256": ENCODER003_ADDENDUM_SHA256,
            "protocol_addendum_2_sha256": ENCODER003_ADDENDUM_2_SHA256,
            "target": {
                "D": "elliptical_laplace_sqrt_exponential_scale",
                "E": "product_generalized_gaussian_exponent_0.5",
                "G": "product_uniform_minus_sqrt3_to_plus_sqrt3",
            }[arm],
            "kurtosis_reference": {
                "D": {
                    "population_coordinate_and_projection": 3.0,
                    "batch512_mean_order_statistic_coordinate_and_projection": 2.37,
                },
                "E": {
                    "population_coordinate": 22.2,
                    "population_random_projection": 0.51,
                    "batch512_mean_order_statistic_coordinate": 11.7,
                    "batch512_mean_order_statistic_projection": 0.31,
                },
                "G": {
                    "population_coordinate": -1.2,
                    "population_random_projection": -0.03,
                    "batch512_midpoint_quantile_coordinate": -1.2,
                    "batch512_midpoint_quantile_variance": 1.0,
                    "batch512_mean_order_statistic_coordinate": -1.2,
                    "batch512_mean_order_statistic_variance": 0.996,
                    "squared_norm_coefficient_of_variation": 0.079,
                },
            }[arm],
        }
        return resolved, declaration
    if candidate is not None:
        if selection_report is not None or config.seed != 0:
            raise ValueError(
                "First-seed candidate cannot use a repeat selection receipt"
            )
        rows = [
            r
            for r in run_matrix(config.grids, config.native_lambda)
            if r["stage"] == "candidate" and r["run_id"] == candidate
        ]
        if len(rows) != 1:
            raise ValueError("Unknown candidate: use a declared first-seed matrix ID")
        row = rows[0]
        resolved = replace(config, arm=row["arm"], rho=row["rho"], seed=0)
        resolved.validate()
        return resolved, {"run_id": candidate, "stage": "candidate"}
    if config.seed == 0:
        raise ValueError("Production seed0 requires an explicit --candidate matrix ID")
    if (
        not isinstance(selection_report, dict)
        or selection_report.get("status") != "approved-policy"
    ):
        raise ValueError(
            "Production repeat requires an approved --selection-report receipt"
        )
    selected = selection_report.get("selected", {}).get(config.arm)
    if not isinstance(selected, dict):
        raise ValueError("Selection report lacks the selected repeat arm")
    expected = {
        "arm": config.arm,
        "rho": config.rho,
        "seed": 0,
        "checkpoint_role": "final",
        "score_split": "validation",
    }
    if any(selected.get(key) != value for key, value in expected.items()):
        raise ValueError(
            "Repeat does not match the selected final first-seed candidate"
        )
    controls = shared_training_controls(replace(config, seed=0))
    if selected.get("protocol", {}).get("shared_training_controls") != controls:
        raise ValueError("Repeat controls differ from the selected candidate protocol")
    hashes = selection_report.get("repeat_config_hashes", {})
    if hashes.get(config.arm) != config.digest():
        raise ValueError(
            "Repeat config hash is not bound to this selection-generated receipt"
        )
    return config, {"run_id": f"{config.arm}-selected-seed1", "stage": "repeat"}
