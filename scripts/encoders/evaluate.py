"""Training-only C transform and pose probes, scored on validation features."""

import argparse
from pathlib import Path
from scripts.common import prepared_data, device_name
from scripts.data.file_io import read_json, write_json_new
from scripts.encoders.feature_cache import FeatureCache
from scripts.encoders.gate import assess_training_features
from scripts.encoders.pose import pose_targets, visibility_mask, group_scores
from scripts.encoders.probes import fit_linear_probe, fit_mlp_probe
from scripts.encoders.goal_metrics import goal_correlations
from scripts.prediction import pose_scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-config", type=Path, required=True)
    parser.add_argument("--train-cache", type=Path, required=True)
    parser.add_argument("--validation-cache", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/encoder.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    config = read_json(args.config)
    if args.output.exists():
        raise FileExistsError(args.output)
    prepared, _ = prepared_data(args.data_config)
    train, val = FeatureCache(args.train_cache, "train"), FeatureCache(
        args.validation_cache, "validation"
    )
    import numpy as np

    if not np.array_equal(
        train.ids, prepared.population("train")
    ) or not np.array_equal(val.ids, prepared.population("validation")):
        raise ValueError("Cache split/row alignment changed")
    arm = train.config.get("arm", config["arm"])
    gate, transform = assess_training_features(
        train.features,
        arm,
        config["gate"],
        c_policy=config["c_transform"],
        split="train",
        checkpoint_role="final",
    )
    training = transform.apply(train.features) if transform else train.features
    validation = transform.apply(val.features) if transform else val.features
    args.output.mkdir(parents=True)
    if transform:
        transform.save(args.output / "C-transform.npz")
    labels = [prepared.states(cache.ids) for cache in (train, val)]
    targets = [pose_targets(states) for states in labels]
    visible = [visibility_mask(states, 15.0, "expanded_box") for states in labels]
    probes = {}
    for kind, fit in [("linear", fit_linear_probe), ("mlp", fit_mlp_probe)]:
        kwargs = {"device": device_name(args.device)} if kind == "mlp" else {}
        probe = fit(
            training,
            targets[0],
            visible[0],
            split="train",
            policy=config["probe"],
            **kwargs
        )
        probe.save(
            args.output / (kind + "-probe"),
            {
                "arm": arm,
                "feature_dim": 128,
                "feature_space": "C-ZCA" if transform else "raw",
            },
        )
        probes[kind] = pose_scores(validation, labels[1], probe)
    write_json_new(
        args.output / "report.json",
        {
            "arm": arm,
            "rho": config["rho"],
            "seed": config["seed"],
            "score_split": "validation",
            "checkpoint_role": "final",
            "eligible": gate["eligible"],
            "gate": gate,
            "probes": probes,
            "score": probes["mlp"]["score"],
            "goal_metrics": goal_correlations(
                validation, targets[1], visible[1], split="validation"
            ),
        },
    )


if __name__ == "__main__":
    main()
