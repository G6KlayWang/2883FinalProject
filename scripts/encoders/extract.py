"""Extract frozen raw or once-transformed 128-D phase0 features."""

import argparse
from pathlib import Path
import numpy as np
import torch
from scripts.common import load_encoder, prepared_data, device_name
from scripts.data.loader import FrameDataset
from scripts.data.file_io import write_json_new


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-config", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--transform", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    device = device_name(args.device)
    model, config = load_encoder(args.checkpoint, device, args.transform)
    prepared, _ = prepared_data(args.data_config)
    frames = FrameDataset(prepared, args.split)
    args.output.mkdir(parents=True)
    result = np.lib.format.open_memmap(
        args.output / "features.npy",
        mode="w+",
        dtype=np.float32,
        shape=(len(frames), 128),
    )
    with torch.inference_mode():
        for start in range(0, len(frames), args.batch_size):
            images = torch.from_numpy(
                np.stack(
                    [
                        frames[i]
                        for i in range(start, min(start + args.batch_size, len(frames)))
                    ]
                )
            ).to(device)
            values = model(images).cpu().numpy()
            if not np.isfinite(values).all():
                raise FloatingPointError("Nonfinite features")
            result[start : start + len(values)] = values
    result.flush()
    np.save(args.output / "ids.npy", frames.ids)
    write_json_new(
        args.output / "config.json",
        {
            "split": args.split,
            "arm": config.get("arm"),
            "seed": config.get("seed", 0),
            "feature_dim": 128,
            "effective_transform": args.transform is not None,
            "checkpoint_name": args.checkpoint.name,
        },
    )


if __name__ == "__main__":
    main()
