import numpy as np
import torch
from scripts.data.loader import resize_rgb


@torch.no_grad()
def encode_images(model, images: list[np.ndarray], *, device: str) -> torch.Tensor:
    batch = torch.from_numpy(np.stack([resize_rgb(image) for image in images])).to(
        device
    )
    result = model(batch)
    if result.shape != (len(images), 128) or not torch.isfinite(result).all():
        raise FloatingPointError("Invalid effective visual features")
    return result
