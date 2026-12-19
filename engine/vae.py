"""The VAE: a latent to the pixels of an image, and an image to its latent."""
from __future__ import annotations

import numpy as np
import torch

from .failures import NonFinite
from .model import Model


def to_bytes(image: torch.Tensor) -> np.ndarray:
    """(1, 3, h, w) in -1..1 to 8-bit RGB, (h, w, 3). The fraction is cut,
    not rounded, as the app's latentToImage() does: an image must not change
    by half a level between the two paths while they are compared. Which of
    the two it is in the end is settled with the goldens (roadmap_engine.md,
    step 9)."""
    levels = ((image[0].float() + 1.0) / 2.0).clamp(0.0, 1.0) * 255.0
    return levels.to(torch.uint8).permute(1, 2, 0).contiguous().cpu().numpy()


def decode(model: Model, latent: torch.Tensor) -> np.ndarray:
    """`latent` in the sampler's scale, (1, 4, h, w); the image is 8 times its size."""
    scaled = (latent / model.info.vae_scaling_factor).to(model.vae.dtype)
    image = model.vae.decode(scaled, return_dict=False)[0]
    if not torch.isfinite(image).all():
        raise NonFinite("vae", "The VAE gave values that are not numbers: this model's VAE "
                               "does not hold in half precision.")
    return to_bytes(image)


def encode(model: Model, pixels: torch.Tensor) -> torch.Tensor:
    """`pixels`: 8-bit RGB, (h, w, 3). Its latent in the sampler's scale,
    (1, 4, h / 8, w / 8), fp32: the middle of what the VAE reads in it, with
    nothing drawn, so the same image is the same latent (the app's
    encodeImage())."""
    image = (pixels.permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1.0).to(model.vae.dtype)
    latent = model.vae.encode(image, return_dict=False)[0].mean.float()
    if not torch.isfinite(latent).all():
        raise NonFinite("vae", "The VAE gave values that are not numbers when reading the source image: "
                               "this model's VAE does not hold in half precision.")
    return latent * model.info.vae_scaling_factor
