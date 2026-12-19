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


def decode_image(model: Model, latent: torch.Tensor) -> torch.Tensor:
    """`latent` in the sampler's scale, (1, 4, h, w); the image is 8 times its
    size, (1, 3, 8h, 8w), about -1..1."""
    scaled = (latent / model.info.vae_scaling_factor).to(model.vae.dtype)
    image = model.vae.decode(scaled, return_dict=False)[0]
    if not torch.isfinite(image).all():
        raise NonFinite("vae", "The VAE gave values that are not numbers: this model's VAE "
                               "does not hold in half precision.")
    return image


def decode(model: Model, latent: torch.Tensor) -> np.ndarray:
    """The pixels of `latent`, 8-bit RGB."""
    return to_bytes(decode_image(model, latent))


def from_bytes(pixels: torch.Tensor) -> torch.Tensor:
    """8-bit RGB, (h, w, 3), as an image the VAE reads: (1, 3, h, w), -1..1,
    fp32 (the app's encodeImage())."""
    return pixels.permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1.0


def encode(model: Model, image: torch.Tensor, what: str) -> torch.Tensor:
    """`image`: (1, 3, h, w), -1..1. Its latent in the sampler's scale,
    (1, 4, h / 8, w / 8), fp32: the middle of what the VAE reads in it, with
    nothing drawn, so the same image is the same latent. `what` names the
    image in the sentence of a failure."""
    latent = model.vae.encode(image.to(model.vae.dtype), return_dict=False)[0].mean.float()
    if not torch.isfinite(latent).all():
        raise NonFinite("vae", f"The VAE gave values that are not numbers when reading {what}: "
                               "this model's VAE does not hold in half precision.")
    return latent * model.info.vae_scaling_factor
