"""The denoising loop: the app's own (src/sd/ort/SdDenoise.cpp, SdUNet.cpp),
with the guidance done at each step. The latent is kept in fp32 whatever the
UNet runs in.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch

from . import sampling
from .failures import NonFinite
from .model import Model
from .text import Text


@dataclass
class Guidance:
    scale: float            # on the prompt
    negative_scale: float   # on the negative prompt; the same as `scale` is the usual guidance
    rescale: float          # 0 = off

    @property
    def prompt_only(self) -> bool:
        """Guidance 1 on both sides: the blend is the prompt's result itself,
        so the negative prompt is not run. Half the time per step; what the
        few-step models are run at."""
        return self.scale == 1.0 and self.negative_scale == 1.0


def sdxl_time_ids(width: int, height: int, crop_top: int, crop_left: int) -> list[float]:
    """Original size, crop, target size, as SDXL was trained with them."""
    return [float(height), float(width), float(crop_top), float(crop_left), float(height), float(width)]


def _unet(model: Model, x_t: torch.Tensor, timestep: int, hidden: torch.Tensor,
          pooled: torch.Tensor | None, time_ids: torch.Tensor | None) -> torch.Tensor:
    """The noise the UNet reads in each latent of the batch, in fp32."""
    batch = x_t.shape[0]
    added = None
    if pooled is not None and time_ids is not None:
        added = {"text_embeds": pooled, "time_ids": time_ids.expand(batch, -1)}
    steps = torch.full((batch,), timestep, dtype=torch.long, device=x_t.device)
    out = model.unet(x_t.to(model.unet.dtype), steps, encoder_hidden_states=hidden,
                     added_cond_kwargs=added, return_dict=False)[0]
    return out.float()


def _guided(model: Model, x_t: torch.Tensor, timestep: int, prompt: Text, negative: Text,
            guidance: Guidance, time_ids: torch.Tensor | None) -> torch.Tensor:
    if guidance.prompt_only:
        return _unet(model, x_t, timestep, prompt.hidden, prompt.pooled, time_ids)
    # Both sides in one call of the UNet: the negative first.
    pooled = None
    if prompt.pooled is not None and negative.pooled is not None:
        pooled = torch.cat([negative.pooled, prompt.pooled])
    both = _unet(model, x_t.expand(2, -1, -1, -1), timestep,
                 torch.cat([negative.hidden, prompt.hidden]), pooled, time_ids)
    u_eps, c_eps = both[0:1], both[1:2]
    # Usual:  eps = u + scale * (c - u)
    # Split:  eps = u * (1 - negative_scale) + scale * c
    # The same when the two scales are equal.
    eps = u_eps * (1.0 - guidance.negative_scale) + guidance.scale * c_eps
    if guidance.rescale > 0.0:
        # Lin et al. 2023: the blend given back the spread of the prompt's own
        # result, against the oversaturation of a high guidance.
        std_c, std_eps = c_eps.std(correction=0), eps.std(correction=0)
        if std_c > 0 and std_eps > 0:
            eps = (guidance.rescale * (std_c / std_eps) + (1.0 - guidance.rescale)) * eps
    return eps


def denoise(model: Model, noise: torch.Tensor, sigmas: np.ndarray, alphas: np.ndarray, sampler: str,
            prompt: Text, negative: Text, guidance: Guidance, time_ids: torch.Tensor | None,
            check_stop: Callable[[], None], on_step: Callable[[int, torch.Tensor], None],
            source: torch.Tensor | None = None, start_step: int = 0) -> torch.Tensor:
    """From `noise` (N(0,1), (blocks, 4, h, w), fp32: sampling.noise_blocks)
    down the levels of `sigmas`: its first latent is what the run starts from,
    the next ones what a sampler that adds noise takes, one at each step it
    runs but the last. With a `source` (an Edit: a latent in the sampler's
    scale) and a `start_step` after the first, the run starts from the source
    under the noise of that step's level and runs the steps from there.
    `check_stop` is called before each step; `on_step` after it, with its
    number among the steps run, from 1, and the image as the run sees it at
    that step ((1, 4, h, w), the clean latent the step estimated, in the
    sampler's scale)."""
    steps = len(sigmas) - 1
    x = noise[0:1] * float(sigmas[start_step])
    if source is not None and start_step > 0:
        x = source + x
    state = sampling.SamplerState()
    for index in range(start_step, steps):
        check_stop()
        sigma, sigma_next = float(sigmas[index]), float(sigmas[index + 1])
        c_in = 1.0 / float(np.sqrt(np.float32(1.0) + sigmas[index] * sigmas[index]))
        timestep = sampling.sigma_to_timestep(sigma, alphas)
        eps = _guided(model, x * c_in, timestep, prompt, negative, guidance, time_ids)
        if not torch.isfinite(eps).all():
            raise NonFinite("unet", f"The UNet gave values that are not numbers at step {index + 1} "
                                    f"(noise level {sigma:.3f}): try a lower guidance.")
        denoised = x - sigma * eps
        done = index - start_step + 1
        added = noise[done:done + 1] if done < noise.shape[0] else None
        x = sampling.step(sampler, x, denoised, sigma, sigma_next, state, added)
        on_step(done, denoised)
    return x
