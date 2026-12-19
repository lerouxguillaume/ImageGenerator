"""An upscaler run over an image, tile by tile: the app's own way
(src/sd/ort/Upscaler.cpp) with the model read by spandrel. The app cut the
image into tiles and gives the blend at their edges; the engine computes no
grid. The model is loaded for the call and let go after it. No file of an
image and no message here: run.py has the requests.
"""
from __future__ import annotations

import gc
import os
from collections.abc import Callable
from typing import Any

import torch

from . import device as devices
from . import messages
from .failures import BadInput


def load(path: str, device: torch.device) -> Any:
    """The upscaler of a .safetensors file, on `device`: in half precision on
    a card when its network holds in it, else fp32. No other kind of file is
    opened: the engine loads no pickle."""
    name = os.path.basename(path)
    if not path.lower().endswith(".safetensors"):
        raise BadInput(f"The upscaler {name} is not a .safetensors file: the image engine reads no other kind.")
    # Here and not at the engine's start: it brings torchvision, two seconds
    # no run without an upscaler has to wait for.
    from safetensors.torch import load_file
    from spandrel import ImageModelDescriptor, ModelLoader

    try:
        state = load_file(path)
    except Exception as e:
        raise BadInput(f"The upscaler {name} could not be read ({type(e).__name__}: {e}).") from None
    try:
        found = ModelLoader().load_from_state_dict(state)
    except Exception as e:
        raise BadInput(f"The upscaler {name} is not of a kind this version knows ({type(e).__name__}).") from None
    if not isinstance(found, ImageModelDescriptor) or found.input_channels != 3 or found.output_channels != 3:
        raise BadInput(f"The file {name} is not an upscaler of colour images.")
    found.to(device)
    if device.type == "cuda" and found.supports_half:
        found.half()
    else:
        found.float()
    found.eval()
    return found


def weights(length: int, ramp: torch.Tensor, fade_in: bool, fade_out: bool) -> torch.Tensor:
    """The blend of a tile along one axis of `length` pixels: 1, and `ramp`
    (the app's, rising) at a side that touches a neighbour. Never 0."""
    out = torch.ones(length)
    count = ramp.shape[0]
    if fade_in:
        out[:count] = ramp
    if fade_out:
        out[length - count:] = ramp.flip(0)
    return out


@torch.inference_mode()
def enlarge(image: torch.Tensor, plan: messages.TilePlan, device: torch.device, check_stop: Callable[[], None],
            on_tile: Callable[[int, int], None] | None = None) -> torch.Tensor:
    """`image`, (3, h, w) in 0..1 on the processor, enlarged by the plan's
    upscaler: (3, h x scale, w x scale) in 0..1, fp32, on the processor (at 4
    times the image is larger than what the tiles take: it is summed off the
    card). `check_stop` is called before each tile; `on_tile` after it, with
    its number from 1 and how many there are."""
    target = torch.device("cpu") if plan.on_cpu else device
    name = os.path.basename(plan.model)
    upscaler = load(plan.model, target)
    try:
        scale = int(upscaler.scale)
        if scale != plan.scale:
            stem = os.path.splitext(name)[0]
            raise BadInput(f"The upscaler {name} enlarges {scale} times and its description says "
                           f"{plan.scale}: write \"scale\": {scale} in {stem}.json beside it.")
        height, width = image.shape[1], image.shape[2]
        tile_w, tile_h = plan.tile_width, plan.tile_height
        tiles = len(plan.xs) * len(plan.ys)
        print(f"Upscaler {name} ({upscaler.architecture.name}, x{scale}) on {target.type}, "
              f"{'fp16' if upscaler.dtype == torch.float16 else 'fp32'}; image {width} x {height}, "
              f"{tiles} tiles", flush=True)
        total = torch.zeros(3, height * scale, width * scale)
        weight = torch.zeros(height * scale, width * scale)
        ramp = torch.tensor(plan.ramp, dtype=torch.float32)
        done = 0
        for y0 in plan.ys:
            for x0 in plan.xs:
                check_stop()
                tile = image[:, y0:y0 + tile_h, x0:x0 + tile_w].unsqueeze(0).to(target, upscaler.dtype)
                out = upscaler(tile)[0].float().cpu()
                if tuple(out.shape) != (3, tile_h * scale, tile_w * scale):
                    raise BadInput(f"The upscaler {name} gave a tile of {out.shape[2]} x {out.shape[1]}, "
                                   f"not {tile_w * scale} x {tile_h * scale}.")
                if not torch.isfinite(out).all():
                    raise BadInput(f"The upscaler {name} gave values that are not numbers.")
                blend = (weights(tile_h * scale, ramp, y0 > 0, y0 + tile_h < height)[:, None]
                         * weights(tile_w * scale, ramp, x0 > 0, x0 + tile_w < width)[None, :])
                rows = slice(y0 * scale, (y0 + tile_h) * scale)
                columns = slice(x0 * scale, (x0 + tile_w) * scale)
                total[:, rows, columns] += out * blend
                weight[rows, columns] += blend
                done += 1
                if on_tile is not None:
                    on_tile(done, tiles)
        return (total / weight).clamp(0.0, 1.0)
    finally:
        del upscaler
        gc.collect()
        devices.empty_cache(target)
