"""An upscaler run over an image, tile by tile: the app's own way
(src/sd/ort/Upscaler.cpp) with the model read by spandrel. The app cut the
image into tiles and gives the blend at their edges; the engine computes no
grid. The model is loaded for the request and let go after it.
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
from .run import read_source, write_image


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
def run_upscale(request: messages.Upscale, device: torch.device, send: Callable[[messages.Message], None],
                check_stop: Callable[[], None]) -> messages.Message:
    """Runs the request and answers with its `done`. Stopped when `check_stop`
    raises, between two tiles: nothing is then written."""
    target = torch.device("cpu") if request.on_cpu else device
    name = os.path.basename(request.model)
    upscaler = load(request.model, target)
    try:
        scale = int(upscaler.scale)
        if scale != request.scale:
            stem = os.path.splitext(name)[0]
            raise BadInput(f"The upscaler {name} enlarges {scale} times and its description says "
                           f"{request.scale}: write \"scale\": {scale} in {stem}.json beside it.")
        print(f"Upscaler {name} ({upscaler.architecture.name}, x{scale}) on {target.type}, "
              f"{'fp16' if upscaler.dtype == torch.float16 else 'fp32'}; image {request.width} x {request.height}, "
              f"{len(request.xs) * len(request.ys)} tiles", flush=True)
        width, height = request.width, request.height
        tile_w, tile_h = request.tile_width, request.tile_height
        image = read_source(request.input, width, height, torch.device("cpu")).permute(2, 0, 1).float() / 255.0
        # Summed off the card: at 4 times the image is larger than what the tiles take.
        total = torch.zeros(3, height * scale, width * scale)
        weight = torch.zeros(height * scale, width * scale)
        ramp = torch.tensor(request.ramp, dtype=torch.float32)
        tiles = len(request.xs) * len(request.ys)
        done = 0
        for y0 in request.ys:
            for x0 in request.xs:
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
                send(messages.tile(request.id, done, tiles))
        # To the nearest level, as the app's own upscale rounds.
        levels = ((total / weight).clamp(0.0, 1.0) * 255.0 + 0.5).floor().to(torch.uint8)
        write_image(request.output, levels.permute(1, 2, 0).contiguous().numpy())
        send(messages.image(request.id, 1, request.output, width * scale, height * scale))
        return messages.done(request.id, images=1, skipped=0)
    finally:
        del upscaler
        gc.collect()
        devices.empty_cache(target)
