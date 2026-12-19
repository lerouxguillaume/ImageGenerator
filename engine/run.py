"""A job from its message to its images: from a prompt, or from an image and a
prompt (an Edit), with its LoRAs and a second pass at a larger size, for now."""
from __future__ import annotations

import os
import time
from collections.abc import Callable

import numpy as np
import torch
import torch.nn.functional as F

from . import device as devices
from . import lora, messages, sampling, text, upscale, vae
from .denoise import Guidance, denoise, sdxl_time_ids
from .failures import BadInput, NonFinite
from .model import Model


def read_noise(path: str, width: int, height: int, blocks: int, device: torch.device) -> torch.Tensor:
    """The noise the app drew: N(0,1), float32, little-endian, `blocks`
    latents of 4 x height/8 x width/8 values (sampling.noise_blocks): the
    starting noise, then what the sampler adds at each step. The engine draws
    no random number."""
    shape = (blocks, 4, height // 8, width // 8)
    wanted = blocks * 4 * shape[2] * shape[3]
    try:
        values = np.fromfile(path, dtype="<f4")
    except OSError as e:
        raise BadInput(f"The noise file cannot be read: {path} ({e.strerror or e}).") from None
    if values.size != wanted:
        steps = "" if blocks == 1 else f" with the noise of {blocks - 1} steps"
        raise BadInput(f"The noise file holds {values.size} values, not the {wanted} "
                       f"of a {width} x {height} image{steps}.")
    return torch.from_numpy(values.astype(np.float32, copy=False)).reshape(shape).to(device)


def read_source(path: str, width: int, height: int, device: torch.device) -> torch.Tensor:
    """The image an Edit starts from, as the app wrote it at the job's size:
    8-bit RGB, row by row, no header. (height, width, 3)."""
    try:
        values = np.fromfile(path, dtype=np.uint8)
    except OSError as e:
        raise BadInput(f"The source image's file cannot be read: {path} ({e.strerror or e}).") from None
    if values.size != width * height * 3:
        raise BadInput(f"The source image's file holds {values.size} bytes, not the {width * height * 3} "
                       f"of a {width} x {height} image.")
    return torch.from_numpy(values).reshape(height, width, 3).to(device)


def enlarge(model: Model, latent: torch.Tensor, hires: messages.Hires,
            check_stop: Callable[[], None]) -> torch.Tensor:
    """What the first pass made, at the size of the second: the latent itself
    resized, or the image it decodes to, resized (after an upscaler, or
    alone) and read again by the VAE. The app decided the resize and what is
    kept of it (a pass whose shape is not the first one's loses a thin edge).
    In fp32, with no rounding to 8 bits in between."""
    def kept(resized: torch.Tensor, width: int, height: int) -> torch.Tensor:
        return resized[:, :, hires.top:hires.top + height, hires.left:hires.left + width]

    size = (hires.resize_height, hires.resize_width)
    if hires.mode == messages.HIRES_LATENT:
        return kept(F.interpolate(latent, size=size, mode="bilinear", align_corners=False),
                    hires.width // 8, hires.height // 8)
    image = vae.decode_image(model, latent).float().clamp(-1.0, 1.0)
    if hires.upscaler is not None:
        # The upscaler reads and gives 0..1, off the card; its result is
        # often larger than the pass and is then reduced by area.
        upscaled = upscale.enlarge(((image[0] + 1.0) / 2.0).cpu(), hires.upscaler, model.device, check_stop)
        image = (upscaled * 2.0 - 1.0).unsqueeze(0).to(model.device)
    if image.shape[3] > hires.width:   # as the app's own path chooses its filter
        large = F.interpolate(image, size=size, mode="area")
    else:
        # A bicubic resize goes past the ends of the range at a sharp edge.
        large = F.interpolate(image, size=size, mode="bicubic", align_corners=False).clamp(-1.0, 1.0)
    return vae.encode(model, kept(large, hires.width, hires.height), "the image between the two passes")


def write_image(path: str, pixels: np.ndarray) -> None:
    """8-bit RGB, row by row, no header: whole under its name or not there."""
    temporary = path + ".tmp"
    with open(temporary, "wb") as f:
        f.write(pixels.tobytes())
    os.replace(temporary, path)


def check_job(job: messages.Job) -> None:
    """What can be refused of a job before its model is loaded."""
    sampling.check_names(job.sampler, job.schedule)


@torch.inference_mode()
def run_job(model: Model, job: messages.Job, send: Callable[[messages.Message], None],
            check_stop: Callable[[], None]) -> messages.Message:
    """Runs the job on the loaded model and answers with its `done` message.
    Stopped when `check_stop` raises: the images sent before it stay."""
    check_job(job)
    alphas = sampling.alphas_cumprod()
    sigmas = sampling.schedule(job.schedule, alphas, job.steps)
    guidance = Guidance(job.guidance, job.negative_guidance, job.cfg_rescale)

    devices.start_peak(model.device)
    # Before the text: a LoRA changes the text encoders too. Said only when
    # the model really changes: the same LoRAs as the run before cost nothing.
    lora.apply(model, job.loras, check_stop, lambda: send(messages.stage(job.id, messages.STAGE_APPLYING_LORAS)))
    send(messages.stage(job.id, messages.STAGE_ENCODING_TEXT))
    t0 = time.perf_counter()
    asked = [job.prompt] if guidance.prompt_only else [job.prompt, job.negative]
    encoded, new = text.encode_all(model, asked)
    prompt, negative = encoded[0], encoded[-1]
    print(f"Text ready in {(time.perf_counter() - t0) * 1000:.0f} ms: {new} encoded, "
          f"{len(set(asked)) - new} kept from an earlier run", flush=True)
    time_ids = None
    if model.family == "sdxl":
        time_ids = torch.tensor([sdxl_time_ids(job.width, job.height, job.crop_top, job.crop_left)],
                                dtype=model.unet.dtype, device=model.device)

    # An Edit's source, read once: every image of the job starts from it.
    source = None
    if job.source is not None:
        send(messages.stage(job.id, messages.STAGE_ENCODING_IMAGE))
        t0 = time.perf_counter()
        try:
            source = vae.encode(model, vae.from_bytes(read_source(job.source, job.width, job.height, model.device)),
                                "the source image")
        except NonFinite as e:
            # No image of the job can be made: the job's failure, not an image skipped.
            raise BadInput(e.message) from None
        print(f"Source image encoded in {(time.perf_counter() - t0) * 1000:.0f} ms; the run starts at step "
              f"{job.start_step + 1} of {job.steps}", flush=True)
    run_steps = job.steps - job.start_step
    # The second pass: its own noise levels, and on SDXL its own size told.
    hires = job.hires
    hires_steps = hires.steps - hires.start_step if hires else 0
    hires_sigmas = sampling.schedule(job.schedule, alphas, hires.steps) if hires else None
    hires_time_ids = None
    if hires and model.family == "sdxl":
        hires_time_ids = torch.tensor([sdxl_time_ids(hires.width, hires.height, 0, 0)],
                                      dtype=model.unet.dtype, device=model.device)
    all_steps = run_steps + hires_steps
    out_width, out_height = (hires.width, hires.height) if hires else (job.width, job.height)

    def said(image: int, step: int, estimate: torch.Tensor) -> None:
        """The step's message, with the image as the run sees it when the job
        asked for its preview: a few hundred kB at most, in half precision
        (the app makes an 8-bit picture of it, an eighth of the image's size)."""
        latent = None
        if job.preview:
            planes = estimate[0].to(torch.float16).cpu().contiguous().numpy().astype("<f2", copy=False)
            latent = messages.latent_text(planes.tobytes(), estimate.shape[3], estimate.shape[2])
        send(messages.step(job.id, image, step, all_steps, latent))

    made = skipped = 0
    for index, spec in enumerate(job.images, start=1):
        check_stop()
        print(f"--- Image {index}/{len(job.images)} (seed {spec.seed}) ---", flush=True)
        noise = read_noise(spec.noise, job.width, job.height, sampling.noise_blocks(job.sampler, run_steps),
                           model.device)
        send(messages.stage(job.id, messages.STAGE_DENOISING))
        t0 = time.perf_counter()
        try:
            latent = denoise(model, noise, sigmas, alphas, job.sampler, prompt, negative, guidance, time_ids,
                             check_stop, lambda step, estimate, image=index: said(image, step, estimate),
                             source, job.start_step)
            if hires is not None and hires_sigmas is not None and spec.hires_noise is not None:
                if hires.upscaler is not None:
                    send(messages.stage(job.id, messages.STAGE_HIRES_UPSCALING))
                    large = enlarge(model, latent, hires, check_stop)
                    send(messages.stage(job.id, messages.STAGE_HIRES_DENOISING))
                else:
                    send(messages.stage(job.id, messages.STAGE_HIRES_DENOISING))
                    large = enlarge(model, latent, hires, check_stop)
                check_stop()
                hires_noise = read_noise(spec.hires_noise, hires.width, hires.height,
                                         sampling.noise_blocks(job.sampler, hires_steps), model.device)
                latent = denoise(model, hires_noise, hires_sigmas, alphas, job.sampler, prompt, negative, guidance,
                                 hires_time_ids, check_stop,
                                 lambda step, estimate, image=index: said(image, run_steps + step, estimate),
                                 large, hires.start_step)
            t1 = time.perf_counter()
            # From here the image is made: a stop asked during the decode
            # comes too late to stop anything.
            send(messages.stage(job.id, messages.STAGE_DECODING))
            pixels = vae.decode(model, latent)
        except NonFinite as e:
            print(f"Image {index} skipped: {e.message}", flush=True)
            send(messages.skipped(job.id, index, e.part, e.message))
            skipped += 1
            continue
        write_image(spec.output, pixels)
        held = devices.memory(model.device)
        print(f"Denoised in {t1 - t0:.2f}s ({(t1 - t0) * 1000 / all_steps:.0f} ms a step), "
              f"decoded in {(time.perf_counter() - t1) * 1000:.0f} ms; the engine took up to "
              f"{devices.peak_mb(model.device)} MB of the card, which has {held['free_mb']} MB free", flush=True)
        send(messages.image(job.id, index, spec.output, out_width, out_height))
        made += 1
    return messages.done(job.id, images=made, skipped=skipped)


@torch.inference_mode()
def run_upscale(request: messages.Upscale, device: torch.device, send: Callable[[messages.Message], None],
                check_stop: Callable[[], None]) -> messages.Message:
    """An image file enlarged by an upscaler into another; answers with the
    request's `done`. Stopped when `check_stop` raises, between two tiles:
    nothing is then written."""
    scale = request.plan.scale
    image = read_source(request.input, request.width, request.height, torch.device("cpu"))
    large = upscale.enlarge(image.permute(2, 0, 1).float() / 255.0, request.plan, device, check_stop,
                            lambda tile, tiles: send(messages.tile(request.id, tile, tiles)))
    # To the nearest level, as the app's own upscale rounds.
    levels = (large * 255.0 + 0.5).floor().to(torch.uint8)
    write_image(request.output, levels.permute(1, 2, 0).contiguous().numpy())
    send(messages.image(request.id, 1, request.output, request.width * scale, request.height * scale))
    return messages.done(request.id, images=1, skipped=0)
