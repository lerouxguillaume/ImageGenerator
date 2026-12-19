"""A job from its message to its images: from a prompt, or from an image and a
prompt (an Edit), with its LoRAs, for now."""
from __future__ import annotations

import os
import time
from collections.abc import Callable

import numpy as np
import torch

from . import device as devices
from . import lora, messages, sampling, text, vae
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
            source = vae.encode(model, read_source(job.source, job.width, job.height, model.device))
        except NonFinite as e:
            # No image of the job can be made: the job's failure, not an image skipped.
            raise BadInput(e.message) from None
        print(f"Source image encoded in {(time.perf_counter() - t0) * 1000:.0f} ms; the run starts at step "
              f"{job.start_step + 1} of {job.steps}", flush=True)
    run_steps = job.steps - job.start_step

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
                             check_stop, lambda step, image=index: send(messages.step(job.id, image, step, run_steps)),
                             source, job.start_step)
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
        print(f"Denoised in {t1 - t0:.2f}s ({(t1 - t0) * 1000 / run_steps:.0f} ms a step), "
              f"decoded in {(time.perf_counter() - t1) * 1000:.0f} ms; the engine took up to "
              f"{devices.peak_mb(model.device)} MB of the card, which has {held['free_mb']} MB free", flush=True)
        send(messages.image(job.id, index, spec.output, job.width, job.height))
        made += 1
    return messages.done(job.id, images=made, skipped=skipped)
