"""The rules of a LoRA training that need neither torch nor a model: the images
and their captions, the size an image is trained at, the names of the layers in
the file, the count of steps, the names of the files. Covered by
tests/scripts/test_lora_train_rules.py; scripts/train_lora.py runs the loop.
"""
from __future__ import annotations

import math
import os
import re

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")

# An image is trained at its own size, brought under this area and cut to a
# multiple of this step (the UNet halves the latent three times: 64 pixels).
MAX_AREA = 1024 * 1024
SIZE_STEP = 64
MIN_SIDE = 256


class TrainingInputError(ValueError):
    """Something in what the training was given: said as it is, no traceback."""


# ── the images and their captions ─────────────────────────────────────────────

def read_caption(path: str) -> str:
    """The caption of an image: the text of the .txt beside it, on one line.

    utf-8-sig: a caption written on Windows may start with a byte order mark,
    which would otherwise become the first character of the first tag.
    """
    with open(path, encoding="utf-8-sig") as f:
        return " ".join(f.read().split())


def read_image_list(path: str) -> list[str]:
    """The file names of an image list: one a line, blank lines passed over.

    The app writes such a list from its checks before a training (the images
    with a caption that the user did not take out). utf-8-sig, as a caption.
    """
    try:
        with open(path, encoding="utf-8-sig") as f:
            names = [line.strip() for line in f]
    except OSError as e:
        raise TrainingInputError(f"the image list cannot be read: {path} ({e.strerror})") from e
    names = [n for n in names if n]
    if not names:
        raise TrainingInputError(f"the image list names no image: {path}")
    return names


def list_pairs(folder: str, only: list[str] | None = None) -> list[tuple[str, str]]:
    """(image file, caption) of every image of `folder`, in name order.

    An image without a caption file stops the run and is named: a caption left
    out by mistake would train the image on an empty prompt without a word.

    `only`: the file names to keep (an image list); the other images of the
    folder are not looked at, captions or not. A name that is not an image of
    the folder stops the run and is named.
    """
    if not os.path.isdir(folder):
        raise TrainingInputError(f"no such folder: {folder}")
    present = sorted(os.listdir(folder))
    if only is not None:
        wanted = set(only)
        absent = sorted(n for n in wanted
                        if n not in present or os.path.splitext(n)[1].lower() not in IMAGE_EXTENSIONS)
        if absent:
            raise TrainingInputError("not an image of the folder: " + ", ".join(absent))
        present = [n for n in present if n in wanted]
    pairs = []
    missing = []
    for name in present:
        stem, ext = os.path.splitext(name)
        if ext.lower() not in IMAGE_EXTENSIONS:
            continue
        caption_file = os.path.join(folder, stem + ".txt")
        if not os.path.isfile(caption_file):
            missing.append(name)
            continue
        pairs.append((os.path.join(folder, name), read_caption(caption_file)))
    if missing:
        raise TrainingInputError("no caption file (.txt) for: " + ", ".join(missing))
    if not pairs:
        raise TrainingInputError(f"no image in {folder}")
    return pairs


def with_trigger(caption: str, trigger: str) -> str:
    """The caption with the trigger word first, unless one of its tags is it."""
    trigger = trigger.strip()
    if not trigger:
        return caption
    tags = [t.strip() for t in caption.split(",")]
    if trigger in tags:
        return caption
    return trigger + (", " + caption if caption else "")


# ── the size an image is trained at ───────────────────────────────────────────

def train_size(width: int, height: int, max_area: int = MAX_AREA,
               step: int = SIZE_STEP) -> tuple[tuple[int, int], tuple[int, int]]:
    """((resized w, h), (trained w, h)) for an image of width x height.

    Never enlarged. Above `max_area` it is scaled down, keeping its shape; then
    the middle is kept, each side cut down to a multiple of `step`.
    """
    if width <= 0 or height <= 0:
        raise TrainingInputError(f"not an image size: {width}x{height}")
    scale = min(1.0, math.sqrt(max_area / (width * height)))
    resized = (max(1, round(width * scale)), max(1, round(height * scale)))
    trained = (resized[0] // step * step, resized[1] // step * step)
    if min(trained) < MIN_SIDE:
        raise TrainingInputError(
            f"an image of {width}x{height} is too small to train on (under {MIN_SIDE} pixels)")
    return resized, trained


def crop_origin(resized: tuple[int, int], trained: tuple[int, int]) -> tuple[int, int]:
    """(left, top) of the part that is kept: the middle."""
    return (resized[0] - trained[0]) // 2, (resized[1] - trained[1]) // 2


# ── the layers and their names ────────────────────────────────────────────────

# The layers a plain LoRA trains, as kohya's sd-scripts does: every linear layer
# inside a transformer block of the UNet (attention projections, feed-forward,
# proj_in / proj_out). The class name of the module that holds them:
TARGET_BLOCK_CLASS = "Transformer2DModel"

_ATTENTION = re.compile(r"^(down_blocks|up_blocks)_(\d+)_attentions_(\d+)_(.+)$")
_MID = "mid_block_attentions_0_"


def ldm_layer_name(module_path: str) -> str:
    """The name of a UNet layer in a kohya file of an SDXL LoRA.

    `module_path` is the diffusers one ("down_blocks.1.attentions.0.proj_in").
    The file holds the LDM names, as sd-scripts writes them for SDXL and as
    other programs expect: three LDM blocks make one diffusers block, the
    attention is sub-module 1 (the inverse of ldmUnetKeyToDiffusers in
    src/sd/core/LoraParser.cpp, for the attention blocks, which are all a plain
    LoRA trains).
    """
    body = module_path.replace(".", "_")
    if body.startswith(_MID):
        return "lora_unet_middle_block_1_" + body[len(_MID):]
    m = _ATTENTION.match(body)
    if not m:
        raise TrainingInputError(f"not a layer of an attention block: {module_path}")
    side, block, layer, tail = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)
    if side == "down_blocks":
        return f"lora_unet_input_blocks_{3 * block + layer + 1}_1_{tail}"
    return f"lora_unet_output_blocks_{3 * block + layer}_1_{tail}"


# ── the run ───────────────────────────────────────────────────────────────────

def total_steps(images: int, repeats: int, epochs: int, max_steps: int = 0) -> int:
    """Steps of the whole run at batch 1; `max_steps` (0: none) cuts it short."""
    steps = images * repeats * epochs
    return min(steps, max_steps) if max_steps > 0 else steps


FILES_OF_A_RUN = 10


def epoch_ends(images: int, repeats: int, epochs: int, max_steps: int = 0) -> list[int]:
    """The steps after which a file is written, for a run given by its repeats
    and epochs: the end of each epoch, and the last step when `max_steps` cuts
    the run before one."""
    total = total_steps(images, repeats, epochs, max_steps)
    per_epoch = images * repeats
    return [e * per_epoch for e in range(1, epochs + 1) if e * per_epoch < total] + [total]


def spaced_ends(steps: int, files: int = FILES_OF_A_RUN) -> list[int]:
    """The steps after which a file is written, for a run given by its number
    of steps: `files` of them evenly spaced, the last one at the last step (a
    run of fewer steps than files writes one a step)."""
    count = min(files, steps)
    return [k * steps // count for k in range(1, count + 1)]


def times_seen(steps: int, images: int) -> int:
    """About how many times each image is seen in a run of `steps` steps: never
    under 1 (a run shorter than the dataset still shows what it reaches once)."""
    return max(1, round(steps / images)) if images > 0 else 0


def epoch_file(output: str, epoch: int, last: bool) -> str:
    """The file of an epoch: `output` for the last one, `name-000003.safetensors`
    beside it for the third (the names sd-scripts gives)."""
    if last:
        return output
    stem, ext = os.path.splitext(output)
    return f"{stem}-{epoch:06d}{ext}"


def header_metadata(*, trigger: str, rank: int, alpha: float, checkpoint: str,
                    learning_rate: float, images: int, repeats: int, epoch: int,
                    steps: int, seed: int) -> dict[str, str]:
    """The text header of the file. The `ss_` names are the ones sd-scripts
    writes and other programs show; a safetensors header holds strings only."""
    return {
        "ss_network_module": "networks.lora",
        "ss_network_dim": str(rank),
        "ss_network_alpha": str(float(alpha)),
        "ss_base_model_version": "sdxl_base_v1-0",
        "ss_sd_model_name": os.path.basename(checkpoint),
        "ss_learning_rate": str(learning_rate),
        "ss_num_train_images": str(images * repeats),
        "ss_epoch": str(epoch),
        "ss_steps": str(steps),
        "ss_seed": str(seed),
        "ss_mixed_precision": "bf16",
        "ss_optimizer": "torch.optim.AdamW",
        "modelspec.prediction_type": "epsilon",
        "imagegen.trainer": "ImageGenerator scripts/train_lora.py",
        "imagegen.trigger_word": trigger.strip(),
    }
