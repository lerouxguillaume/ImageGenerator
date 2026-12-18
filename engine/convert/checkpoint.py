"""
A checkpoint as the engine reads it: one folder per part, in diffusers' own
layout, and model.json.

    <output>/unet/            config.json + diffusion_pytorch_model.safetensors
    <output>/vae/             the same (encoder and decoder are one model)
    <output>/text_encoder/    config.json + model.safetensors
    <output>/text_encoder_2/  SDXL only
    <output>/model.json       written last: its presence says the folder is whole

No tokenizer and no scheduler: the app's own are used. Nothing is run here:
the conversion is checked for what it can get wrong by itself (a weight of the
model the file does not hold, a value that does not fit the stored precision,
a saved file that is not what was built). That the model makes an image is
seen where it runs: the engine refuses an output that is not a number, and
names the part.

Each part is read from the file by itself, cast as it is read, saved and let
go: what is held at once is one part at its stored precision, whatever the
file's (an SDXL UNet in fp16 is 5 GB; the whole checkpoint in fp32 would be 14).

The rules at the top need no torch: the tests import this module without it.
"""
from __future__ import annotations

import gc
import json
import os
import shutil
import struct
import time
from dataclasses import dataclass

# model.json's "format". 1, or no such key: the ONNX exports of before the
# engine, which the app no longer lists (src/family/ModelFormat.hpp).
MODEL_FORMAT = 2


@dataclass(frozen=True)
class Part:
    name: str                  # its folder, and its key in model.json
    title: str                 # in the step line: "[2/4  VAE]"
    stored: str                # the precision of its file: "fp16" | "fp32"
    run: str                   # the precision the engine runs it at
    prefixes: tuple[str, ...]  # the checkpoint's tensors that are this part's


# The UNet is stored as it runs: in fp32 it would be twice the file for
# nothing. The small parts are stored in fp32, which loses nothing: what they
# run at can then change without a new import (a cast at the load).
# - Text encoders run in fp32: SD 1.5's was needed in fp32 on the ONNX route;
#   whether fp16 gives the same image is compared at step 2 of the engine.
# - The VAE runs in fp16: measured on 2026-12-14 (SD 1.5, and an SDXL
#   checkpoint at 0.06/255 from fp32 with no NaN; fp32 does not fit a 1536
#   decode on 12 GB). A checkpoint whose VAE overflows in fp16 is what the
#   engine's run check is for.
_UNET = Part("unet", "UNet", "fp16", "fp16", ("model.diffusion_model.",))
_VAE = Part("vae", "VAE", "fp32", "fp16", ("first_stage_model.",))

_PARTS = {
    "sd15": (
        _UNET, _VAE,
        Part("text_encoder", "Text encoder", "fp32", "fp32", ("cond_stage_model.",)),
    ),
    "sdxl": (
        _UNET, _VAE,
        Part("text_encoder", "Text encoder (CLIP-L)", "fp32", "fp32", ("conditioner.embedders.0.",)),
        Part("text_encoder_2", "Text encoder (OpenCLIP-G)", "fp32", "fp32", ("conditioner.embedders.1.",)),
    ),
}


def parts_of(arch: str) -> tuple[Part, ...]:
    """The parts of a family, in the order they are converted (the largest first)."""
    try:
        return _PARTS[arch]
    except KeyError:
        raise RuntimeError(f"Unknown architecture '{arch}'") from None


def keys_of(part: Part, names) -> list[str]:
    """The tensors of `names` that are this part's, in the file's order."""
    return [n for n in names if n.startswith(part.prefixes)]


def model_json(arch: str, vae_scaling_factor: float) -> dict:
    """What model.json holds. `capabilities` is read by the app as it was for
    an ONNX export; every one is true here, since nothing of a size or of a
    LoRA's names is fixed in these files."""
    return {
        "format": MODEL_FORMAT,
        "type": arch,
        "vae_scaling_factor": float(vae_scaling_factor),
        "parts": {
            p.name: {"folder": p.name, "stored": p.stored, "run": p.run}
            for p in parts_of(arch)
        },
        "capabilities": {
            "vae_encoder_available": True,
            "lora_compatible": True,
            "hires_capable": True,
            "pixel_hires_capable": True,
        },
    }


# ── safetensors headers ───────────────────────────────────────────────────────

_MAX_HEADER_BYTES = 100 * 1024 * 1024


def read_header(path: str) -> dict:
    """The header of a safetensors file without its "__metadata__": each
    tensor's name with its "dtype" and "shape". ValueError when it is not one."""
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError("not a safetensors file (no header)")
        (size,) = struct.unpack("<Q", raw)
        if size == 0 or size > _MAX_HEADER_BYTES:
            raise ValueError("not a safetensors file (header size)")
        header = json.loads(f.read(size).decode("utf-8"))
    header.pop("__metadata__", None)
    return header


def saved_shapes(folder: str) -> dict[str, tuple[int, ...]]:
    """Each tensor of a saved part with its shape, over every .safetensors
    file of its folder (a large part may be saved in several)."""
    shapes: dict[str, tuple[int, ...]] = {}
    for name in sorted(os.listdir(folder)):
        if name.endswith(".safetensors"):
            for tensor, entry in read_header(os.path.join(folder, name)).items():
                shapes[tensor] = tuple(entry["shape"])
    return shapes


def saved_differs(built: dict[str, tuple[int, ...]], saved: dict[str, tuple[int, ...]]) -> str:
    """Why what was saved is not what was built; "" when it is."""
    missing = sorted(set(built) - set(saved))
    extra = sorted(set(saved) - set(built))
    wrong = sorted(n for n in built if n in saved and tuple(built[n]) != tuple(saved[n]))
    said = []
    for what, names in (("not saved", missing), ("saved and not in the model", extra),
                        ("saved with another shape", wrong)):
        if names:
            said.append(f"{len(names)} {what} ({names[0]}{', ...' if len(names) > 1 else ''})")
    return "; ".join(said)


# ── What a folder holds ───────────────────────────────────────────────────────

def part_done(output_dir: str, part: Part) -> bool:
    """A part's folder is there: it is made under another name and takes its
    own only once it is whole (convert_part), so a run that was stopped leaves
    no half-written part under it."""
    return os.path.isfile(os.path.join(output_dir, part.name, "config.json"))


def vae_scaling_factor_of(output_dir: str) -> float:
    with open(os.path.join(output_dir, "vae", "config.json"), encoding="utf-8") as f:
        return float(json.load(f)["scaling_factor"])


def write_model_json(output_dir: str, arch: str) -> None:
    """The last file: written whole or not at all."""
    data = model_json(arch, vae_scaling_factor_of(output_dir))
    path = os.path.join(output_dir, "model.json")
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(path + ".tmp", path)


# ── The conversion (torch from here on) ───────────────────────────────────────

def _read_part(model_file: str, part: Part) -> dict:
    """The part's tensors, each cast to the part's stored precision as it is
    read. A value that does not fit fp16 is refused here, with its name: cast,
    it would be an infinity the model then carries into every image."""
    import torch
    from safetensors import safe_open

    dtype = torch.float16 if part.stored == "fp16" else torch.float32
    tensors = {}
    with safe_open(model_file, framework="pt") as f:
        for name in keys_of(part, f.keys()):
            t = f.get_tensor(name)
            if t.is_floating_point() and t.dtype != dtype:
                cast = t.to(dtype)
                if dtype == torch.float16 and not torch.isfinite(cast).all() and torch.isfinite(t).all():
                    raise RuntimeError(
                        f"{name} holds a value too large for half precision: "
                        "this checkpoint cannot be stored in fp16.")
                t = cast
            tensors[name] = t
    if not tensors:
        raise RuntimeError(
            f"The file holds no {part.title} (no tensor named {part.prefixes[0]}...): "
            "it is not a whole checkpoint.")
    return tensors


def _build(part: Part, tensors: dict, config: str, local_files_only: bool):
    """The diffusers model of a part, filled from its tensors."""
    import torch
    from diffusers import AutoencoderKL, UNet2DConditionModel
    from diffusers.loaders.single_file_utils import create_diffusers_clip_model_from_ldm
    from transformers import CLIPTextModel, CLIPTextModelWithProjection

    dtype = torch.float16 if part.stored == "fp16" else torch.float32
    if part.name in ("unet", "vae"):
        cls = UNet2DConditionModel if part.name == "unet" else AutoencoderKL
        # The tensors themselves are taken in place of a path, as the
        # parameter's name says and its annotation does not.
        return cls.from_single_file(tensors, config=config,  # pyright: ignore[reportArgumentType]
                                    subfolder=part.name, torch_dtype=dtype,
                                    low_cpu_mem_usage=True, local_files_only=local_files_only)
    # The text encoders are transformers' models, which have no loader for a
    # checkpoint of this layout: this is the function diffusers' own pipeline
    # loader calls for them. Not a public one; diffusers is pinned to a version.
    cls = CLIPTextModelWithProjection if part.name == "text_encoder_2" else CLIPTextModel
    return create_diffusers_clip_model_from_ldm(cls, tensors, subfolder=part.name, config=config,
                                                torch_dtype=dtype, local_files_only=local_files_only)


def _check_built(part: Part, model) -> None:
    """Every weight of the model came from the file, and none is NaN or infinite."""
    import torch

    from .loading import assert_no_meta_tensors

    assert_no_meta_tensors(model, part.title)
    for name, tensor in model.state_dict().items():
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise RuntimeError(f"{part.title}: {name} holds a value that is not a number. "
                               "The checkpoint is damaged.")


def convert_part(model_file: str, output_dir: str, part: Part, config: str,
                 local_files_only: bool) -> None:
    tensors = _read_part(model_file, part)
    model = _build(part, tensors, config, local_files_only)
    del tensors
    _check_built(part, model)
    built = {name: tuple(t.shape) for name, t in model.state_dict().items()}

    final = os.path.join(output_dir, part.name)
    staging = final + ".tmp"
    shutil.rmtree(staging, ignore_errors=True)
    model.save_pretrained(staging)   # safetensors: the default of both libraries, checked below
    del model
    gc.collect()

    if why := saved_differs(built, saved_shapes(staging)):
        raise RuntimeError(f"{part.title}: the saved file is not the model that was built: {why}.")
    os.replace(staging, final)
    print(f"  {len(built)} tensors, {part.stored}", flush=True)


def _with_config(model_file: str, convert) -> None:
    """Runs `convert(config, local_files_only, again)` with the family's description:
    the copy shipped with the app, else the local cache, else fetched (as the
    training's load does, load_single_file_pipeline in scripts/export_env.py)."""
    from . import shipped_configs
    from .loading import base_config_of

    source, shipped = base_config_of(model_file)
    if source is None:
        raise RuntimeError("The checkpoint's family could not be read from the file: "
                           "it is not one this app imports.")
    if shipped:
        if missing := shipped_configs.missing_files(source):
            raise RuntimeError(
                "The app's files are incomplete: "
                + ", ".join(os.path.join(source, m) for m in missing)
                + (" is" if len(missing) == 1 else " are")
                + " missing. Copy the app's folder again.")
        print(f"  Base model config: {os.path.basename(source)} (shipped with the app)", flush=True)
        convert(source, True, False)
        return
    try:
        convert(source, True, False)
    except OSError as e:
        # "Config not in the cache" (the first import of this family). `again`:
        # the parts this run has saved are kept.
        print(f"  Base model config {source} not usable from the local cache "
              f"({type(e).__name__}) - fetching it online", flush=True)
        convert(source, False, True)


def convert_checkpoint(model_file: str, output_dir: str, arch: str, *, resume: bool = False) -> None:
    """Converts `model_file` into `output_dir`. `resume`: the parts the folder
    already holds are kept (an import of this same file that was stopped)."""
    from .loading import check_dependencies, check_model_file, patch_hf_hub_symlink_fallback

    check_dependencies(required=["torch", "diffusers", "transformers", "safetensors", "accelerate"])
    check_model_file(model_file)
    if not model_file.lower().endswith(".safetensors"):
        # A pickle would be read with torch.load(weights_only=True); the app's
        # window takes .safetensors only, and nothing else has been tried.
        raise RuntimeError("Only a .safetensors checkpoint is imported.")
    os.makedirs(output_dir, exist_ok=True)
    patch_hf_hub_symlink_fallback()
    parts = parts_of(arch)
    t_total = time.time()

    def convert(config: str, local_files_only: bool, again: bool) -> None:
        for number, part in enumerate(parts, start=1):
            print(f"\n[{number}/{len(parts)}  {part.title}]", flush=True)
            if (resume or again) and part_done(output_dir, part):
                print("  Already converted - kept", flush=True)
                continue
            t0 = time.time()
            # A folder of that name from a run that is not resumed.
            shutil.rmtree(os.path.join(output_dir, part.name), ignore_errors=True)
            try:
                convert_part(model_file, output_dir, part, config, local_files_only)
            except MemoryError as e:
                raise RuntimeError(f"{part.title}: out of memory. Close other applications "
                                   "and import the file again.") from e
            print(f"  Done in {time.time() - t0:.1f}s", flush=True)

    _with_config(model_file, convert)
    write_model_json(output_dir, arch)
    print(f"\nModel converted to {output_dir}  (total: {time.time() - t_total:.0f}s)", flush=True)
