"""A model of the engine's format (the folder engine/convert/checkpoint.py
writes) loaded on the device, one at a time.

diffusers and transformers are used for their models only: never a pipeline,
never a scheduler. Only safetensors is read: no pickle.
"""
from __future__ import annotations

import json
import os
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch

from . import device as devices
from .failures import ModelLoad

MODEL_FORMAT = 2
FAMILIES = ("sd15", "sdxl")
_PART_NAMES = {"sd15": ("unet", "vae", "text_encoder"),
               "sdxl": ("unet", "vae", "text_encoder", "text_encoder_2")}
_PRECISIONS = ("fp16", "fp32")


@dataclass(frozen=True)
class PartInfo:
    folder: str
    stored: str    # "fp16" | "fp32": the precision of its file
    run: str       # the precision it is run at on a card


@dataclass(frozen=True)
class ModelInfo:
    """model.json, checked."""
    family: str
    vae_scaling_factor: float
    parts: dict[str, PartInfo]


def read_info(model_dir: str) -> ModelInfo:
    """What model.json says. ModelLoad when the folder is not a model of this
    format: every sentence is one the app can show."""
    if not os.path.isdir(model_dir):
        raise ModelLoad(f"Model folder not found: {model_dir}")
    path = os.path.join(model_dir, "model.json")
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        raise ModelLoad(f"No model.json in {model_dir}: the folder is not an imported model.") from None
    except (OSError, ValueError) as e:
        raise ModelLoad(f"{path} cannot be read ({e}).") from None
    if not isinstance(data, dict) or data.get("format") != MODEL_FORMAT:
        raise ModelLoad("This model was imported by another version of the app: import its file again.")
    family = data.get("type")
    if family not in FAMILIES:
        raise ModelLoad(f"model.json names a family this engine does not run: {family!r}.")
    factor = data.get("vae_scaling_factor")
    if isinstance(factor, bool) or not isinstance(factor, (int, float)) or not factor > 0:
        raise ModelLoad("model.json has no VAE scaling factor.")
    listed = data.get("parts")
    parts = {}
    for name in _PART_NAMES[family]:
        entry = listed.get(name) if isinstance(listed, dict) else None
        if not isinstance(entry, dict):
            raise ModelLoad(f"model.json does not describe the part \"{name}\".")
        folder, stored, run = entry.get("folder"), entry.get("stored"), entry.get("run")
        if not isinstance(folder, str) or not folder or os.path.basename(folder) != folder or folder in (".", ".."):
            raise ModelLoad(f"model.json: the folder of \"{name}\" is not a folder's name.")
        if stored not in _PRECISIONS or run not in _PRECISIONS:
            raise ModelLoad(f"model.json: the precision of \"{name}\" is not fp16 or fp32.")
        parts[name] = PartInfo(folder, stored, run)
    return ModelInfo(family, float(factor), parts)


def _dtype(precision: str) -> torch.dtype:
    return torch.float16 if precision == "fp16" else torch.float32


def run_dtype(part: PartInfo, device: torch.device) -> torch.dtype:
    return _dtype(part.run) if devices.half_precision(device) else torch.float32


@dataclass
class Model:
    """The loaded model. It holds nothing of a run."""
    dir: str
    info: ModelInfo
    device: torch.device
    unet: Any               # diffusers.UNet2DConditionModel
    vae: Any                # diffusers.AutoencoderKL
    text_encoder: Any       # transformers.CLIPTextModel
    text_encoder_2: Any     # transformers.CLIPTextModelWithProjection (SDXL), else None
    # The texts encoded last, by their chunks (text.encode_all, which alone
    # reads and writes it). They are this model's encoders' and go with it.
    texts: OrderedDict[Any, Any] = field(default_factory=OrderedDict)
    # The LoRAs fused into the weights now, and the original of each weight
    # they changed, in the computer's memory (lora.apply and lora.restore,
    # which alone read and write the three). `lora_targets`: the weights a
    # LoRA can change by the name its file gives them, made at the first one.
    fused: tuple[Any, ...] = ()
    originals: dict[tuple[str, str], torch.Tensor] = field(default_factory=dict)
    lora_targets: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def family(self) -> str:
        return self.info.family

    @property
    def text_encoders(self) -> list[Any]:
        return [e for e in (self.text_encoder, self.text_encoder_2) if e is not None]

    @property
    def text_rests_off_device(self) -> bool:
        return text_rests_off_device(self.info, self.device)


def text_rests_off_device(info: ModelInfo, device: torch.device) -> bool:
    """Whether the text encoders are on the card only while they encode.

    SDXL's two take 3.3 GB in fp32 and work for a fraction of a second per
    run: left there, the UNet's steps at 1024 x 1024 no longer fit in 12 GB
    beside them (measured 2026-12-18: the card full, 3.5 s a step and a decode
    of 43 s in the system's memory). They wait in the computer's memory and
    cross for each text. SD 1.5's one is 0.5 GB and stays.
    """
    return device.type != "cpu" and info.family == "sdxl"


def _same_dir(a: str, b: str) -> bool:
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def is_loaded(model: Model | None, model_dir: str) -> bool:
    return model is not None and _same_dir(model.dir, model_dir)


def load(model_dir: str, device: torch.device, check_stop: Callable[[], None]) -> Model:
    """Loads the model of `model_dir`. `check_stop` is called between two
    parts and raises to stop the load there."""
    from diffusers import AutoencoderKL, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTextModelWithProjection

    info = read_info(model_dir)
    classes = {"unet": UNet2DConditionModel, "vae": AutoencoderKL, "text_encoder": CLIPTextModel,
               "text_encoder_2": CLIPTextModelWithProjection}
    loaded: dict[str, Any] = {}
    t_all = time.perf_counter()
    for name, part in info.parts.items():
        check_stop()
        t0 = time.perf_counter()
        folder = os.path.join(model_dir, part.folder)
        try:
            # The file's own precision is named: left out, an fp16 file is
            # read into fp32 weights (an SDXL UNet: 10 GB for nothing).
            module = classes[name].from_pretrained(folder, torch_dtype=_dtype(part.stored),
                                                   local_files_only=True, use_safetensors=True)
        except MemoryError:
            raise ModelLoad("Not enough memory to load the model: close other applications.") from None
        except (OSError, ValueError, KeyError, RuntimeError) as e:
            if isinstance(e, devices.OutOfMemory):
                raise
            raise ModelLoad(f"The model's {name} cannot be loaded ({type(e).__name__}: {e}). "
                            "Import the model's file again.") from e
        module.requires_grad_(False)
        module.eval()
        dtype = run_dtype(part, device)
        rests = name.startswith("text_encoder") and text_rests_off_device(info, device)
        loaded[name] = module.to(dtype=dtype) if rests else module.to(device=device, dtype=dtype)
        print(f"  {name}: {str(dtype).removeprefix('torch.')} "
              f"{'in memory, on ' + device.type + ' while it encodes' if rests else 'on ' + device.type}, "
              f"{time.perf_counter() - t0:.1f}s", flush=True)
    print(f"Model loaded in {time.perf_counter() - t_all:.1f}s: {model_dir}", flush=True)
    return Model(dir=model_dir, info=info, device=device, unet=loaded["unet"], vae=loaded["vae"],
                 text_encoder=loaded["text_encoder"], text_encoder_2=loaded.get("text_encoder_2"))
