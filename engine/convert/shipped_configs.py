"""
The model descriptions shipped with the app (engine/convert/hf_configs/).

A .safetensors checkpoint holds weights only. To rebuild the model, diffusers
also needs its description (layer sizes, the scheduler's settings, the
tokenizer's files), which it takes from the family's reference repository on
huggingface.co. The repositories of the families the app imports are copied
here, without their weights, so that such an import makes no network call: a
first import used to fail with no network or behind an antivirus that scans
HTTPS (QA pass 14).

One folder per repository, named OWNER--NAME, in the repository's own layout.
The copies were taken with diffusers 0.43.0; an upgrade of diffusers checks
them (docs/import.md).

No torch and no diffusers here: the tests import this module without them.
"""
from __future__ import annotations

import json
import os
import struct
from types import SimpleNamespace

CONFIGS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hf_configs")

# A header larger than this is not a model's (the app's own reader has the same
# kind of bound); the file is then left to diffusers, which says what is wrong.
_MAX_HEADER_BYTES = 100 * 1024 * 1024


def folder_for(repo_id: str, configs_dir: str = CONFIGS_DIR) -> str | None:
    """The shipped folder of a Hugging Face repository id, or None when it is not shipped."""
    if not repo_id or repo_id.count("/") != 1:
        return None
    path = os.path.join(configs_dir, repo_id.replace("/", "--"))
    return path if os.path.isdir(path) else None


def _file_of(class_name: str) -> str:
    """The file a component of that class is described by, in its folder."""
    if class_name.endswith("Tokenizer"):
        return "vocab.json"
    if class_name.endswith("Scheduler"):
        return "scheduler_config.json"
    if class_name.endswith(("ImageProcessor", "FeatureExtractor")):
        return "preprocessor_config.json"
    return "config.json"


def missing_files(folder: str) -> list[str]:
    """The files a shipped folder should hold and does not, as paths inside it.

    A copy of the app that lost some of them (a deploy once dropped every
    config.json, QA pass 35) made diffusers build each component from its
    defaults, and the import failed on a shape or "not a valid CLIP model".
    A pipeline's folder: the file of each component model_index.json names
    (not the safety checker, which is not shipped). Another folder is a single
    model's (a ControlNet): its config.json.
    """
    index_path = os.path.join(folder, "model_index.json")
    if not os.path.isfile(index_path):
        return [] if os.path.isfile(os.path.join(folder, "config.json")) else ["config.json"]
    with open(index_path, encoding="utf-8") as f:
        index = json.load(f)
    missing = []
    for name, value in sorted(index.items()):
        if name.startswith("_") or name == "safety_checker":
            continue
        if not isinstance(value, list) or len(value) != 2 or not isinstance(value[1], str):
            continue
        wanted = os.path.join(name, _file_of(value[1]))
        if not os.path.isfile(os.path.join(folder, wanted)):
            missing.append(wanted)
    return missing


def header_checkpoint(model_file: str) -> dict:
    """A stand-in for a loaded checkpoint: each tensor's name, with its shape only.

    diffusers recognises a checkpoint's family from the names and the shapes of
    a few tensors (infer_diffusers_model_type). Both are in the header of a
    safetensors file, so the family is known without reading the weights, which
    the real load then reads once.
    """
    with open(model_file, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError("not a safetensors file (no header)")
        (size,) = struct.unpack("<Q", raw)
        if size > _MAX_HEADER_BYTES:
            raise ValueError("not a safetensors file (header too large)")
        header = json.loads(f.read(size).decode("utf-8"))
    return {
        name: SimpleNamespace(shape=tuple(entry["shape"]))
        for name, entry in header.items()
        if name != "__metadata__"
    }
