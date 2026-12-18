"""
What reading a checkpoint needs before any weight is read: the packages and
the file checked, the family's description found, one patch of the hub library.

Shared with the scripts that still load a checkpoint themselves (the ControlNet
export and the training, through scripts/export_env.py). torch is imported by
the functions that need it only: the rules of the conversion are tested
without it.
"""
from __future__ import annotations

import importlib.util
import os
import shutil

from . import shipped_configs


def check_dependencies(required: list[str], optional: list[str] | None = None) -> None:
    """Verify required packages are importable; warn about missing optional ones."""
    missing = [pkg for pkg in required if importlib.util.find_spec(pkg) is None]
    if missing:
        pip_names = " ".join(missing)
        raise ImportError(
            f"Missing required package(s): {', '.join(missing)}\n"
            f"Install with:  pip install {pip_names}"
        )
    for pkg in (optional or []):
        if importlib.util.find_spec(pkg) is None:
            print(f"  Optional package '{pkg}' not installed; some features will be skipped")


def check_model_file(path: str) -> None:
    """Verify the source checkpoint exists and looks reasonable."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model file not found: {path}\n"
            f"Pass the full path to a .safetensors or .ckpt checkpoint."
        )
    size_gb = os.path.getsize(path) / 1e9
    ext = os.path.splitext(path)[1].lower()
    if ext not in (".safetensors", ".ckpt", ".pt"):
        print(f"  Warning: unexpected file extension '{ext}'")
    print(f"  Source: {path}  ({size_gb:.1f} GB)")


def assert_no_meta_tensors(module, component_name: str) -> None:
    """Fail early if a loaded component (a torch module) still contains
    meta-device parameters."""
    meta_names = [
        name for name, param in module.named_parameters(recurse=True)
        if getattr(param, "is_meta", False)
    ]
    if meta_names:
        sample = ", ".join(meta_names[:5])
        if len(meta_names) > 5:
            sample += ", ..."
        raise RuntimeError(
            f"{component_name} has {len(meta_names)} meta tensor parameter(s): {sample}. "
            "The checkpoint loader did not materialize real weights."
        )


def patch_hf_hub_symlink_fallback() -> None:
    """Add copy-fallback for Windows systems where os.symlink requires Developer Mode.

    Older huggingface_hub versions lack the shutil.copy2 fallback in _create_symlink
    for the new_blob=True path. On Windows without Developer Mode, os.symlink raises
    OSError: [WinError 1314] (privilege not held), crashing the SDXL config download.
    This patch adds the missing fallback so the cache degrades gracefully to file copies.
    """
    try:
        import huggingface_hub.file_download as _fd
    except ImportError:
        return

    original = getattr(_fd, "_create_symlink", None)
    if original is None or getattr(original, "_patched_copy_fallback", False):
        return

    def _symlink_with_copy_fallback(src, dst, new_blob=False):
        try:
            original(src, dst, new_blob=new_blob)
        except OSError:
            if new_blob and os.path.isfile(src):
                shutil.copy2(src, dst)
            else:
                raise

    _symlink_with_copy_fallback._patched_copy_fallback = True  # type: ignore[attr-defined]
    _fd._create_symlink = _symlink_with_copy_fallback  # type: ignore[attr-defined]


def base_config_of(model_file: str) -> tuple[str | None, bool]:
    """Where the description of a checkpoint's family is taken from: the
    shipped folder (and True), else the id of the Hugging Face repository
    diffusers names for it (and False: the local cache, or the network).
    (None, False) for a file diffusers cannot name from its header.

    The family is diffusers' own answer (the repository it would fetch), asked
    with the file's header in place of its weights."""
    try:
        from diffusers.loaders.single_file_utils import fetch_diffusers_config
        checkpoint = shipped_configs.header_checkpoint(model_file)
        repo_id = fetch_diffusers_config(checkpoint)["pretrained_model_name_or_path"]
    except Exception as e:
        # diffusers' detection is not a public interface and the stand-in may
        # miss what a later version reads; the cache and the network still work.
        print(f"  Checkpoint family not read from its header ({type(e).__name__}: {e})",
              flush=True)
        return None, False
    shipped = shipped_configs.folder_for(repo_id)
    return (shipped, True) if shipped is not None else (repo_id, False)
