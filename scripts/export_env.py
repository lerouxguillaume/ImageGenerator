"""
What an export needs before it traces anything: dependency and file checks,
the patches applied to the libraries, loading a checkpoint.
"""
from __future__ import annotations

import importlib
import os

import torch

import export_console  # noqa: F401  (console set up on import)
import shipped_configs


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


def assert_no_meta_tensors(module: torch.nn.Module, component_name: str) -> None:
    """Fail early if a loaded component still contains meta-device parameters."""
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


def _patch_hf_hub_symlink_fallback() -> None:
    """Add copy-fallback for Windows systems where os.symlink requires Developer Mode.

    Older huggingface_hub versions lack the shutil.copy2 fallback in _create_symlink
    for the new_blob=True path. On Windows without Developer Mode, os.symlink raises
    OSError: [WinError 1314] (privilege not held), crashing the SDXL config download.
    This patch adds the missing fallback so the cache degrades gracefully to file copies.
    """
    import shutil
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

    _symlink_with_copy_fallback._patched_copy_fallback = True
    _fd._create_symlink = _symlink_with_copy_fallback


def prepare_libraries_for_export(arch: str) -> None:
    """Apply all pre-export library patches for the given architecture.

    Replaces the scattered per-export-function patch calls with a single explicit
    preparation step. Each patch is idempotent so this is safe to call multiple times.
    """
    _patch_hf_hub_symlink_fallback()   # Windows: symlink → copy fallback in HF hub cache
    patch_clip_for_tracing()           # tracing-safe create_causal_mask
    if arch == "sdxl":
        patch_fp32_upcasts_for_tracing()  # eliminate fp32 upcasts in timestep embedding + FP32SiLU


def shipped_config_of(model_file: str) -> str | None:
    """The shipped config folder of a checkpoint's family, or None.

    The family is diffusers' own answer (the repo it would fetch), asked with
    the file's header in place of its weights. None for a family that is not
    shipped, and for a file diffusers cannot name from its header: the load then
    goes on as it did before the configs were shipped.
    """
    try:
        from diffusers.loaders.single_file_utils import fetch_diffusers_config
        checkpoint = shipped_configs.header_checkpoint(model_file)
        repo_id = fetch_diffusers_config(checkpoint)["pretrained_model_name_or_path"]
    except Exception as e:
        # diffusers' detection is not a public interface and the stand-in may
        # miss what a later version reads; the cache and the network still work.
        print(f"  Checkpoint family not read from its header ({type(e).__name__}: {e})",
              flush=True)
        return None
    return shipped_configs.folder_for(repo_id)


def base_config_of(model_file: str) -> tuple[str | None, bool]:
    """Where the description of a checkpoint's family is taken from: the
    shipped folder (and True), else the id of the Hugging Face repository
    diffusers names for it (and False: the local cache, or the network).
    (None, False) for a file diffusers cannot name from its header."""
    try:
        from diffusers.loaders.single_file_utils import fetch_diffusers_config
        checkpoint = shipped_configs.header_checkpoint(model_file)
        repo_id = fetch_diffusers_config(checkpoint)["pretrained_model_name_or_path"]
    except Exception as e:
        print(f"  Checkpoint family not read from its header ({type(e).__name__}: {e})",
              flush=True)
        return None, False
    shipped = shipped_configs.folder_for(repo_id)
    return (shipped, True) if shipped is not None else (repo_id, False)


def load_single_file_pipeline(pipeline_cls, model_file: str, *, torch_dtype,
                              low_cpu_mem_usage: bool = False):
    """Load a diffusers single-file checkpoint without meta tensor placeholders.

    low_cpu_mem_usage=False (the exports): diffusers builds the UNet and the VAE
    with real float32 weights before the checkpoint's go in, about 10 GB for an
    SDXL UNet whatever `torch_dtype` says. True (the training): they are built
    empty and filled straight in `torch_dtype`; the caller then checks that no
    placeholder is left (assert_no_meta_tensors).

    The base model's config (a small Hugging Face repo) is the copy shipped with
    the app when the checkpoint is of a family the app ships (shipped_configs):
    no network call. For another checkpoint it is taken from the local cache
    when it is there, and only fetched when it is not. diffusers otherwise asks
    huggingface.co for the repo's revision on every load, cached or not, and
    that request fails behind an HTTPS-intercepting antivirus or proxy
    (CERTIFICATE_VERIFY_FAILED, QA Dec 2026) or with no network at all.
    """
    def load(**extra):
        kwargs = {
            "torch_dtype": torch_dtype,
            "low_cpu_mem_usage": low_cpu_mem_usage,
            "device_map": None,
            **extra,
        }
        try:
            return pipeline_cls.from_single_file(model_file, **kwargs)
        except TypeError as e:
            # Older diffusers versions may not expose low_cpu_mem_usage/device_map on
            # this path. Retry without those knobs rather than hiding unrelated errors.
            msg = str(e)
            if "low_cpu_mem_usage" not in msg and "device_map" not in msg:
                raise
            return pipeline_cls.from_single_file(model_file, torch_dtype=torch_dtype, **extra)

    shipped = shipped_config_of(model_file)
    if shipped is not None:
        # Said here: diffusers builds a component whose file is missing from
        # its defaults, and the load then fails on something unrelated.
        if missing := shipped_configs.missing_files(shipped):
            raise RuntimeError(
                "The app's files are incomplete: "
                + ", ".join(os.path.join(shipped, m) for m in missing)
                + (" is" if len(missing) == 1 else " are")
                + " missing. Copy the app's folder again.")
        print(f"  Base model config: {os.path.basename(shipped)} (shipped with the app)",
              flush=True)
        return load(config=shipped, local_files_only=True)

    try:
        return load(local_files_only=True)
    except Exception as e:
        # Usually "config not in the cache" (first import of this architecture).
        # A checkpoint that cannot be loaded at all fails again below, with the
        # error that is then reported.
        print(f"  Base model config not usable from the local cache "
              f"({type(e).__name__}) - fetching it online", flush=True)
        return load()


def patch_clip_for_tracing() -> None:
    """Replace create_causal_mask with a tracing-safe implementation."""
    import transformers.models.clip.modeling_clip as _clip_mod

    def _safe_causal_mask(config, inputs_embeds,
                           attention_mask=None, past_key_values=None, **_):
        seq = inputs_embeds.shape[1]
        mask = torch.full((1, 1, seq, seq), float("-inf"),
                          dtype=inputs_embeds.dtype, device=inputs_embeds.device)
        return torch.triu(mask, diagonal=1)

    _clip_mod.create_causal_mask = _safe_causal_mask


class _NestedTextModel(torch.nn.Module):
    """A flattened CLIPTextModel put back under a `text_model` attribute."""
    def __init__(self, text_model: torch.nn.Module):
        super().__init__()
        self.text_model = text_model

    def forward(self, *args, **kwargs):
        return self.text_model(*args, **kwargs)


def with_text_model_names(text_encoder: torch.nn.Module) -> torch.nn.Module:
    """Give a CLIP text encoder the weight names every export has had.

    transformers 5.6 and later flattened CLIPTextModel: its weights are named
    `embeddings...` where they were `text_model.embeddings...`. The names end up
    in the exported graph and in the LoRA base-weights file, and the app matches
    a LoRA's `lora_te_text_model_...` keys against them. A flattened encoder is
    wrapped so its weights are again under `text_model.`; one that still has the
    nested module is returned as it is.
    """
    if "text_model" in text_encoder._modules:
        return text_encoder
    return _NestedTextModel(text_encoder)


def patch_fp32_upcasts_for_tracing() -> None:
    """Eliminate fp32-upcast patterns that produce Cast-to-float32 nodes in fp16 exports.

    Three sources in diffusers 0.37.x:

    1. get_timestep_embedding  — uses torch.arange(..., dtype=float32) and an
       explicit .float() call, so the whole sinusoidal embedding runs in fp32
       regardless of the input timestep dtype.  Fixed by replacing both with
       the input tensor's dtype.

    2. FP32SiLU — a nn.Module that does F.silu(x.float()).to(x.dtype), adding
       a redundant fp32 roundtrip in the timestep-embedding MLP.  Fixed by
       replacing its forward with a plain fp16-safe F.silu(x).

    Both patches are global monkey-patches applied before the pipeline is
    loaded, so they are in effect when the tracer runs.  They are safe for
    inference: the outputs are mathematically identical up to fp16 precision,
    which is the precision the model was already exported at.
    """
    import math as _math

    # ── 1. get_timestep_embedding ─────────────────────────────────────────────
    try:
        import diffusers.models.embeddings as _emb
        import torch.nn.functional as _F

        def _patched_gte(
            timesteps: torch.Tensor,
            embedding_dim: int,
            flip_sin_to_cos: bool = False,
            downscale_freq_shift: float = 1,
            scale: float = 1,
            max_period: int = 10000,
        ) -> torch.Tensor:
            assert len(timesteps.shape) == 1, "Timesteps should be a 1d-array"
            half_dim = embedding_dim // 2
            exponent = -_math.log(max_period) * torch.arange(
                start=0, end=half_dim,
                dtype=timesteps.dtype,   # was hard-coded float32
                device=timesteps.device,
            )
            exponent = exponent / (half_dim - downscale_freq_shift)
            emb = torch.exp(exponent)
            emb = timesteps[:, None] * emb[None, :]  # was timesteps[:, None].float()
            emb = scale * emb
            emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
            if flip_sin_to_cos:
                emb = torch.cat([emb[:, half_dim:], emb[:, :half_dim]], dim=-1)
            if embedding_dim % 2 == 1:
                emb = _F.pad(emb, (0, 1, 0, 0))
            return emb

        _emb.get_timestep_embedding = _patched_gte
        print("  Patched get_timestep_embedding to use input dtype")
    except (ImportError, AttributeError) as e:
        print(f"  Warning: could not patch get_timestep_embedding ({e})")

    # ── 2. FP32SiLU ───────────────────────────────────────────────────────────
    try:
        import torch.nn.functional as _F
        from diffusers.models.activations import FP32SiLU as _FP32SiLU

        def _fp16_silu_forward(self, inputs: torch.Tensor) -> torch.Tensor:
            return _F.silu(inputs)

        _FP32SiLU.forward = _fp16_silu_forward
        print("  Patched FP32SiLU to use input dtype")
    except (ImportError, AttributeError) as e:
        print(f"  Warning: could not patch FP32SiLU ({e})")


def disable_attention_upcasting(unet: torch.nn.Module) -> None:
    """Set upcast_attention=False and upcast_softmax=False on every Attention module.

    Many SDXL checkpoints ship with upcast_attention=True in their config,
    which makes every attention block cast query and key to float32 before the
    dot-product and cast back afterwards.  In a traced fp16 UNet this generates
    two Cast(fp16→float32) nodes and one Cast(float32→fp16) per attention
    operation.  Disabling the flags makes the entire attention path stay in
    fp16, consistent with the rest of the graph.
    """
    try:
        from diffusers.models.attention_processor import Attention as _Attn
    except ImportError:
        return

    count = 0
    for module in unet.modules():
        if isinstance(module, _Attn) and (module.upcast_attention or module.upcast_softmax):
            module.upcast_attention = False
            module.upcast_softmax = False
            count += 1
    if count:
        print(f"  Disabled upcast_attention/upcast_softmax on {count} Attention module(s)")
