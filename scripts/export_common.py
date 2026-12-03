"""
Shared utilities for ONNX model export (SD 1.5 and SDXL).
"""
from __future__ import annotations

import gc
import importlib
import json
import os
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")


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
    patch_clip_text_model_compat()     # transformers version compat for CLIPTextModel
    patch_clip_for_tracing()           # tracing-safe create_causal_mask
    if arch == "sdxl":
        patch_fp32_upcasts_for_tracing()  # eliminate fp32 upcasts in timestep embedding + FP32SiLU


def load_single_file_pipeline(pipeline_cls, model_file: str, *, torch_dtype):
    """Load a diffusers single-file checkpoint without meta tensor placeholders.

    The base model's config (a small Hugging Face repo) is taken from the local
    cache when it is there, and only fetched when it is not. diffusers otherwise
    asks huggingface.co for the repo's revision on every load, cached or not, and
    that request fails behind an HTTPS-intercepting antivirus or proxy
    (CERTIFICATE_VERIFY_FAILED, QA Dec 2026) or with no network at all.
    """
    def load(**extra):
        kwargs = {
            "torch_dtype": torch_dtype,
            "low_cpu_mem_usage": False,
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

    try:
        return load(local_files_only=True)
    except Exception as e:
        # Usually "config not in the cache" (first import of this architecture).
        # A checkpoint that cannot be loaded at all fails again below, with the
        # error that is then reported.
        print(f"  Base model config not usable from the local cache "
              f"({type(e).__name__}) - fetching it online", flush=True)
        return load()


@contextmanager
def export_step(name: str):
    """Times a named export step and re-raises exceptions with context."""
    # flush so the C++ parent's step/ETA tracking updates in real time rather
    # than receiving all "[N/M ...]" lines in one buffered burst at the end.
    print(f"\n[{name}]", flush=True)
    t0 = time.time()
    try:
        yield
        print(f"  Done in {time.time() - t0:.1f}s", flush=True)
    except MemoryError as e:
        raise MemoryError(
            f"Step '{name}' ran out of memory.\n"
            f"Close other applications or try exporting on a machine with more RAM."
        ) from e
    except torch.cuda.OutOfMemoryError as e:
        raise RuntimeError(
            f"Step '{name}' ran out of GPU memory.\n"
            f"Try CPU-only export or reduce batch size."
        ) from e
    except Exception as e:
        raise RuntimeError(f"Step '{name}' failed: {e}") from e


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


def patch_clip_text_model_compat() -> None:
    """Restore the CLIPTextModel.text_model alias expected by diffusers loaders.

    Some transformers builds expose CLIPTextModel as the text model directly
    rather than as a wrapper with a nested .text_model module. diffusers'
    single-file loader still probes .text_model while constructing SD1.x
    checkpoints, so provide a compatibility property that returns the nested
    module when present and the instance itself otherwise.
    """
    try:
        import transformers.models.clip.modeling_clip as _clip_mod
    except ImportError:
        return

    def _text_model(self):
        return self._modules.get("text_model", self)

    for cls_name in ("CLIPTextModel", "CLIPTextModelWithProjection"):
        cls = getattr(_clip_mod, cls_name, None)
        if cls is None:
            continue
        current = getattr(cls, "text_model", None)
        if not isinstance(current, property):
            cls.text_model = property(_text_model)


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


@dataclass(frozen=True)
class ExportComponentSpec:
    step_name: str
    component_name: str
    filename: str
    model: torch.nn.Module
    dummy_inputs: Any
    input_names: list[str]
    output_names: list[str]
    dynamic_axes: dict[str, dict[int, str]] | None = None
    do_constant_folding: bool = False
    exporter: str = "legacy"
    fix_fp32_constants: bool = False
    fix_attention_sqrt_cast: bool = False
    fix_resize_fp16: bool = False
    convert_to_fp16: bool = False      # model traced in fp32; graph converted to fp16 after export
    simplify: bool = False
    export_lora_weights: bool = False  # if True, saves <stem>_weights.safetensors
    skip_if_complete: bool = False     # skip export if all output files already exist
    validate: bool = False             # run ORT forward pass after export to catch runtime errors
    release_after: tuple[Any, ...] = ()


@dataclass(frozen=True)
class ExportedComponent:
    component_name: str
    filename: str
    export_lora_weights: bool = False


def exported_component(spec: ExportComponentSpec) -> ExportedComponent:
    return ExportedComponent(
        component_name=spec.component_name,
        filename=spec.filename,
        export_lora_weights=spec.export_lora_weights,
    )


class ExportPolicy:
    """Shared export policy surface with model-specific overrides."""

    model_type = "base"

    def unet_dynamic_axes(self) -> dict[str, dict[int, str]]:
        raise NotImplementedError

    def vae_dynamic_axes(self) -> dict[str, dict[int, str]] | None:
        raise NotImplementedError

    def vae_encoder_dynamic_axes(self) -> dict[str, dict[int, str]] | None:
        # Encoders are static by default — img2img only ever encodes at native
        # resolution. Overridden where pixel-mode hires needs to re-encode an
        # upscaled image (see SD15).
        return None

    def unet_exporter(self) -> str:
        return "legacy"

    def vae_exporter(self) -> str:
        return "legacy"

    def vae_encoder_exporter(self) -> str:
        # VAE encoders are always static-shape, so by default they use whatever
        # the decoder uses. Overridden where the decoder needs the legacy tracer
        # (for dynamic axes) but the static encoder should not pay its cost.
        return self.vae_exporter()

    def should_fix_fp32_constants(self, component_name: str) -> bool:
        return False

    def should_fix_attention_sqrt_cast(self, component_name: str) -> bool:
        return False

    def should_fix_resize_fp16(self, component_name: str) -> bool:
        return False


class SD15ExportPolicy(ExportPolicy):
    model_type = "sd15"

    def unet_dynamic_axes(self) -> dict[str, dict[int, str]]:
        return {
            "latent": {0: "batch", 2: "height", 3: "width"},
            "timestep": {0: "batch"},
            "encoder_hidden_states": {0: "batch"},
            "latent_out": {0: "batch", 2: "height", 3: "width"},
        }

    def vae_dynamic_axes(self) -> dict[str, dict[int, str]]:
        # Dynamic H/W so the VAE decoder can decode latents at arbitrary
        # /8-aligned resolutions — required by the hires/second-pass feature,
        # which upscales the base latent and re-decodes it larger than 64×64.
        # Mirrors unet_dynamic_axes(): the decoder input is a latent
        # {0:batch, 2:height, 3:width}; the output image scales 8× spatially.
        #
        # A dynamic-H/W legacy-tracer export no longer hangs (an old torch bug;
        # re-tested clean on torch 2.11.0, 2026-07). Dynamo cannot express spatial
        # axes (batch-only), so this must go via the legacy tracer (see vae_exporter).
        return {
            "latent": {0: "batch", 2: "height", 3: "width"},
            "image":  {0: "batch", 2: "height", 3: "width"},
        }

    def vae_exporter(self) -> str:
        # Decoder only: dynamo cannot express spatial (H/W) dynamic axes, so the
        # dynamic decoder must use the legacy tracer. The legacy tracer runs the
        # model forward eagerly, and fp16 Conv2d on CPU has no fast kernel
        # (~1000x slower than fp32), so the decoder is traced at a tiny 8x8 latent
        # (see export_onnx_models.py) — the dynamic graph is identical, only the
        # forward is ~64x cheaper. consolidate_external_data() folds the sidecars
        # afterward so runtime still gets a single .onnx.data file.
        return "legacy"

    def vae_encoder_dynamic_axes(self) -> dict[str, dict[int, str]]:
        # Dynamic H/W so the encoder can re-encode the UPSCALED image in
        # pixel-mode hires (decode base → bicubic upscale RGB → re-encode larger
        # than 512). Without this the encoder is static 512 and pixel-mode hires
        # fails with an input-shape error. Mirrors the decoder: input image
        # {0:batch,2:H,3:W}, output moments {0:batch,2:H/8,3:W/8} (still dynamic).
        return {
            "image":   {0: "batch", 2: "height", 3: "width"},
            "moments": {0: "batch", 2: "height", 3: "width"},
        }

    def vae_encoder_exporter(self) -> str:
        # Dynamic spatial axes (pixel-mode hires) → legacy tracer, same as the
        # decoder (dynamo cannot express H/W dynamic axes). Traced at a tiny dummy
        # image (see export_onnx_models.py) so the eager fp16 CPU conv forward
        # stays cheap — the dynamic graph is trace-size-independent.
        return "legacy"

    def should_fix_resize_fp16(self, component_name: str) -> bool:
        return component_name in {"unet", "vae_decoder", "vae_encoder"}


class SDXLExportPolicy(ExportPolicy):
    model_type = "sdxl"

    def __init__(self, dynamic_spatial: bool = False) -> None:
        # dynamic_spatial=True exports the UNet + VAE decoder with dynamic H/W
        # axes so a hires / second pass can denoise and decode a latent LARGER
        # than the native 128×128 (1024 px). This is the SDXL analogue of the
        # SD1.5 hires support.
        #
        # dynamic_spatial=True is the default for BOTH entry points: the in-app
        # import passes it explicitly, and the standalone CLI now defaults to it
        # (pass --static to opt out). It enables hires, produces identical output at
        # native 1024, and is far faster to export than the static path (the
        # UNet/decoder trace at a tiny latent). The static arm (dynamic_spatial=
        # False, CLI --static) is the byte-for-byte legacy export, kept as the
        # proven escape hatch if the legacy-tracer dynamic path ever regresses.
        #
        # The UNet, VAE DECODER *and* VAE ENCODER change. The dynamic encoder
        # enables PIXEL-mode hires (decode base → bicubic RGB upscale → re-encode
        # larger than 1024), matching SD1.5; without it SDXL silently degraded to
        # off-manifold latent upscale. time_ids / text_embeds are not spatially
        # tied, so they need no axis changes.
        self.dynamic_spatial = dynamic_spatial

    def unet_dynamic_axes(self) -> dict[str, dict[int, str]]:
        latent_axes = (
            {0: "batch", 2: "height", 3: "width"}
            if self.dynamic_spatial
            else {0: "batch"}
        )
        return {
            "latent": dict(latent_axes),
            "timestep": {0: "batch"},
            "encoder_hidden_states": {0: "batch"},
            "text_embeds": {0: "batch"},
            "time_ids": {0: "batch"},
            "latent_out": dict(latent_axes),
        }

    def vae_dynamic_axes(self) -> dict[str, dict[int, str]] | None:
        if not self.dynamic_spatial:
            return None
        # Mirror SD15: dynamic H/W so the decoder accepts a larger-than-native
        # latent. Dynamo cannot express spatial axes, so this forces the legacy
        # tracer (see vae_exporter); the decoder is traced at a tiny latent to
        # keep the eager fp16-CPU conv forward cheap (see the export script).
        return {
            "latent": {0: "batch", 2: "height", 3: "width"},
            "image":  {0: "batch", 2: "height", 3: "width"},
        }

    def vae_exporter(self) -> str:
        # Static default: dynamo (fast, batch-only, current proven path).
        # Dynamic-spatial decoder: legacy tracer — dynamo can only express
        # batch-dynamic shapes, so H/W axes require the legacy path (same finding
        # as SD1.5's dynamic VAE decoder).
        return "legacy" if self.dynamic_spatial else "dynamo"

    def vae_encoder_dynamic_axes(self) -> dict[str, dict[int, str]] | None:
        # Static default (dynamo, batch-only) → None: img2img only ever encodes at
        # native 1024. In dynamic-spatial mode the encoder gains dynamic H/W so
        # PIXEL-mode hires can re-encode the UPSCALED image (decode base → bicubic
        # RGB upscale → re-encode LARGER than 1024). Without this the encoder is
        # static 1024 and pixel-mode hires fails with an input-shape error, so the
        # runtime falls back to (blurry, off-manifold) latent upscale. Mirrors the
        # SD15 encoder and the SDXL decoder: image {0:batch,2:H,3:W}, moments
        # {0:batch,2:H/8,3:W/8} (still dynamic).
        if not self.dynamic_spatial:
            return None
        return {
            "image":   {0: "batch", 2: "height", 3: "width"},
            "moments": {0: "batch", 2: "height", 3: "width"},
        }

    def vae_encoder_exporter(self) -> str:
        # Static default: dynamo — fast, batch-only, the proven path; the encoder
        # only ever sees native 1024. Dynamic-spatial: legacy tracer, because
        # dynamo cannot express H/W dynamic axes (same finding as the decoder). The
        # export script traces it at a tiny 64×64 image so the eager fp16-CPU conv
        # forward stays cheap — the dynamic graph is trace-size-independent, so the
        # ~1000×-slower full-res forward that motivated keeping it static is avoided.
        return "legacy" if self.dynamic_spatial else "dynamo"

    def should_fix_fp32_constants(self, component_name: str) -> bool:
        if self.dynamic_spatial and component_name in {"vae_decoder", "vae_encoder"}:
            # The dynamic (legacy-traced) fp16 VAE decoder AND encoder must NOT run
            # this pass. It is the same code path SD1.5 uses, and SD1.5 deliberately
            # skips fix_fp32_constants for BOTH its VAE decoder and encoder. Running
            # it here blindly converts an fp32 initializer that feeds an otherwise-
            # fp32 `Div` (GroupNorm variance) to fp16, leaving the Div with one fp16
            # and one fp32 operand — ORT then rejects the graph at load with
            #   "Type Error: (T) of Optype (Div) bound to different types
            #    (tensor(float16) and tensor(float))".
            # This was verified on the decoder; the encoder shares the same
            # GroupNorm/ResNet Div pattern, and the SD15 dynamic encoder proves the
            # skip is correct. The fp16 Resize fix (should_fix_resize_fp16) still
            # runs — the one the dynamic graphs actually need. The STATIC dynamo
            # decoder/encoder keep the pass (their fp32-contamination fixes stand).
            return False
        return component_name in {"unet", "vae_decoder", "vae_encoder"}

    def should_fix_attention_sqrt_cast(self, component_name: str) -> bool:
        return component_name == "unet"

    def should_fix_resize_fp16(self, component_name: str) -> bool:
        return True  # VAE decoder also has fp16 Resize nodes at runtime


def _normalize_dummy_inputs(dummy_inputs: Any) -> tuple[Any, ...]:
    if isinstance(dummy_inputs, tuple):
        return dummy_inputs
    return (dummy_inputs,)


def _supports_batch_only_dynamic_shapes(
    input_names: list[str],
    dynamic_axes: dict[str, dict[int, str]] | None,
) -> bool:
    if not dynamic_axes or not hasattr(torch, "export"):
        return False
    for input_name in input_names:
        axes = dynamic_axes.get(input_name, {})
        if any(axis != 0 for axis in axes):
            return False
    return True


def _build_dynamic_shapes(
    input_names: list[str],
    dynamic_axes: dict[str, dict[int, str]] | None,
) -> dict[str, dict[int, Any]] | None:
    if not _supports_batch_only_dynamic_shapes(input_names, dynamic_axes):
        return None
    batch_dim = torch.export.Dim("batch")
    dynamic_shapes: dict[str, dict[int, Any]] = {}
    for input_name in input_names:
        axes = dynamic_axes.get(input_name, {}) if dynamic_axes else {}
        if axes:
            dynamic_shapes[input_name] = {0: batch_dim}
    return dynamic_shapes or None


def _legacy_export(
    model: torch.nn.Module,
    dummy_inputs: tuple[Any, ...],
    path: str,
    *,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict[str, dict[int, str]] | None,
    do_constant_folding: bool,
) -> None:
    # The legacy tracer path preserves the initializer layout and names the LoRA
    # patcher expects for SD 1.5 and SDXL shared components.
    torch.onnx.export(
        model,
        dummy_inputs,
        path,
        opset_version=18,
        dynamo=False,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes or {},
        do_constant_folding=do_constant_folding,
        keep_initializers_as_inputs=True,
        export_params=True,
    )


def _dynamo_export(
    model: torch.nn.Module,
    dummy_inputs: tuple[Any, ...],
    path: str,
    *,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict[str, dict[int, str]] | None,
    do_constant_folding: bool,
) -> None:
    export_kwargs = {
        "opset_version": 18,
        "dynamo": True,
        "input_names": input_names,
        "output_names": output_names,
        "export_params": True,
        "do_constant_folding": do_constant_folding,
        "external_data": True,
    }
    dynamic_shapes = _build_dynamic_shapes(input_names, dynamic_axes)
    if dynamic_shapes is not None:
        export_kwargs["dynamic_shapes"] = dynamic_shapes

    try:
        torch.onnx.export(
            model,
            dummy_inputs,
            path,
            **export_kwargs,
        )
    except TypeError:
        export_kwargs.pop("do_constant_folding", None)
        torch.onnx.export(
            model,
            dummy_inputs,
            path,
            **export_kwargs,
        )


def onnx_export(
    model: torch.nn.Module,
    dummy_inputs: Any,
    path: str,
    *,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict[str, dict[int, str]] | None = None,
    do_constant_folding: bool = False,
    exporter: str = "legacy",
) -> None:
    """Project-wide ONNX export wrapper with selective modern-export support."""
    name = os.path.basename(path)
    dummy_inputs = _normalize_dummy_inputs(dummy_inputs)
    print(f"  Exporting {name} ...")

    if exporter not in {"legacy", "dynamo"}:
        raise ValueError(f"Unknown exporter '{exporter}'")

    if exporter == "dynamo":
        can_use_dynamo = dynamic_axes is None or _supports_batch_only_dynamic_shapes(
            input_names,
            dynamic_axes,
        )
        if not can_use_dynamo:
            raise ValueError(
                "Dynamo exporter only supports fully static graphs or batch-only dynamic axes "
                "in this project"
            )
        # No silent fallback: a dynamo failure propagates (the caller asked for
        # dynamo explicitly). Falling back to the legacy tracer here would mask a
        # real export problem — banned in this codebase.
        _dynamo_export(
            model,
            dummy_inputs,
            path,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            do_constant_folding=do_constant_folding,
        )
        size_mb = os.path.getsize(path) / 1e6
        print(f"  Saved {name}  ({size_mb:.0f} MB) via dynamo exporter")
        return

    _legacy_export(
        model,
        dummy_inputs,
        path,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        do_constant_folding=do_constant_folding,
    )
    size_mb = os.path.getsize(path) / 1e6
    print(f"  Saved {name}  ({size_mb:.0f} MB)")


def _convert_tensor_proto_fp16(tensor_proto) -> bool:
    import numpy as np
    from onnx import TensorProto, numpy_helper

    if tensor_proto.data_type != TensorProto.FLOAT:
        return False
    if tensor_proto.data_location == TensorProto.EXTERNAL:
        return False
    array = numpy_helper.to_array(tensor_proto).astype(np.float16)
    tensor_proto.CopyFrom(numpy_helper.from_array(array, tensor_proto.name))
    return True


def _fix_fp32_constants_inplace(model: Any) -> int:
    """Convert embedded fp32 constants to fp16 in-place. Returns number of changes.

    Handles three Constant node forms: attr.t (TensorProto), value_float (scalar
    attr.f), and value_floats (list attr.floats). Scalar/list forms are rebuilt as
    fp16 TensorProto "value" attributes since their proto field type differs.
    """
    import numpy as np
    import onnx
    from onnx import AttributeProto, numpy_helper

    changed = 0
    for initializer in model.graph.initializer:
        if _convert_tensor_proto_fp16(initializer):
            changed += 1

    for node in model.graph.node:
        if node.op_type != "Constant":
            continue
        replacements: dict[int, Any] = {}
        for i, attr in enumerate(node.attribute):
            if attr.HasField("t"):
                if _convert_tensor_proto_fp16(attr.t):
                    changed += 1
            elif attr.type == AttributeProto.FLOAT:
                tp = numpy_helper.from_array(np.array(attr.f, dtype=np.float16))
                replacements[i] = onnx.helper.make_attribute("value", tp)
                changed += 1
            elif attr.type == AttributeProto.FLOATS:
                arr = np.array(list(attr.floats), dtype=np.float16)
                tp = numpy_helper.from_array(arr)
                replacements[i] = onnx.helper.make_attribute("value", tp)
                changed += 1
        if replacements:
            new_attrs = [replacements.get(i, attr) for i, attr in enumerate(node.attribute)]
            del node.attribute[:]
            node.attribute.extend(new_attrs)

    return changed


def _fix_attention_sqrt_cast_inplace(model: Any, out_to_node: dict) -> int:
    """Rewrite Cast(Sqrt→float32) to Cast(Sqrt→float16) in-place. Returns change count.

    Targets only Cast nodes whose direct input is a Sqrt output — the attention
    scale pattern `sqrt(head_dim).to(float32)` in diffusers. Never rewrites Resize
    scale paths (those use Constant values, not Sqrt outputs).
    """
    from onnx import TensorProto

    changed = 0
    for node in model.graph.node:
        if node.op_type != "Cast" or not node.input:
            continue
        parent = out_to_node.get(node.input[0])
        if parent is None or parent.op_type != "Sqrt":
            continue
        for attr in node.attribute:
            if attr.name == "to" and attr.i == TensorProto.FLOAT:
                attr.i = TensorProto.FLOAT16
                changed += 1
    return changed


def _fix_resize_fp16_inplace(model: Any, out_to_node: dict) -> tuple[int, int]:
    """Wrap fp16 Resize inputs with Cast(fp16→fp32/fp32→fp16) pairs in-place.

    ORT rejects fp16 for Resize data (input[0]) and scales (input[2]). Returns
    (data_patches, scales_patches). Already-cast-fp32 inputs are skipped so this
    is safe to call multiple times.
    """
    from onnx import TensorProto, helper

    def _already_cast_fp32(name: str) -> bool:
        prod = out_to_node.get(name)
        if prod is None or prod.op_type != "Cast":
            return False
        return any(a.name == "to" and a.i == TensorProto.FLOAT for a in prod.attribute)

    data_to_patch = [
        n for n in model.graph.node
        if n.op_type == "Resize" and n.input and not _already_cast_fp32(n.input[0])
    ]
    scales_to_patch = [
        n for n in model.graph.node
        if n.op_type == "Resize"
        and len(n.input) > 2 and n.input[2]
        and not _already_cast_fp32(n.input[2])
    ]

    if not data_to_patch and not scales_to_patch:
        return 0, 0

    data_ids   = {id(n) for n in data_to_patch}
    scales_ids = {id(n) for n in scales_to_patch}
    final_nodes = []
    data_counter = scales_counter = 0

    for node in model.graph.node:
        need_data   = id(node) in data_ids
        need_scales = id(node) in scales_ids

        if not need_data and not need_scales:
            final_nodes.append(node)
            continue

        if need_data:
            data_in  = node.input[0]
            data_out = node.output[0]
            fp32_in  = data_in  + f"_resize{data_counter}_f32"
            fp32_out = data_out + f"_resize{data_counter}_f32"
            data_counter += 1
            final_nodes.append(helper.make_node(
                "Cast", inputs=[data_in], outputs=[fp32_in],
                to=TensorProto.FLOAT, name=node.name + "/cast_in",
            ))
            node.input[0]  = fp32_in
            node.output[0] = fp32_out

        if need_scales:
            scales_in  = node.input[2]
            scales_f32 = scales_in + f"_scales{scales_counter}_f32"
            scales_counter += 1
            final_nodes.append(helper.make_node(
                "Cast", inputs=[scales_in], outputs=[scales_f32],
                to=TensorProto.FLOAT, name=node.name + "/cast_scales",
            ))
            node.input[2] = scales_f32

        final_nodes.append(node)

        if need_data:
            final_nodes.append(helper.make_node(
                "Cast", inputs=[fp32_out], outputs=[data_out],
                to=TensorProto.FLOAT16, name=node.name + "/cast_out",
            ))

    del model.graph.node[:]
    model.graph.node.extend(final_nodes)

    return len(data_to_patch), len(scales_to_patch)


def convert_graph_to_fp16(path: str) -> None:
    """Convert an fp32 export (<name>.onnx + <name>.onnx.data) to fp16 in place.

    Used for the SD 1.5 UNet, which is traced in fp32 and converted afterwards:
    the UNet traced in half precision gave hazy, formless or all-NaN images on
    some checkpoints (dreamshaper_8, anything-v5, toonyou_beta6), while the same
    weights traced in fp32 and converted here match the fp32 images at fp16 speed
    (Dec 2026). The fp32 trace is also about 15 times faster on the CPU.

    Graph inputs and outputs become fp16 (the runtime reads the dtype from the
    graph). Resize stays in fp32 between Casts (the converter's default block
    list), so fix_resize_fp16 must not be applied on top. Initializer names are
    unchanged. No forward pass is run: numpy casts only; the weights are held in
    memory once (about 5.5 GB peak for the SD 1.5 UNet).
    """
    import onnx
    from onnx import TensorProto
    from onnx.external_data_helper import load_external_data_for_model
    from onnxconverter_common import float16

    t0 = time.time()
    base_dir = os.path.dirname(os.path.abspath(path))
    data_location = os.path.basename(path) + ".data"

    # Shape inference on disk (the weights stay external) so value_info is
    # complete: the converter needs it to place the Casts around blocked ops.
    inferred = path + ".inferred.tmp"
    try:
        onnx.shape_inference.infer_shapes_path(path, inferred)
        model = onnx.load_model(inferred, load_external_data=False)
    finally:
        if os.path.exists(inferred):
            os.remove(inferred)
    load_external_data_for_model(model, base_dir)

    # The converter retypes every float value_info but leaves the graph's own
    # Cast(to=FLOAT) nodes alone, which ONNX Runtime then rejects at load.
    # Retarget them first; a blocked op fed by one gets a Cast back to float.
    recast = 0
    for node in model.graph.node:
        if node.op_type != "Cast":
            continue
        for attr in node.attribute:
            if attr.name == "to" and attr.i == TensorProto.FLOAT:
                attr.i = TensorProto.FLOAT16
                recast += 1

    model = float16.convert_float_to_float16(
        model,
        keep_io_types=False,
        disable_shape_infer=True,   # done above; in memory it fails beyond 2 GB
        check_fp16_ready=False,     # it sees the retargeted Casts and refuses otherwise
    )

    # save_model() appends to an existing external-data file: drop the fp32 one.
    os.remove(os.path.join(base_dir, data_location))
    onnx.save_model(
        model, path,
        save_as_external_data=True,
        location=data_location,
        all_tensors_to_one_file=True,
        convert_attribute=False,
    )
    print(f"  Converted {os.path.basename(path)} to fp16 "
          f"({recast} Cast node(s) retargeted, {time.time() - t0:.0f}s)")


def fix_fp16_graph(
    path: str,
    *,
    fix_constants: bool = False,
    fix_attention_sqrt_cast: bool = False,
    fix_resize: bool = False,
) -> None:
    """Apply fp16-compatibility fixes to an ONNX graph in a single load/save cycle.

    Replaces the former three-pass approach (fix_fp32_constants,
    fix_attention_sqrt_cast_fp32, fix_resize_fp16_input) so the .onnx proto is
    loaded and written only once regardless of how many fixes are enabled.
    The .onnx.data weight sidecar is never read or modified.
    """
    if not fix_constants and not fix_attention_sqrt_cast and not fix_resize:
        return

    import onnx
    model = onnx.load_model(path, load_external_data=False)
    any_changed = False

    if fix_constants:
        n = _fix_fp32_constants_inplace(model)
        if n:
            print(f"  Fixed {n} embedded fp32 constant(s)")
            any_changed = True

    if fix_attention_sqrt_cast or fix_resize:
        out_to_node: dict[str, Any] = {}
        for node in model.graph.node:
            for out in node.output:
                out_to_node[out] = node

    if fix_attention_sqrt_cast:
        n = _fix_attention_sqrt_cast_inplace(model, out_to_node)
        if n:
            print(f"  Fixed {n} Cast(Sqrt->float32) -> Cast(Sqrt->float16)")
            any_changed = True

    if fix_resize:
        data_n, scales_n = _fix_resize_fp16_inplace(model, out_to_node)
        if data_n:
            print(f"  Wrapped {data_n} Resize data input(s) with Cast(fp16<->fp32) pairs")
        if scales_n:
            print(f"  Wrapped {scales_n} Resize scales input(s) with Cast(fp16->fp32)")
        if data_n or scales_n:
            any_changed = True

    if not any_changed:
        return

    data_location = os.path.basename(path) + ".data"
    onnx.save_model(
        model, path,
        save_as_external_data=True,
        location=data_location,
        all_tensors_to_one_file=True,
        convert_attribute=False,
    )


# Marker written next to a component (<name>.onnx.complete) once its export has
# passed every step. Resume trusts a component only when the marker is there:
# file sizes alone also accept a component killed between the raw export and
# the graph fixes / verification.
COMPLETE_SUFFIX = ".complete"


def cleanup_stale_component_files(path: str, *, fresh_export: bool = False) -> None:
    """Remove legacy per-tensor sidecars left by previous exports for one component.

    fresh_export=True also removes the component's completion marker.

    fresh_export=True (before re-exporting the component) also removes the
    previous <name>.onnx.data. onnx.save_model() APPENDS to an existing
    external-data file, so a stale one made every re-import of a model grow the
    file by one full copy of the weights.
    """
    directory = os.path.dirname(path)
    basename = os.path.basename(path)
    stem, _ = os.path.splitext(basename)
    keep = ({basename} if fresh_export
            else {basename, f"{basename}.data", f"{basename}{COMPLETE_SUFFIX}"})
    prefix = f"{stem}."

    removed = 0
    for entry in os.listdir(directory):
        if entry in keep:
            continue
        if not entry.startswith(prefix):
            continue
        full_path = os.path.join(directory, entry)
        if not os.path.isfile(full_path):
            continue
        os.remove(full_path)
        removed += 1

    if removed:
        print(f"  Removed {removed} stale sidecar file(s) for {basename}")


def simplify_with_onnxsim(path: str) -> None:
    """Run onnxsim to fold remaining dynamic shape ops.

    Preserves the .onnx.data layout if the model was already consolidated.
    """
    try:
        import onnx
        import onnxsim

        model = onnx.load(path)  # loads all data so onnxsim can run inference
        model_sim, ok = onnxsim.simplify(model)
        if ok:
            data_path = path + ".data"
            if os.path.exists(data_path):
                # Re-save with external data so we don't produce an inline-only
                # file that may exceed the protobuf 2 GB limit. Every tensor is
                # in memory (onnx.load above) and save_model() appends to an
                # existing data file, so drop the old one first.
                os.remove(data_path)
                onnx.save_model(
                    model_sim,
                    path,
                    save_as_external_data=True,
                    all_tensors_to_one_file=True,
                    location=os.path.basename(data_path),
                    size_threshold=0,
                )
            else:
                onnx.save(model_sim, path)
            print(f"  Simplified {os.path.basename(path)} with onnxsim")
        else:
            print("  Warning: onnxsim check failed; keeping original")
    except ImportError:
        pass
    except Exception as e:
        print(f"  Warning: onnxsim failed ({e}); keeping original")


def write_model_json(output_dir: str, model_type: str,
                     specs: list[ExportedComponent] | None = None,
                     vae_scaling_factor: float | None = None) -> None:
    """Write model.json consumed by the C++ runtime."""
    data: dict = {"type": model_type}
    if vae_scaling_factor is not None:
        data["vae_scaling_factor"] = float(vae_scaling_factor)
    if specs:
        components = {}
        for spec in specs:
            entry: dict = {"onnx": spec.filename}
            if spec.export_lora_weights:
                stem = os.path.splitext(spec.filename)[0]
                entry["weights"] = f"{stem}_weights.safetensors"
            components[spec.component_name] = entry
        data["components"] = components
    path = os.path.join(output_dir, "model.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(
        "  Saved model.json"
        f"  (type={model_type}, vae_scaling_factor={data.get('vae_scaling_factor', 'default')},"
        f" {len(data.get('components', {}))} component(s))"
    )


def consolidate_external_data(path: str) -> None:
    """Consolidate per-tensor sidecar files into a single <name>.onnx.data file.

    The legacy torch.onnx.export tracer writes one sidecar file per tensor when
    the model exceeds the protobuf 2 GB limit.  This function merges them all
    into a single .onnx.data file by copying raw bytes — no tensor
    deserialisation, no numpy — so it runs in seconds rather than minutes.

    Idempotent: if the model is already in <name>.onnx + <name>.onnx.data
    layout, or has no external data at all, this is a no-op.
    """
    import onnx
    from onnx import TensorProto

    abs_path = os.path.abspath(path)
    base_dir = os.path.dirname(abs_path)
    data_location = os.path.basename(abs_path) + ".data"
    data_full_path = os.path.join(base_dir, data_location)

    model = onnx.load_model(abs_path, load_external_data=False)

    # Collect all external initializers and their current file locations
    external: list[tuple] = []
    for init in model.graph.initializer:
        if init.data_location == TensorProto.EXTERNAL:
            info = {kv.key: kv.value for kv in init.external_data}
            if "location" in info:
                external.append((init, info))

    if not external:
        # Model is fully inline — no external data at all.  Force it into the
        # <name>.onnx + <name>.onnx.data layout for consistency.  Models that
        # fit inline are small (< 2 GB protobuf limit), so the full load+resave
        # here is fast (a few seconds) compared with the large-model path above.
        model_full = onnx.load(abs_path)  # loads tensor data for inline model
        # A leftover data file is not referenced by this (inline) model, and
        # save_model() would append to it instead of replacing it.
        if os.path.exists(data_full_path):
            os.remove(data_full_path)
        onnx.save_model(
            model_full,
            abs_path,
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=data_location,
            size_threshold=0,
        )
        print(f"  Forced external layout: {os.path.basename(abs_path)} + {data_location}")
        return

    locations = {info["location"] for _, info in external}
    if locations == {data_location}:
        return  # already in the target single-file layout

    print(f"  Consolidating {len(locations)} external file(s) -> {data_location} ...")

    # Write the consolidated .data file and update tensor references in-place.
    # Use a temp file so a crash mid-write doesn't leave a half-written .data.
    tmp = data_full_path + ".tmp"
    try:
        with open(tmp, "wb") as out_f:
            for init, info in external:
                src_path = os.path.join(base_dir, info["location"])
                offset = int(info.get("offset", 0))
                length_str = info.get("length")
                length = int(length_str) if length_str is not None else -1

                with open(src_path, "rb") as src_f:
                    if offset:
                        src_f.seek(offset)
                    data = src_f.read(length if length >= 0 else None)

                # Align to 8 bytes (onnx convention)
                cur = out_f.tell()
                rem = cur % 8
                if rem:
                    out_f.write(b"\x00" * (8 - rem))

                new_offset = out_f.tell()
                out_f.write(data)

                # Update the tensor proto's external_data references
                del init.external_data[:]
                for k, v in [
                    ("location", data_location),
                    ("offset", str(new_offset)),
                    ("length", str(len(data))),
                ]:
                    kv = init.external_data.add()
                    kv.key = k
                    kv.value = v

        if os.path.exists(data_full_path):
            os.remove(data_full_path)
        os.rename(tmp, data_full_path)

    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise

    # Serialize the updated graph structure (no tensor bytes — those stay in
    # the .data file we just wrote).  Write to a temp file then rename so a
    # crash mid-write never leaves a partially-written graph proto.
    proto_tmp = abs_path + ".proto_tmp"
    try:
        with open(proto_tmp, "wb") as f:
            f.write(model.SerializeToString())
        if os.path.exists(abs_path):
            os.remove(abs_path)
        os.rename(proto_tmp, abs_path)
    except Exception:
        if os.path.exists(proto_tmp):
            os.remove(proto_tmp)
        raise

    # Remove old per-tensor sidecar files
    removed = 0
    for loc in locations:
        if loc == data_location:
            continue
        fpath = os.path.join(base_dir, loc)
        if os.path.isfile(fpath):
            os.remove(fpath)
            removed += 1
    if removed:
        print(f"  Removed {removed} old sidecar file(s)")


def check_external_data_layout(model: Any, base_dir: str, name: str) -> None:
    """Fail if a tensor's bytes in a weight sidecar are not all its own.

    Reads the index only (offset and length of each external tensor), no tensor
    data. Two things are refused: a tensor that overlaps the next one, and a
    sidecar shorter than the end of its last tensor.

    Why: onnx 1.21.0 on Windows reopened the sidecar in text mode for every
    tensor, and the C runtime then removed a trailing 0x1A byte (Ctrl-Z). The next
    tensor was appended one byte early, so the previous one read its last byte
    from it: one wrong weight per affected tensor, about 1% of fp16 tensors.
    Imports reported success and the models gave formless images or NaN.
    """
    from onnx import TensorProto

    by_file: dict[str, list[tuple[int, int, str]]] = {}
    for tensor in model.graph.initializer:
        if tensor.data_location != TensorProto.EXTERNAL:
            continue
        info = {kv.key: kv.value for kv in tensor.external_data}
        by_file.setdefault(info["location"], []).append(
            (int(info.get("offset", 0)), int(info["length"]), tensor.name))

    for location, items in by_file.items():
        items.sort()
        for (offset, length, tensor_name), (next_offset, _, next_name) in zip(items, items[1:]):
            if next_offset < offset + length:
                raise RuntimeError(
                    f"verify: {name}: tensor '{tensor_name}' "
                    f"(bytes {offset} to {offset + length}) overlaps '{next_name}' "
                    f"(starts at {next_offset}) in {location}. The weight file is "
                    f"damaged; the export cannot be used."
                )
        end = items[-1][0] + items[-1][1]
        data_path = os.path.join(base_dir, location)
        size = os.path.getsize(data_path) if os.path.exists(data_path) else -1
        if size < end:
            raise RuntimeError(
                f"verify: {name}: {location} is {size} bytes but its last tensor "
                f"'{items[-1][2]}' ends at byte {end}. The weight file is damaged; "
                f"the export cannot be used."
            )


def verify_export(
    path: str,
    *,
    expected_inputs: list[str],
    expected_outputs: list[str],
) -> None:
    """Verify a completed export is usable by the C++ ORT pipeline.

    Checks (without loading tensor data):
    - <name>.onnx exists
    - <name>.onnx.data exists (guaranteed by consolidate_external_data)
    - Named initializers are present (required for LoRA patching)
    - Expected input and output names are all present in the graph

    Raises RuntimeError on any failure so the export aborts early rather than
    producing a silently broken model that only crashes in C++.
    """
    import onnx

    data_path = path + ".data"
    name = os.path.basename(path)

    if not os.path.exists(path):
        raise RuntimeError(f"verify: {name} was not created")
    if not os.path.exists(data_path):
        raise RuntimeError(
            f"verify: {name}.data was not created - external data consolidation failed"
        )

    # Load graph structure only (no tensor bytes) for all remaining checks
    model = onnx.load_model(path, load_external_data=False)

    n_init = len(model.graph.initializer)
    if n_init == 0:
        raise RuntimeError(
            f"verify: {name} has 0 named initializers.\n"
            f"The model was likely exported without keep_initializers_as_inputs=True "
            f"or with do_constant_folding=True, which collapses weights into anonymous "
            f"Constant nodes.  LoRA patching will not work.  Re-export with the project "
            f"scripts."
        )

    check_external_data_layout(model, os.path.dirname(path), name)

    graph_inputs  = {i.name for i in model.graph.input}
    graph_outputs = {o.name for o in model.graph.output}

    missing_in = [n for n in expected_inputs  if n not in graph_inputs]
    missing_out = [n for n in expected_outputs if n not in graph_outputs]
    if missing_in or missing_out:
        raise RuntimeError(
            f"verify: {name} has unexpected graph interface.\n"
            + (f"  Missing inputs:  {missing_in}\n"  if missing_in  else "")
            + (f"  Missing outputs: {missing_out}\n" if missing_out else "")
            + f"  Actual inputs:   {sorted(graph_inputs)}\n"
            + f"  Actual outputs:  {sorted(graph_outputs)}"
        )

    print(f"  Verified {name}: {n_init} initializers, "
          f"inputs={sorted(graph_inputs)}, outputs={sorted(graph_outputs)}")


def _is_lora_base_weight(name: str, param: Any) -> bool:
    """True for a parameter saved in the LoRA companion file (see below)."""
    if param.ndim == 2:
        return True
    return (
        param.ndim == 4
        and param.shape[2] == 1 and param.shape[3] == 1
        and name.endswith(("proj_in.weight", "proj_out.weight"))
    )


def _export_lora_weights(model: torch.nn.Module, output_path: str, *,
                         half: bool = False) -> None:
    """Save the parameters a LoRA can patch as safetensors, for use as base weights.

    Keys are the PyTorch parameter paths (e.g. ``unet.down_blocks.0...weight``),
    which match the ONNX initializer names produced by the legacy tracer when
    ``keep_initializers_as_inputs=True``.  The C++ ``LoraInjector`` uses an exact
    lookup by ONNX name to retrieve these weights at inference time.

    Rank-2 tensors are saved: LoRA adapters target linear-projection and MLP
    weights, all of which are 2-D.  Embedding tables (also 2-D) are included so
    that exotic LoRAs that target them still work.

    So are the attention blocks' ``proj_in`` / ``proj_out`` when they are 1x1
    convolutions (4-D, SD 1.5; SDXL uses linear layers there): every SD 1.5 LoRA
    targets them, and without a base weight those 32 layers were never applied.

    Tensors are written in their current dtype (fp16 for UNet/VAE, fp32 for text
    encoders), keeping the file as compact as possible. ``half=True`` writes fp16
    from an fp32 model: the case of a graph converted to fp16 after export, so the
    file holds the same values as the graph.
    """
    try:
        from safetensors.torch import save_file
    except ImportError:
        print("  Warning: safetensors not installed - skipping LoRA base-weight export")
        return

    weights = {
        name: (param.data.half() if half else param.data).contiguous().cpu()
        for name, param in model.named_parameters()
        if _is_lora_base_weight(name, param)
    }

    if not weights:
        print("  Warning: no LoRA base weights found - skipping LoRA base-weight export")
        return

    save_file(weights, output_path)
    size_mb = sum(t.nbytes for t in weights.values()) / 1e6
    print(f"  Saved {len(weights)} LoRA base weights ({size_mb:.0f} MB)"
          f" -> {os.path.basename(output_path)}")


def _is_component_complete(path: str, spec: ExportComponentSpec) -> bool:
    """Return True if the component finished exporting: its completion marker is
    present and all its output files exist and are non-empty."""
    if not os.path.exists(path + COMPLETE_SUFFIX):
        return False
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return False
    data_path = path + ".data"
    if not os.path.exists(data_path) or os.path.getsize(data_path) == 0:
        return False
    if spec.export_lora_weights:
        weights = os.path.splitext(path)[0] + "_weights.safetensors"
        if not os.path.exists(weights) or os.path.getsize(weights) == 0:
            return False
    return True


def validate_with_ort(
    path: str,
    dummy_inputs: Any,
    input_names: list[str],
) -> None:
    """Run a forward pass through the exported model using ORT on CPU.

    Loads the session, feeds the same dummy inputs used for export, and
    checks that the model runs without errors.  Catches dtype mismatches,
    missing external data, and shape errors before the C++ pipeline does.

    Warning: for large models (SDXL UNet) this loads all weights into RAM
    and can take several minutes on first run.
    """
    try:
        import numpy as np
        import onnxruntime as ort
    except ImportError:
        print("  Warning: onnxruntime Python package not installed - skipping ORT validation")
        return

    print("  ORT validation: creating session ...")
    t0 = time.time()
    try:
        sess_opts = ort.SessionOptions()
        sess_opts.log_severity_level = 3  # suppress INFO/WARNING spam
        sess = ort.InferenceSession(
            path,
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
    except Exception as e:
        raise RuntimeError(f"ORT validation: session creation failed - {e}") from e

    inputs = _normalize_dummy_inputs(dummy_inputs)
    feed: dict[str, Any] = {}
    for name, tensor in zip(input_names, inputs):
        if isinstance(tensor, torch.Tensor):
            feed[name] = tensor.detach().cpu().numpy()
        else:
            import numpy as np
            feed[name] = np.array(tensor)

    print("  ORT validation: running forward pass ...")
    try:
        outputs = sess.run(None, feed)
    except Exception as e:
        raise RuntimeError(f"ORT validation: forward pass failed - {e}") from e

    print(f"  ORT validation passed in {time.time() - t0:.1f}s  "
          f"({len(outputs)} output(s))")


def export_component_to_dir(output_dir: str, spec: ExportComponentSpec) -> ExportedComponent:
    with export_step(spec.step_name):
        path = os.path.join(output_dir, spec.filename)

        # Resume: skip re-exporting components that are already complete on disk.
        if spec.skip_if_complete and _is_component_complete(path, spec):
            print("  Already complete - skipping")
            if spec.release_after:
                free(*spec.release_after)
            return exported_component(spec)

        cleanup_stale_component_files(path, fresh_export=True)

        # 1. Export
        onnx_export(
            spec.model,
            spec.dummy_inputs,
            path,
            input_names=spec.input_names,
            output_names=spec.output_names,
            dynamic_axes=spec.dynamic_axes,
            do_constant_folding=spec.do_constant_folding,
            exporter=spec.exporter,
        )

        # 2. Consolidate per-tensor sidecar files into a single .onnx.data file.
        #    Raw byte copy — no tensor deserialisation.  No-op for dynamo-exported
        #    models and for models small enough to have no external data.
        consolidate_external_data(path)

        # 2b. Model traced in fp32: convert the graph and its weights to fp16.
        if spec.convert_to_fp16:
            convert_graph_to_fp16(path)

        # 3. Optional graph fixes — single load/save cycle shared across all passes.
        #    Loads with load_external_data=False and writes only the graph structure;
        #    the .onnx.data weight sidecar is never read or modified.
        fix_fp16_graph(
            path,
            fix_constants=spec.fix_fp32_constants,
            fix_attention_sqrt_cast=spec.fix_attention_sqrt_cast,
            fix_resize=spec.fix_resize_fp16,
        )

        # 4. Optional simplify (LAST)
        if spec.simplify:
            simplify_with_onnxsim(path)

        cleanup_stale_component_files(path)

        # 5. Verify: file layout, named initializers, and graph interface.
        #    Fails loudly here rather than silently in the C++ ORT session.
        verify_export(
            path,
            expected_inputs=spec.input_names,
            expected_outputs=spec.output_names,
        )

        # 6. Optional ORT validation: full session load + forward pass on CPU.
        #    Catches dtype errors, EP-specific issues, and output shape regressions.
        #    Slow for large models — enable with --validate.
        if spec.validate:
            validate_with_ort(path, spec.dummy_inputs, spec.input_names)

        if spec.export_lora_weights:
            weights_path = os.path.splitext(path)[0] + "_weights.safetensors"
            _export_lora_weights(spec.model, weights_path, half=spec.convert_to_fp16)

        # Last step: only now may a resumed import skip this component.
        with open(path + COMPLETE_SUFFIX, "w", encoding="utf-8") as f:
            f.write("ok\n")

        if spec.release_after:
            free(*spec.release_after)

        return exported_component(spec)


def free(*objs) -> None:
    """Delete objects and run gc.collect() to release memory between exports."""
    for obj in objs:
        del obj
    gc.collect()


class VAEDecoderWrapper(torch.nn.Module):
    """Wrap diffusers VAE decoder and apply latent unscale internally."""

    def __init__(self, vae):
        super().__init__()
        self.vae = vae

    def forward(self, latent):
        return self.vae.decode(latent / self.vae.config.scaling_factor).sample


class VAEEncoderWrapper(torch.nn.Module):
    """Wrap diffusers VAE encoder.

    Outputs raw moments [1, 8, H/8, W/8]: first 4 channels are the posterior
    mean, last 4 are log-variance.  No sampling and no scaling_factor are
    applied here — the C++ side handles both after the ONNX call.
    """

    def __init__(self, vae):
        super().__init__()
        self.vae = vae

    def forward(self, image):
        # image: [1, 3, H, W] normalised to [-1, 1]
        h = self.vae.encoder(image)
        return self.vae.quant_conv(h)


def make_vae_encoder_spec(
    *,
    step_name: str,
    vae,
    dummy_image: torch.Tensor,
    exporter: str,
    dynamic_axes: dict[str, dict[int, str]] | None = None,
    fix_fp32_constants: bool = False,
    fix_resize_fp16: bool = False,
    skip_if_complete: bool = False,
    validate: bool = False,
    release_after: tuple[Any, ...] = (),
) -> ExportComponentSpec:
    return ExportComponentSpec(
        step_name=step_name,
        component_name="vae_encoder",
        filename="vae_encoder.onnx",
        model=VAEEncoderWrapper(vae).eval(),
        dummy_inputs=(dummy_image,),
        input_names=["image"],
        output_names=["moments"],
        dynamic_axes=dynamic_axes,
        exporter=exporter,
        fix_fp32_constants=fix_fp32_constants,
        fix_resize_fp16=fix_resize_fp16,
        skip_if_complete=skip_if_complete,
        validate=validate,
        release_after=release_after,
    )
