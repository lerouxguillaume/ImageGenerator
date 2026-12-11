"""
What differs between model families in an export: which axes are free, which
exporter traces each component, which graph fixes apply.
"""
from __future__ import annotations


import export_console  # noqa: F401  (console set up on import)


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
        # The encoder is the one fp16 graph traced in fp16. The UNet is traced
        # in fp32 and converted after, and the converter keeps Resize in fp32
        # itself; the decoder is fp32.
        return component_name == "vae_encoder"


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
