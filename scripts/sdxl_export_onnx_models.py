"""
Export Stable Diffusion XL models to ONNX for use with ONNX Runtime.

Usage:
    python sdxl_export_onnx_models.py <model.safetensors> [--name MODEL_NAME]

The default export is dynamic-spatial (hires-capable, incl. pixel mode) and also
emits the fp32 decoder hedge. Pass --static for the legacy static-1024 graph.

Outputs (under models/<MODEL_NAME>/):
    text_encoder.onnx   — CLIP-L penultimate hidden states, fp32
    text_encoder_2.onnx — OpenCLIP-G hidden states + pooled embeds, fp32
    unet.onnx           — UNet, fp16, dynamic H/W (batch-only static with --static)
    vae_decoder.onnx    — VAE decoder, fp16, dynamic H/W (static 1024 with --static)
    vae_encoder.onnx    — VAE encoder, fp16, dynamic H/W (static 1024 with --static)
    model.json          — {"type": "sdxl"} for C++ runtime detection

Notes on dtype strategy:
    Text encoders are exported as fp32 for accuracy.
    UNet and VAE are loaded as fp32 then cast to fp16 before export to avoid
    creating a 10 GB fp32 ONNX intermediate.  fix_fp32_constants() is called
    afterwards to cast the few remaining scalar constants the tracer emits as
    fp32 (e.g. time-embedding scalars, GroupNorm eps) — these cause Concat
    type errors in ORT if left as fp32 in an otherwise fp16 graph.

Performance note:
    The default path now prioritizes export speed on machines with enough RAM
    or swap.  The previous low-memory attention slicing behavior is available
    via --optimize-memory. VAE simplification is opt-in via --simplify-vae.
"""
import argparse

import torch
from diffusers import StableDiffusionXLPipeline

from export_env import disable_attention_upcasting, with_text_model_names
from export_policy import SDXLExportPolicy
from export_common import (
    SEQ_LEN,
    ExportComponentSpec,
    make_text_encoder_spec,
    make_vae_decoder_spec,
    make_vae_encoder_spec,
)
from export_family import ExportStep, default_output_dir, export_family, run_cli

LATENT_SIDE = 128   # SDXL's own latent (1024 px): what a static export is traced at
POOLED_DIM  = 1280


# ── Model wrappers ────────────────────────────────────────────────────────────

# The text encoders take the token ids only, no attention mask: Stable Diffusion
# runs CLIP without masking the padding, and the UNet was trained on those
# embeddings. Exports made between May and December 2026 had an attention_mask
# input; masking the padding through it changed the look of every image.
class CLIPL_Wrapper(torch.nn.Module):
    """CLIP-L: returns penultimate hidden state [batch, 77, 768]."""
    def __init__(self, text_encoder):
        super().__init__()
        self.text_encoder = with_text_model_names(text_encoder)

    def forward(self, input_ids):
        out = self.text_encoder(input_ids, output_hidden_states=True)
        return out.hidden_states[-2]


class OpenCLIPG_Wrapper(torch.nn.Module):
    """OpenCLIP-G: returns penultimate hidden state [batch, 77, 1280]
    and pooled text embeds [batch, 1280]."""
    def __init__(self, text_encoder):
        super().__init__()
        self.text_encoder = with_text_model_names(text_encoder)

    def forward(self, input_ids):
        out = self.text_encoder(input_ids, output_hidden_states=True)
        return out.hidden_states[-2], out.text_embeds


class UNetWrapper(torch.nn.Module):
    """SDXL UNet with 5 inputs: latent, timestep, encoder_hidden_states,
    text_embeds (pooled), time_ids."""
    def __init__(self, unet):
        super().__init__()
        self.unet = unet

    def forward(self, sample, timestep, encoder_hidden_states, text_embeds, time_ids):
        return self.unet(
            sample, timestep,
            encoder_hidden_states=encoder_hidden_states,
            added_cond_kwargs={"text_embeds": text_embeds, "time_ids": time_ids},
        ).sample


# ── The components ────────────────────────────────────────────────────────────
# Each function makes the description of one component when its turn comes
# (export_family): the casts it does are part of the export, and so is their order.
# The pipeline is loaded in fp32; the UNet and the VAE are cast to fp16 one by
# one before their export, to avoid a 10 GB fp32 ONNX intermediate.
#
# In dynamic-spatial mode the UNet and VAE decoder carry dynamic H/W axes, so
# the traced spatial size does not change the exported graph — only the legacy
# tracer's eager forward-pass cost. fp16 Conv2d on CPU has no fast kernel
# (~1000× slower than fp32), so those two are traced at a tiny latent (mirrors
# the SD1.5 8×8 decoder trace): identical dynamic graph, ~cheap forward. The VAE
# ENCODER follows the same trick (dynamic → legacy tracer at a tiny 64×64 image;
# static → dynamo at its real 1024, unchanged).

def clip_l_step(pipe) -> ExportComponentSpec:
    return make_text_encoder_spec(
        step_name="Text encoder (CLIP-L)",
        component_name="text_encoder",
        model=CLIPL_Wrapper(pipe.text_encoder).eval(),
        vocab_size=pipe.tokenizer.vocab_size,
        output_names=["hidden_states"],
        release_after=(pipe.text_encoder, pipe.tokenizer),
    )


def open_clip_g_step(pipe) -> ExportComponentSpec:
    return make_text_encoder_spec(
        step_name="Text encoder 2 (OpenCLIP-G)",
        component_name="text_encoder_2",
        model=OpenCLIPG_Wrapper(pipe.text_encoder_2).eval(),
        vocab_size=pipe.tokenizer_2.vocab_size,
        output_names=["hidden_states", "text_embeds"],
        release_after=(pipe.text_encoder_2, pipe.tokenizer_2),
    )


def unet_step(pipe, policy: SDXLExportPolicy) -> ExportComponentSpec:
    # 16 keeps the SDXL UNet's two downsamples well-defined (16→8→4 bottleneck)
    # and stays /8-aligned.
    side = 16 if policy.dynamic_spatial else LATENT_SIDE
    hidden_dim = pipe.unet.config.cross_attention_dim  # 2048
    disable_attention_upcasting(pipe.unet)
    pipe.unet.to(torch.float16)
    return ExportComponentSpec(
        step_name="UNet",
        component_name="unet",
        filename="unet.onnx",
        model=UNetWrapper(pipe.unet).eval(),
        dummy_inputs=(torch.randn(1, 4, side, side, dtype=torch.float16),
                      torch.tensor([1], dtype=torch.float16),
                      torch.randn(1, SEQ_LEN, hidden_dim, dtype=torch.float16),
                      torch.zeros(1, POOLED_DIM, dtype=torch.float16),
                      torch.zeros(1, 6, dtype=torch.float16)),
        input_names=["latent", "timestep", "encoder_hidden_states", "text_embeds", "time_ids"],
        output_names=["latent_out"],
        dynamic_axes=policy.unet_dynamic_axes(),
        exporter=policy.unet_exporter(),
        fix_fp32_constants=policy.should_fix_fp32_constants("unet"),
        fix_attention_sqrt_cast=policy.should_fix_attention_sqrt_cast("unet"),
        fix_resize_fp16=policy.should_fix_resize_fp16("unet"),
        export_lora_weights=True,
        release_after=(pipe.unet,),
    )


def vae_decoder_trace_side(policy: SDXLExportPolicy) -> int:
    return 8 if policy.dynamic_spatial else LATENT_SIDE   # 8: as SD 1.5's decoder


def vae_decoder_fp32_step(pipe, policy: SDXLExportPolicy) -> ExportComponentSpec:
    # The fp32 dynamic decoder HEDGE (dynamic-spatial only). Exported FIRST, from
    # the original fp32 weights — BEFORE the fp16 cast of the decoder proper — so
    # it is a true fp32 decoder, not a lossy fp16->fp32 roundtrip. Same dynamic
    # H/W axes and tiny trace, but NO fp16 graph fixes (those are fp16-specific).
    # It is a spare: not a registered step, so it is absent from model.json's
    # components block and inert to the C++ runtime until swapped in.
    # Rationale: SDXL fp16-VAE can produce NaN/washed-out output at >native
    # latents; shipping the fp32 fallback in the SAME run means the fix is a
    # file swap, never a second ~hour-long export session. Gated on
    # emit_fp32_hedge (on for the default CLI export, off under --static) — the
    # in-app import ships a lean fp16-only model (emit_fp32_hedge=False), since
    # fp16 was validated stable and there is no in-app swap mechanism to make the
    # ~200 MB spare worth its disk.
    side = vae_decoder_trace_side(policy)
    return make_vae_decoder_spec(
        step_name="VAE decoder (fp32 hedge)",
        component_name="vae_decoder_fp32",
        vae=pipe.vae,
        dummy_latent=torch.randn(1, 4, side, side, dtype=torch.float32),
        dynamic_axes=policy.vae_dynamic_axes(),
        exporter=policy.vae_exporter(),   # legacy — dynamo can't do H/W
    )


def vae_decoder_step(pipe, policy: SDXLExportPolicy, simplify: bool) -> ExportComponentSpec:
    # The fp16 decoder (the default/active decoder).
    side = vae_decoder_trace_side(policy)
    pipe.vae.to(torch.float16)
    return make_vae_decoder_spec(
        step_name="VAE decoder",
        vae=pipe.vae,
        dummy_latent=torch.randn(1, 4, side, side, dtype=torch.float16),
        dynamic_axes=policy.vae_dynamic_axes(),
        exporter=policy.vae_exporter(),
        fix_fp32_constants=policy.should_fix_fp32_constants("vae_decoder"),
        fix_resize_fp16=policy.should_fix_resize_fp16("vae_decoder"),
        simplify=simplify,
    )


def vae_encoder_step(pipe, policy: SDXLExportPolicy) -> ExportComponentSpec:
    # Static default: traced at native 1024, dynamo, kept static (img2img only
    # ever encodes at native). Dynamic-spatial: dynamic H/W via the legacy tracer
    # (dynamo cannot express spatial axes) so PIXEL-mode hires can re-encode the
    # UPSCALED image (decode → bicubic RGB upscale → re-encode > 1024). Mirrors the
    # SD15 encoder: trace at a tiny 64×64 image so the eager fp16-CPU conv forward
    # stays cheap — the dynamic graph is trace-size-independent, so the legacy
    # tracer's full-res cost (the reason this stayed static) does not apply.
    # fix_fp32_constants is DELIBERATELY off for the dynamic encoder (the policy
    # handles it): the legacy-traced fp16 graph hits the same fp32-operand `Div`
    # mismatch the decoder does; fix_resize still runs.
    dynamic_axes = policy.vae_encoder_dynamic_axes()
    side = 64 if dynamic_axes else LATENT_SIDE * 8
    return make_vae_encoder_spec(
        step_name="VAE encoder",
        exporter=policy.vae_encoder_exporter(),
        vae=pipe.vae,
        dummy_image=torch.randn(1, 3, side, side, dtype=torch.float16),
        dynamic_axes=dynamic_axes,
        fix_fp32_constants=policy.should_fix_fp32_constants("vae_encoder"),
        fix_resize_fp16=policy.should_fix_resize_fp16("vae_encoder"),
        release_after=(pipe.vae, pipe),
    )


# ── Export pipeline ───────────────────────────────────────────────────────────

def export_sdxl(model_file: str, output_dir: str, *, optimize_memory: bool = False,
                simplify_vae: bool = False, resume: bool = False,
                validate: bool = False, dynamic_spatial: bool = False,
                emit_fp32_hedge: bool = False) -> None:
    policy = SDXLExportPolicy(dynamic_spatial=dynamic_spatial)
    if dynamic_spatial:
        print("  Dynamic-spatial mode: UNet + VAE decoder + VAE encoder export with "
              "dynamic H/W axes (hires-capable incl. pixel mode; also emits an fp32 "
              "decoder hedge)")

    def attention_slicing(pipe) -> None:
        if optimize_memory:
            print("  Memory-optimized mode enabled: attention slicing ON")
            pipe.enable_attention_slicing()
        else:
            print("  Fast export mode: attention slicing OFF")

    spare_decoder = [ExportStep(lambda pipe: vae_decoder_fp32_step(pipe, policy), registered=False)]
    export_family(
        model_file, output_dir,
        policy=policy,
        pipeline_class=StableDiffusionXLPipeline,
        torch_dtype=torch.float32,
        loading="Loading SDXL pipeline (fp32) ...",
        required=["torch", "diffusers", "transformers", "onnx", "onnxscript",
                  *(["onnxsim"] if simplify_vae else [])],
        parts=("text_encoder", "text_encoder_2", "unet", "vae"),
        prepare=attention_slicing,
        steps=[
            ExportStep(clip_l_step, drop=("text_encoder",)),
            ExportStep(open_clip_g_step, drop=("text_encoder_2",)),
            ExportStep(lambda pipe: unet_step(pipe, policy), drop=("unet",)),
            *(spare_decoder if dynamic_spatial and emit_fp32_hedge else []),
            ExportStep(lambda pipe: vae_decoder_step(pipe, policy, simplify_vae)),
            ExportStep(lambda pipe: vae_encoder_step(pipe, policy)),
        ],
        resume=resume, validate=validate,
    )


# ── Entry point ───────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export SDXL to ONNX")
    parser.add_argument("model_file", help="Path to the .safetensors checkpoint")
    parser.add_argument("--name", help="Output directory name (default: checkpoint stem)")
    parser.add_argument("--output-dir", help="Override output directory path")
    parser.add_argument(
        "--optimize-memory",
        action="store_true",
        help="Use lower-memory export settings such as attention slicing (slower)",
    )
    parser.add_argument(
        "--simplify-vae",
        action="store_true",
        help="Run onnxsim on vae_decoder.onnx after export (slower)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip components whose output files already exist (resume an interrupted export)",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Run ORT forward pass after each component export to catch runtime errors (slow)",
    )
    parser.add_argument(
        "--static",
        action="store_true",
        help="Export the legacy STATIC SDXL graph: UNet batch-only + VAE decoder/encoder "
             "fixed at 1024, no hires (latent or pixel), no fp32 decoder hedge. The "
             "DEFAULT export (no flag) is now dynamic-spatial — UNet + VAE decoder + VAE "
             "encoder with dynamic H/W axes (hires-capable incl. pixel mode) plus the fp32 "
             "decoder hedge, all traced at a tiny input. Use --static only as an escape "
             "hatch if a future torch/ORT release regresses the legacy-tracer dynamic "
             "export and you need the proven static path.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    # Dynamic-spatial is the default; --static is the escape hatch. The dynamic CLI
    # run also emits the fp32 decoder hedge (investigation / manual-swap use); the
    # in-app import calls export_sdxl(dynamic_spatial=True, emit_fp32_hedge=False)
    # directly, so this flag never affects the in-app path.
    dynamic = not args.static
    run_cli(lambda: export_sdxl(
        args.model_file,
        default_output_dir(args),
        optimize_memory=args.optimize_memory,
        simplify_vae=args.simplify_vae,
        resume=args.resume,
        validate=args.validate,
        dynamic_spatial=dynamic,
        emit_fp32_hedge=dynamic,
    ))
