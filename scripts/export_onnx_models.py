"""
Export Stable Diffusion 1.5 models to ONNX for use with ONNX Runtime.

Usage:
    python export_onnx_models.py <model.safetensors> [--name MODEL_NAME]

Outputs (under models/<MODEL_NAME>/):
    text_encoder.onnx   — CLIP-L with clip-skip-2, fp32
    unet.onnx           — UNet, fp16 (traced in fp32, converted after), dynamic H/W
    vae_decoder.onnx    — VAE decoder, fp32, dynamic H/W
    vae_encoder.onnx    — VAE encoder, fp16, dynamic H/W (SD15) / static (SDXL)
"""
import argparse
import os

import torch
from diffusers import StableDiffusionPipeline

from export_env import with_text_model_names
from export_policy import SD15ExportPolicy
from export_common import (
    ExportComponentSpec,
    make_text_encoder_spec,
    make_vae_decoder_spec,
    make_vae_encoder_spec,
)
from export_family import ExportStep, default_output_dir, export_family, run_cli


# ── Model wrappers ────────────────────────────────────────────────────────────

class CLIPTextEncoderClipSkip2(torch.nn.Module):
    """CLIP-L text encoder with clip-skip-2 (penultimate hidden state).
    Matches the NovelAI / A1111 style: returns the second-to-last hidden state
    passed through the final layer norm.

    No attention mask: Stable Diffusion runs CLIP without masking the padding,
    and the UNet was trained on those embeddings. Exports made between May and
    December 2026 had an attention_mask input; masking the padding through it
    gave every image a brownish, painting-like look."""
    def __init__(self, text_encoder):
        super().__init__()
        self.text_encoder = with_text_model_names(text_encoder)

    def forward(self, input_ids):
        out = self.text_encoder(input_ids, output_hidden_states=True)
        hidden = out.hidden_states[-2]
        hidden_norm = self.text_encoder.text_model.final_layer_norm(hidden)

        # Return both: normalized output (for UNet) and latent (for LoRA)
        return hidden_norm, hidden


class UNetWrapper(torch.nn.Module):
    def __init__(self, unet):
        super().__init__()
        self.unet = unet

    def forward(self, latent, timestep, encoder_hidden_states):
        return self.unet(latent, timestep,
                         encoder_hidden_states=encoder_hidden_states).sample


# ── The four components ───────────────────────────────────────────────────────
# Each function makes the description of one component when its turn comes
# (export_family): the casts it does are part of the export, and so is their order.

def text_encoder_step(pipe) -> ExportComponentSpec:
    # Always exported in fp32, whatever the pipeline's dtype. On GPU, ORT runs
    # fp16 text encoders natively in fp16; the 12-layer transformer accumulates
    # enough error that all prompts produce nearly identical embeddings
    # (attention collapse), making CFG ineffective. fp32 export matches what
    # diffusers does in mixed-precision inference.
    pipe.text_encoder = pipe.text_encoder.float()
    return make_text_encoder_spec(
        step_name="Text encoder",
        component_name="text_encoder",
        model=CLIPTextEncoderClipSkip2(pipe.text_encoder).eval(),
        vocab_size=pipe.tokenizer.vocab_size,
        output_names=["text_embeds", "hidden_latent"],
        release_after=(pipe.text_encoder, pipe.tokenizer),
    )


def unet_step(pipe, policy: SD15ExportPolicy) -> ExportComponentSpec:
    # Shipped in fp16, but traced in fp32 and converted to fp16 after the export
    # (convert_graph_to_fp16). Tracing the UNet in half precision gave hazy
    # (anything-v5), formless (dreamshaper_8) or all-NaN (toonyou_beta6) images
    # on some checkpoints; the fp32 trace converted afterwards matches the fp32
    # images at fp16 speed, and traces about 15 times faster on the CPU
    # (Dec 2026, dreamshaper_8). The pipeline is loaded in fp16, so the weights
    # are the fp16 values either way.
    # DEBUG ONLY: with the environment variable IMAGEGEN_DEBUG_SD15_UNET_FP32=1
    # the conversion is skipped and the UNet stays fp32 (file twice as large,
    # never used for a normal import), to compare against the converted graph.
    # The runtime reads the float type of each input from the graph
    # (sd::InputDtypes). LoRA on an fp32 UNet is untested.
    unet_fp32 = os.environ.get("IMAGEGEN_DEBUG_SD15_UNET_FP32") == "1"
    if unet_fp32:
        print("DEBUG: IMAGEGEN_DEBUG_SD15_UNET_FP32=1 - the UNet stays in fp32")
    pipe.unet.to(torch.float32)
    return ExportComponentSpec(
        step_name="UNet",
        component_name="unet",
        filename="unet.onnx",
        model=UNetWrapper(pipe.unet).eval(),
        dummy_inputs=(torch.randn(1, 4, 64, 64, dtype=torch.float32),
                      torch.tensor([1], dtype=torch.float32),
                      torch.randn(1, 77, 768, dtype=torch.float32)),
        input_names=["latent", "timestep", "encoder_hidden_states"],
        output_names=["latent_out"],
        dynamic_axes=policy.unet_dynamic_axes(),
        exporter=policy.unet_exporter(),
        convert_to_fp16=not unet_fp32,
        # No Resize fix: the converter keeps Resize in fp32 itself (the policy says so).
        fix_resize_fp16=policy.should_fix_resize_fp16("unet"),
        export_lora_weights=True,
        release_after=(pipe.unet,),
    )


def vae_decoder_step(pipe, policy: SD15ExportPolicy) -> ExportComponentSpec:
    # Exported in fp32, NOT fp16. The SD1.5 decoder overflows fp16 on latents
    # with large excursions (|x| beyond ~10 in scheduler space — routine for
    # anime checkpoints at CFG 7, and for hires pass 2): every output value
    # becomes NaN, deterministically for that latent (Dec 2026 QA: anything-v5
    # and hassaku, seeds 2/6/7 and both hires modes; a retry never helps). This
    # is the failure A1111 works around with --no-half-vae. The runtime reads
    # the decoder's float type from the graph input (sd::InputDtypes), so no
    # C++ change is involved. The encoder below stays fp16 (image→latent is the
    # contracting, numerically stable direction).
    # The decoder exports with dynamic H/W axes, so the traced spatial size does
    # not change the output graph; trace at a tiny 8x8 latent to keep the legacy
    # tracer's eager forward cheap.
    pipe.vae.to(torch.float32)
    return make_vae_decoder_spec(
        step_name="VAE decoder",
        vae=pipe.vae,
        dummy_latent=torch.randn(1, 4, 8, 8, dtype=torch.float32),
        dynamic_axes=policy.vae_dynamic_axes(),
        exporter=policy.vae_exporter(),
        fix_resize_fp16=policy.should_fix_resize_fp16("vae_decoder"),   # fp32 graph: no fp16 fixes
    )


def vae_encoder_step(pipe, policy: SD15ExportPolicy) -> ExportComponentSpec:
    # fp16, after the fp32 decoder.
    # When the encoder has dynamic H/W axes (SD15 pixel-mode hires), trace it at a
    # tiny image so the eager fp16 CPU conv forward stays cheap — the dynamic graph
    # is trace-size-independent (mirrors the 8x8 decoder trace). A static encoder
    # must be traced at its real 512x512 input.
    pipe.vae.to(torch.float16)
    dynamic_axes = policy.vae_encoder_dynamic_axes()
    side = 64 if dynamic_axes else 512
    return make_vae_encoder_spec(
        step_name="VAE encoder",
        exporter=policy.vae_encoder_exporter(),
        vae=pipe.vae,
        dummy_image=torch.randn(1, 3, side, side, dtype=torch.float16),
        dynamic_axes=dynamic_axes,
        fix_resize_fp16=policy.should_fix_resize_fp16("vae_encoder"),
        release_after=(pipe.vae, pipe),
    )


# ── Export pipeline ───────────────────────────────────────────────────────────

def export_sd15(model_file: str, output_dir: str, *,
                resume: bool = False, validate: bool = False) -> None:
    policy = SD15ExportPolicy()
    export_family(
        model_file, output_dir,
        policy=policy,
        pipeline_class=StableDiffusionPipeline,
        torch_dtype=torch.float16,
        loading="Loading SD 1.5 pipeline ...",
        required=["torch", "diffusers", "transformers", "onnx", "onnxscript",
                  "onnxconverter_common"],
        parts=("text_encoder", "unet", "vae"),
        steps=[
            ExportStep(text_encoder_step, drop=("text_encoder",)),
            ExportStep(lambda pipe: unet_step(pipe, policy), drop=("unet",)),
            ExportStep(lambda pipe: vae_decoder_step(pipe, policy)),
            ExportStep(lambda pipe: vae_encoder_step(pipe, policy)),
        ],
        resume=resume, validate=validate,
    )


# ── Entry point ───────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export SD 1.5 to ONNX")
    parser.add_argument("model_file", help="Path to the .safetensors checkpoint")
    parser.add_argument("--name", help="Output directory name (default: checkpoint stem)")
    parser.add_argument("--output-dir", help="Override output directory path")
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
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_cli(lambda: export_sd15(args.model_file, default_output_dir(args),
                                resume=args.resume, validate=args.validate))
