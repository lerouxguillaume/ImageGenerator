#!/usr/bin/env python3
"""
Export a ControlNet (SD 1.5 or SDXL) to ONNX.

A ControlNet runs next to the UNet at each step: it reads the control image (edges,
depth, a pose) and gives one correction per skip connection of the UNet, plus one for
the middle block. The outputs are named like the inputs the runtime adds to the UNet
(roadmap.md, "ControlNet"): down_block_residual_0 .. N-1 and mid_block_residual
(N = 12 on SD 1.5, 9 on SDXL). An SDXL ControlNet takes the two extra inputs of the
SDXL UNet, text_embeds and time_ids. The family is read from the file.

Usage:
    python scripts/export_controlnet.py <controlnet.safetensors> [--name <output_name>]

Output:
    models/controlnet/<name>/controlnet.onnx        (+ controlnet.onnx.data)
    models/controlnet/<name>/controlnet.json

Called by the application through import_model.py (--kind controlnet) when a ControlNet
file is given to the Import dialog; the output then goes to the ControlNet folder
(docs/55_import/import_pipeline.md). Standalone use stays for debug (--fp32, --validate).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time

import torch
from diffusers import ControlNetModel

from export_env import (
    assert_no_meta_tensors,
    check_dependencies,
    check_model_file,
    load_single_file_pipeline,
    prepare_libraries_for_export,
)
from export_policy import SD15ExportPolicy, SDXLExportPolicy
from export_common import ExportComponentSpec, export_component_to_dir


class ControlNetWrapper(torch.nn.Module):
    """The corrections as a flat list: one per skip connection, then the middle block.
    The strength is an input, so the corrections come out already multiplied."""
    def __init__(self, controlnet):
        super().__init__()
        self.controlnet = controlnet

    def forward(self, latent, timestep, encoder_hidden_states, control_image, conditioning_scale):
        down, mid = self.controlnet(
            latent, timestep,
            encoder_hidden_states=encoder_hidden_states,
            controlnet_cond=control_image,
            conditioning_scale=conditioning_scale,
            guess_mode=False,
            return_dict=False,
        )
        return (*down, mid)


class ControlNetXLWrapper(torch.nn.Module):
    """The same for SDXL: the pooled text and the size values go in as they do in
    the SDXL UNet (docs/10_pipeline/sdxl_specifics.md)."""
    def __init__(self, controlnet):
        super().__init__()
        self.controlnet = controlnet

    def forward(self, latent, timestep, encoder_hidden_states, text_embeds, time_ids,
                control_image, conditioning_scale):
        down, mid = self.controlnet(
            latent, timestep,
            encoder_hidden_states=encoder_hidden_states,
            controlnet_cond=control_image,
            conditioning_scale=conditioning_scale,
            added_cond_kwargs={"text_embeds": text_embeds, "time_ids": time_ids},
            guess_mode=False,
            return_dict=False,
        )
        return (*down, mid)


INPUT_NAMES = ["latent", "timestep", "encoder_hidden_states", "control_image", "conditioning_scale"]
INPUT_NAMES_SDXL = ["latent", "timestep", "encoder_hidden_states", "text_embeds", "time_ids",
                    "control_image", "conditioning_scale"]
SDXL_POOLED_DIM = 1280   # the pooled output of OpenCLIP-G


def controlnet_family(config) -> str:
    """"sd15" or "sdxl", from the text the ControlNet reads and what it takes
    beside it. Raises RuntimeError for anything else (SD 2, pooled text only...)."""
    extra = config.addition_embed_type
    if config.cross_attention_dim == 768 and extra is None:
        return "sd15"
    if config.cross_attention_dim == 2048 and extra == "text_time":
        return "sdxl"
    raise RuntimeError(
        f"This ControlNet is neither for SD 1.5 nor for SDXL (text width "
        f"{config.cross_attention_dim}, extra conditioning {extra})."
    )


def skip_connection_count(config) -> int:
    """Skip connections of the UNet this ControlNet was made for: the first
    convolution, each layer of each block, each downsampler (12 on SD 1.5)."""
    blocks = len(config.block_out_channels)
    per_block = config.layers_per_block
    layers = sum(per_block) if isinstance(per_block, (list, tuple)) else per_block * blocks
    return 1 + layers + (blocks - 1)


def output_names(skip_connections: int) -> list[str]:
    return [f"down_block_residual_{i}" for i in range(skip_connections)] + ["mid_block_residual"]


def dynamic_axes(outputs: list[str], sdxl: bool = False) -> dict[str, dict[int, str]]:
    """Batch, image size and text length are free. The control image is 8 times the
    latent; each correction has the size of its skip connection."""
    axes = {
        "latent": {0: "batch", 2: "height", 3: "width"},
        "timestep": {0: "batch"},
        "encoder_hidden_states": {0: "batch", 1: "text_len"},
        "control_image": {0: "batch", 2: "image_height", 3: "image_width"},
    }
    if sdxl:
        axes["text_embeds"] = {0: "batch"}
        axes["time_ids"] = {0: "batch"}
    for name in outputs:
        axes[name] = {0: "batch", 2: f"{name}_height", 3: f"{name}_width"}
    return axes


def write_controlnet_json(output_dir: str, model_type: str, skip_connections: int) -> None:
    data = {
        "kind": "controlnet",
        "type": model_type,
        "components": {"controlnet": {"onnx": "controlnet.onnx"}},
        "down_block_residuals": skip_connections,
    }
    with open(os.path.join(output_dir, "controlnet.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"  Saved controlnet.json  (type={model_type}, {skip_connections} skip connections)")


def export_controlnet(model_file: str, output_dir: str, *, resume: bool = False,
                      validate: bool = False, fp32: bool = False) -> None:
    check_dependencies(
        required=["torch", "diffusers", "transformers", "onnx", "onnxscript",
                  "onnxconverter_common"],
    )
    check_model_file(model_file)
    os.makedirs(output_dir, exist_ok=True)
    t_total = time.time()
    prepare_libraries_for_export("sd15")
    print("Loading ControlNet ...")
    # Its config (a small Hugging Face repo) comes from the local cache when it
    # is there, like the base model's config of a checkpoint.
    controlnet = load_single_file_pipeline(ControlNetModel, model_file, torch_dtype=torch.float32)
    assert_no_meta_tensors(controlnet, "controlnet")

    config = controlnet.config
    family = controlnet_family(config)
    sdxl = family == "sdxl"
    policy = SDXLExportPolicy() if sdxl else SD15ExportPolicy()
    print(f"  Family: {'SDXL' if sdxl else 'SD 1.5'}")
    if config.global_pool_conditions:
        raise RuntimeError("ControlNets with pooled corrections are not supported.")

    skip_connections = skip_connection_count(config)
    outputs = output_names(skip_connections)

    # Shipped in fp16, traced in fp32 and converted afterwards, like the SD 1.5
    # UNet (docs/50_export/export_overview.md): the same layers, so the same
    # risk in a half-precision trace, and an fp32 trace is far faster on the CPU.
    # The SDXL UNet is traced in fp16 instead, only to avoid a 10 GB fp32 file;
    # an SDXL ControlNet is at most half of that.
    # DEBUG ONLY: fp32=True keeps the fp32 graph (file twice as large), to compare
    # its outputs with PyTorch on a machine without a GPU ONNX Runtime.
    controlnet.to(torch.float32)
    dummy_latent = torch.randn(1, 4, 64, 64, dtype=torch.float32)
    dummy_timestep = torch.tensor([1], dtype=torch.float32)
    dummy_embeds = torch.randn(1, 77, config.cross_attention_dim, dtype=torch.float32)
    dummy_image = torch.rand(1, config.conditioning_channels, 512, 512, dtype=torch.float32)
    dummy_scale = torch.ones(1, dtype=torch.float32)
    if sdxl:
        dummy_pooled = torch.zeros(1, SDXL_POOLED_DIM, dtype=torch.float32)
        dummy_time_ids = torch.zeros(1, 6, dtype=torch.float32)
        wrapper = ControlNetXLWrapper(controlnet).eval()
        dummies = (dummy_latent, dummy_timestep, dummy_embeds, dummy_pooled, dummy_time_ids,
                   dummy_image, dummy_scale)
        inputs = INPUT_NAMES_SDXL
    else:
        wrapper = ControlNetWrapper(controlnet).eval()
        dummies = (dummy_latent, dummy_timestep, dummy_embeds, dummy_image, dummy_scale)
        inputs = INPUT_NAMES
    export_component_to_dir(
        output_dir,
        ExportComponentSpec(
            step_name="1/1  ControlNet",
            component_name="controlnet",
            filename="controlnet.onnx",
            model=wrapper,
            dummy_inputs=dummies,
            input_names=inputs,
            output_names=outputs,
            dynamic_axes=dynamic_axes(outputs, sdxl),
            exporter=policy.unet_exporter(),
            convert_to_fp16=not fp32,
            fix_resize_fp16=False,
            skip_if_complete=resume,
            validate=validate,
            release_after=(controlnet,),
        ),
    )
    del dummies, dummy_latent, dummy_timestep, dummy_embeds, dummy_image, dummy_scale
    gc.collect()

    write_controlnet_json(output_dir, policy.model_type, skip_connections)
    print(f"\nControlNet exported to {output_dir}  (total: {time.time() - t_total:.0f}s)")


# ── Entry point ───────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export an SD 1.5 or SDXL ControlNet to ONNX")
    parser.add_argument("model_file", help="Path to the ControlNet .safetensors file")
    parser.add_argument("--name", help="Output directory name (default: file stem)")
    parser.add_argument("--output-dir", help="Override output directory path")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip the export if its output files already exist (resume an interrupted export)",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Run ORT forward pass after the export to catch runtime errors (slow)",
    )
    parser.add_argument(
        "--fp32",
        action="store_true",
        help="DEBUG: keep the fp32 graph instead of converting it to fp16",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    name = args.name or os.path.splitext(os.path.basename(args.model_file))[0]
    out  = args.output_dir or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "models", "controlnet", name)
    try:
        export_controlnet(args.model_file, out, resume=args.resume,
                          validate=args.validate, fp32=args.fp32)
    except (FileNotFoundError, ImportError) as e:
        print(f"\n{e}", file=sys.stderr)
        sys.exit(1)
    except RuntimeError as e:
        print(f"\nExport failed: {e}", file=sys.stderr)
        sys.exit(1)
