"""
Exporting one component from its description (ExportComponentSpec), and what
the SD 1.5 and SDXL exports share on top of it: model.json, the LoRA base
weights, the VAE wrappers.
"""
from __future__ import annotations

import gc
import json
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch

import export_console  # noqa: F401  (console set up on import)
from export_trace import onnx_export, validate_with_ort
from export_graph_fixes import convert_graph_to_fp16, fix_fp16_graph, simplify_with_onnxsim
from export_files import (
    COMPLETE_SUFFIX,
    cleanup_stale_component_files,
    consolidate_external_data,
    verify_export,
)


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
    which match the ONNX initializer names produced by the legacy tracer with
    ``do_constant_folding=False`` (export_trace.py).  The C++ ``LoraInjector`` uses an exact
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
    """Collect what is no longer referenced, after a component's export.

    It cannot release `objs` itself: the pipeline still holds them. They go when
    the frame drops the pipeline's parts (export_family, ExportStep.drop) and at
    its own collection; this one takes what the trace left behind.
    """
    del objs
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


SEQ_LEN = 77   # the tokens of a CLIP prompt


def make_text_encoder_spec(
    *,
    step_name: str,
    component_name: str,
    model: torch.nn.Module,
    vocab_size: int,
    output_names: list[str],
    release_after: tuple[Any, ...] = (),
) -> ExportComponentSpec:
    """A CLIP text encoder: the token ids in, a free batch, its weights saved for LoRAs."""
    return ExportComponentSpec(
        step_name=step_name,
        component_name=component_name,
        filename=f"{component_name}.onnx",
        model=model,
        dummy_inputs=(torch.randint(0, vocab_size, (1, SEQ_LEN), dtype=torch.int64),),
        input_names=["input_ids"],
        output_names=output_names,
        dynamic_axes={name: {0: "batch"} for name in ["input_ids", *output_names]},
        export_lora_weights=True,
        release_after=release_after,
    )


def make_vae_decoder_spec(
    *,
    step_name: str,
    vae,
    dummy_latent: torch.Tensor,
    exporter: str,
    component_name: str = "vae_decoder",
    dynamic_axes: dict[str, dict[int, str]] | None = None,
    fix_fp32_constants: bool = False,
    fix_resize_fp16: bool = False,
    simplify: bool = False,
) -> ExportComponentSpec:
    return ExportComponentSpec(
        step_name=step_name,
        component_name=component_name,
        filename=f"{component_name}.onnx",
        model=VAEDecoderWrapper(vae).eval(),
        dummy_inputs=(dummy_latent,),
        input_names=["latent"],
        output_names=["image"],
        dynamic_axes=dynamic_axes,
        exporter=exporter,
        fix_fp32_constants=fix_fp32_constants,
        fix_resize_fp16=fix_resize_fp16,
        simplify=simplify,
    )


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
