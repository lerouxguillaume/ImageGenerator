"""
Tracing a torch module to an ONNX file, and running the file back through
ONNX Runtime with the inputs of the trace.
"""
from __future__ import annotations

import os
import time
from typing import Any

import torch

import export_console  # noqa: F401  (console set up on import)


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
    # The legacy tracer names each weight by its PyTorch path (unet.down_blocks...),
    # the names the LoRA merge looks up (LoraInjector, AddExternalInitializers),
    # as long as the caller leaves do_constant_folding off: folding turns a
    # weight.T into a new, nameless constant. The weights are not graph inputs
    # (keep_initializers_as_inputs=False): as inputs, ONNX Runtime prints a
    # warning for each one at every session it makes and cannot optimize them
    # as constants. They were inputs from 2026-04-08 (14c66a4, which credited
    # the names to that flag while it was the folding turned off that kept them)
    # to 2026-12-14. The UNet's ControlNet inputs, which must be both an input and
    # an initializer, are added by the app at load (OnnxControlInputs), not here.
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
        keep_initializers_as_inputs=False,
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
    for name, tensor in zip(input_names, inputs, strict=False):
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
