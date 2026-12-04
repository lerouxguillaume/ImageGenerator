"""
Changes made to an exported graph: conversion to fp16, the fp16 fixes,
simplification. No torch here.
"""
from __future__ import annotations

import os
import time
from typing import Any

import export_console  # noqa: F401  (console set up on import)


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
