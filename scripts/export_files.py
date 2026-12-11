"""
The files of one exported component: stale files, the single weight file,
the checks on the result, the completion marker. No torch here.
"""
from __future__ import annotations

import os
from typing import Any

import export_console  # noqa: F401  (console set up on import)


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
        for (offset, length, tensor_name), (next_offset, _, next_name) in zip(items, items[1:], strict=False):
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
