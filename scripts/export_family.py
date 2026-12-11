"""
The frame the SD 1.5 and the SDXL exports share: the checks, the load, one
component after the other, model.json. What differs between the two families
is in their own files (export_onnx_models.py, sdxl_export_onnx_models.py): the
list of their steps, and for each step a function that makes its description
when its turn comes, because the float type a part is cast to and the order of
those casts are part of what is exported.
"""
from __future__ import annotations

import gc
import os
import sys
import time
from dataclasses import dataclass, replace
from typing import Any, Callable

from export_env import (
    assert_no_meta_tensors,
    check_dependencies,
    check_model_file,
    load_single_file_pipeline,
    prepare_libraries_for_export,
)
from export_common import ExportComponentSpec, export_component_to_dir, write_model_json


@dataclass(frozen=True)
class ExportStep:
    # Makes the component's description from the loaded pipeline, with a
    # step_name that is only its title ("UNet"): the frame numbers it.
    build: Callable[[Any], ExportComponentSpec]
    # The parts of the pipeline that are dropped once the component is written.
    drop: tuple[str, ...] = ()
    # False: a spare file, written but absent from model.json, and numbered
    # after the step it comes before ("4a/5").
    registered: bool = True


def export_family(model_file: str, output_dir: str, *, policy, pipeline_class, torch_dtype,
                  loading: str, required: list[str], parts: tuple[str, ...],
                  steps: list[ExportStep], resume: bool, validate: bool,
                  prepare: Callable[[Any], None] | None = None) -> None:
    """Exports a checkpoint to `output_dir`, one component per step, in order.

    `parts`: the parts of the pipeline checked for real weights after the load.
    `prepare`: what is done to the pipeline once, before the first step.
    `resume` and `validate` go to every step."""
    check_dependencies(required=required)
    check_model_file(model_file)
    os.makedirs(output_dir, exist_ok=True)
    t_total = time.time()
    prepare_libraries_for_export(policy.model_type)
    print(loading)
    pipe = load_single_file_pipeline(pipeline_class, model_file, torch_dtype=torch_dtype)
    for part in parts:
        assert_no_meta_tensors(getattr(pipe, part), part)
    vae_scaling_factor = float(pipe.vae.config.scaling_factor)
    if prepare:
        prepare(pipe)

    total = sum(1 for step in steps if step.registered)
    exported = []
    for step in steps:
        spec = step.build(pipe)
        number = f"{len(exported) + 1}/{total}" if step.registered else f"{len(exported) + 1}a/{total}"
        spec = replace(spec, step_name=f"{number}  {spec.step_name}",
                       skip_if_complete=resume, validate=validate)
        component = export_component_to_dir(output_dir, spec)
        if step.registered:
            exported.append(component)
        for part in step.drop:
            setattr(pipe, part, None)
        del spec
        gc.collect()

    write_model_json(output_dir, policy.model_type, exported, vae_scaling_factor)
    print(f"\nAll models exported to {output_dir}  "
          f"(total: {time.time() - t_total:.0f}s)")


def default_output_dir(args, *subfolders: str) -> str:
    """Where a script run by hand writes: --output-dir, else models/[subfolders/]<name>
    next to scripts/, <name> being --name or the checkpoint's file name."""
    if args.output_dir:
        return args.output_dir
    name = args.name or os.path.splitext(os.path.basename(args.model_file))[0]
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", *subfolders, name)


def run_cli(export: Callable[[], None]) -> None:
    """Runs an export started by hand: its failure is one message and exit code 1."""
    try:
        export()
    except (FileNotFoundError, ImportError) as e:
        print(f"\n{e}", file=sys.stderr)
        sys.exit(1)
    except RuntimeError as e:
        print(f"\nExport failed: {e}", file=sys.stderr)
        sys.exit(1)
