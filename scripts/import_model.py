"""
Unified model import entry point for ImageGenerator.

Usage:
    python import_model.py --input MODEL_FILE --output OUTPUT_DIR [--arch auto|sd15|sdxl]
    python import_model.py --input CONTROLNET_FILE --output OUTPUT_DIR --kind controlnet

A checkpoint is converted to the folder the engine reads (engine/convert/checkpoint.py);
a ControlNet is still exported to ONNX (export_controlnet.py) until the engine
runs them.

Stdout protocol (C++ parent reads these lines to drive the progress UI):
    PROGRESS:analyzing
    PROGRESS:converting       or   PROGRESS:exporting_controlnet
    PROGRESS:validating       (a ControlNet only)
    PROGRESS:done
    ERROR:<human-readable message>

All other stdout/stderr lines are treated as log output by the C++ parent.
"""
import argparse
import json
import os
import struct
import sys
import time

# ── Architecture detection (no external deps) ─────────────────────────────────

def detect_arch(model_file: str) -> str:
    """Detect SD1.5 vs SDXL by scanning the safetensors JSON header."""
    try:
        with open(model_file, "rb") as f:
            raw = f.read(8)
            if len(raw) < 8:
                return "unknown"
            header_size = struct.unpack("<Q", raw)[0]
            if header_size == 0 or header_size > 512 * 1024 * 1024:
                return "unknown"
            header = f.read(header_size).decode("utf-8", errors="replace")
        if "conditioner.embedders.1." in header:
            return "sdxl"
        if "model.diffusion_model." in header or "cond_stage_model." in header:
            return "sd15"
        return "unknown"
    except OSError as e:
        print(f"ERROR:Could not read file for arch detection: {e}", flush=True)
        return "unknown"


# ── The record of the source file ─────────────────────────────────────────────

def write_source_record(model_file: str, output_dir: str) -> None:
    """`import_source.json`: which file this folder was exported from (its size
    and SHA-256), so that the app's import dialog recognises the file and does
    not export it again. The app writes the record itself before it starts
    this script: one that is there is left as it is. `mtime` is for information
    (the app compares the hash)."""
    path = os.path.join(output_dir, "import_source.json")
    if os.path.exists(path):
        return
    import hashlib
    digest = hashlib.sha256()
    with open(model_file, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            digest.update(chunk)
    record = {
        "size": os.path.getsize(model_file),
        "mtime": int(os.path.getmtime(model_file)),
        "path": os.path.abspath(model_file),
        "sha256": digest.hexdigest(),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    print(f"Source record written: {record['sha256']}", flush=True)


# ── ControlNet output validation ──────────────────────────────────────────────

CONTROLNET_REQUIRED = ["controlnet.onnx", "controlnet.onnx.data", "controlnet.json"]

def validate_controlnet_output(output_dir: str) -> None:
    missing = [f for f in CONTROLNET_REQUIRED if not os.path.exists(os.path.join(output_dir, f))]
    if missing:
        raise RuntimeError(f"Export incomplete - missing files: {', '.join(missing)}")
    with open(os.path.join(output_dir, "controlnet.json"), encoding="utf-8") as f:
        data = json.load(f)
    if data.get("kind") != "controlnet" or not data.get("down_block_residuals"):
        raise RuntimeError("Export incomplete - controlnet.json does not describe a ControlNet")


# ── Main ──────────────────────────────────────────────────────────────────────

def run_import(model_file: str, output_dir: str, arch: str, resume: bool = False) -> None:
    # The scripts live in the same directory as this file.
    scripts_dir = os.path.dirname(os.path.abspath(__file__))
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)

    print("PROGRESS:analyzing", flush=True)

    if arch == "auto":
        print(f"Detecting architecture for: {os.path.basename(model_file)}", flush=True)
        arch = detect_arch(model_file)
        print(f"Detected: {arch}", flush=True)
        if arch == "unknown":
            print(
                "ERROR:Could not detect model architecture. "
                "Re-run with --arch sd15 or --arch sdxl.",
                flush=True,
            )
            sys.exit(1)

    os.makedirs(output_dir, exist_ok=True)
    write_source_record(model_file, output_dir)

    # The checkpoint becomes the folder the engine reads (engine/convert/checkpoint.py):
    # each part checked as it is saved, model.json written last. Nothing is run
    # here, so there is no "verifying" step: that the model makes an image is
    # checked where it runs.
    t0 = time.time()
    print("PROGRESS:converting", flush=True)
    import app_root  # noqa: F401  (the engine package on the path)
    from engine.convert.checkpoint import convert_checkpoint
    convert_checkpoint(model_file, output_dir, arch, resume=resume)

    print(f"Import complete in {time.time() - t0:.0f}s", flush=True)
    print("PROGRESS:done", flush=True)


def run_controlnet_import(model_file: str, output_dir: str, resume: bool = False) -> None:
    """A ControlNet: one component, no model.json and no inference check (the
    verifier knows only full models). The export script refuses what the app
    cannot run (an SDXL ControlNet, pooled corrections) with its own sentence."""
    scripts_dir = os.path.dirname(os.path.abspath(__file__))
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)

    print("PROGRESS:analyzing", flush=True)
    os.makedirs(output_dir, exist_ok=True)
    write_source_record(model_file, output_dir)

    t0 = time.time()
    print("PROGRESS:exporting_controlnet", flush=True)
    from export_controlnet import export_controlnet
    export_controlnet(model_file, output_dir, resume=resume, validate=False)

    print("PROGRESS:validating", flush=True)
    validate_controlnet_output(output_dir)

    print(f"Import complete in {time.time() - t0:.0f}s", flush=True)
    print("PROGRESS:done", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Import a safetensors checkpoint or ControlNet")
    parser.add_argument("--input",  required=True, help="Path to .safetensors checkpoint")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument(
        "--arch",
        default="auto",
        choices=["auto", "sd15", "sdxl"],
        help="Model architecture (default: auto-detect)",
    )
    parser.add_argument(
        "--kind",
        default="model",
        choices=["model", "controlnet"],
        help="What the file is: a full checkpoint (default) or a ControlNet",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Keep the parts the output directory already holds (an import that was stopped)",
    )
    return parser.parse_args()


def error_line(e):
    """The text of `e` on one line: the app reads the ERROR: line alone and
    sends the lines after it to the log only, so a message of several lines
    (export_step, verify_export, check_dependencies...) would reach the dialog
    as its first line."""
    return " ".join(str(e).split()) or e.__class__.__name__


if __name__ == "__main__":
    args = parse_args()
    try:
        if args.kind == "controlnet":
            run_controlnet_import(args.input, args.output, resume=args.resume)
        else:
            run_import(args.input, args.output, args.arch, resume=args.resume)
    except (FileNotFoundError, ImportError) as e:
        print(f"ERROR:{error_line(e)}", flush=True)
        sys.exit(1)
    except RuntimeError as e:
        print(f"ERROR:{error_line(e)}", flush=True)
        sys.exit(1)
    except KeyboardInterrupt:
        print("ERROR:Import cancelled.", flush=True)
        sys.exit(1)
    except Exception as e:
        # Net under the typed handlers: an unexpected exception type must never
        # reach the C++ modal as a bare traceback. Emit one clean, single-line
        # ERROR: on stdout (what the modal parses) and send the full traceback to
        # stderr (captured into the log, not shown as the status message).
        import traceback
        msg = error_line(e)
        if "CERTIFICATE_VERIFY_FAILED" in msg:
            # The raw text is a 300-character MaxRetryError with the cause at
            # the very end; say what happened and what gets past it.
            print("ERROR:A download failed: the HTTPS certificate could not be "
                  "verified (an antivirus or proxy intercepting HTTPS?). If the "
                  "model config is already cached, start the app with "
                  "HF_HUB_OFFLINE=1.", flush=True)
        else:
            print(f"ERROR:Unexpected error during import: {msg}", flush=True)
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)
