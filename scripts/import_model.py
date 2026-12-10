"""
Unified model import entry point for ImageGenerator.

Usage:
    python import_model.py --input MODEL_FILE --output OUTPUT_DIR [--arch auto|sd15|sdxl]
    python import_model.py --input CONTROLNET_FILE --output OUTPUT_DIR --kind controlnet

Stdout protocol (C++ parent reads these lines to drive the progress UI):
    PROGRESS:analyzing
    PROGRESS:exporting_sd15   or   PROGRESS:exporting_sdxl   or   PROGRESS:exporting_controlnet
    PROGRESS:validating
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


# ── Output validation ─────────────────────────────────────────────────────────

SD15_REQUIRED = ["text_encoder.onnx", "unet.onnx", "vae_decoder.onnx", "vae_encoder.onnx", "model.json"]
SDXL_REQUIRED = ["text_encoder.onnx", "text_encoder_2.onnx", "unet.onnx", "vae_decoder.onnx", "vae_encoder.onnx", "model.json"]

def validate_output(output_dir: str, arch: str) -> None:
    required = SDXL_REQUIRED if arch == "sdxl" else SD15_REQUIRED
    missing = [f for f in required if not os.path.exists(os.path.join(output_dir, f))]
    missing += [
        f"{f}.data"
        for f in required
        if f.endswith(".onnx") and not os.path.exists(os.path.join(output_dir, f"{f}.data"))
    ]
    lora_weight_files = ["text_encoder_weights.safetensors", "unet_weights.safetensors"]
    if arch == "sdxl":
        lora_weight_files.append("text_encoder_2_weights.safetensors")
    missing += [
        f for f in lora_weight_files
        if not os.path.exists(os.path.join(output_dir, f))
    ]
    if missing:
        raise RuntimeError(f"Export incomplete - missing files: {', '.join(missing)}")


CONTROLNET_REQUIRED = ["controlnet.onnx", "controlnet.onnx.data", "controlnet.json"]

def validate_controlnet_output(output_dir: str) -> None:
    missing = [f for f in CONTROLNET_REQUIRED if not os.path.exists(os.path.join(output_dir, f))]
    if missing:
        raise RuntimeError(f"Export incomplete - missing files: {', '.join(missing)}")
    with open(os.path.join(output_dir, "controlnet.json"), encoding="utf-8") as f:
        data = json.load(f)
    if data.get("kind") != "controlnet" or not data.get("down_block_residuals"):
        raise RuntimeError("Export incomplete - controlnet.json does not describe a ControlNet")


# ── Capabilities block ────────────────────────────────────────────────────────

def _graph_has_dynamic_spatial(onnx_path: str, input_name: str = "latent") -> bool | None:
    """Return True iff <input_name>'s H/W dims (axes 2, 3) are dynamic in the graph.

    A dim is dynamic when it is symbolic (dim_param set) or unset; a concrete
    dim_value is static. Loads graph structure only (no tensor bytes). Returns
    None when the graph cannot be inspected (onnx missing / parse error / file
    absent); the caller (`_detect_hires_capable`) treats None as fail-closed.
    """
    if not os.path.exists(onnx_path):
        return None
    try:
        import onnx
    except ImportError:
        return None
    try:
        model = onnx.load_model(onnx_path, load_external_data=False)
    except Exception:
        return None

    def _is_dynamic(dim) -> bool:
        return bool(dim.dim_param) or not dim.HasField("dim_value")

    for inp in model.graph.input:
        if inp.name != input_name:
            continue
        dims = inp.type.tensor_type.shape.dim
        if len(dims) < 4:
            return False
        return _is_dynamic(dims[2]) and _is_dynamic(dims[3])
    return False


def _detect_hires_capable(output_dir: str, arch: str) -> bool:
    """Hires needs BOTH the UNet and VAE decoder to accept a larger-than-native
    latent, i.e. both exported with dynamic H/W axes.

    This is derived from the actual exported graphs (ground truth) rather than
    assumed from the architecture, so it is correct for any arch and any export
    variant: SD1.5 (always dynamic) reports True; a --static SDXL export reports
    False; the default (dynamic-spatial) SDXL export reports True automatically
    once both graphs carry the axes.

    If a graph cannot be probed, fail CLOSED (return False) and warn loudly. The
    old behaviour fell back to the arch heuristic (SD1.5 -> True), which would
    mislabel a pre-dynamic *static-VAE* SD1.5 import as hires-capable — the
    runtime would then hit a VAE input-shape error at hires time instead of
    presenting a cleanly disabled control. A wrong "capable" is far worse than a
    wrong "not capable", so an unprobeable graph is treated as not capable.
    """
    unet_dyn = _graph_has_dynamic_spatial(os.path.join(output_dir, "unet.onnx"))
    vae_dyn = _graph_has_dynamic_spatial(os.path.join(output_dir, "vae_decoder.onnx"))
    if unet_dyn is None or vae_dyn is None:
        unprobeable = []
        if unet_dyn is None:
            unprobeable.append("unet.onnx")
        if vae_dyn is None:
            unprobeable.append("vae_decoder.onnx")
        print(
            "VERIFY:warn:capability:could not probe dynamic H/W axes on "
            f"{', '.join(unprobeable)} (missing file, onnx import failure, or "
            "parse error) - defaulting hires_capable=False to avoid mislabelling "
            "a static-VAE model as hires-capable",
            flush=True,
        )
        return False
    return bool(unet_dyn and vae_dyn)


def _detect_pixel_hires_capable(output_dir: str) -> bool:
    """Pixel-mode hires re-encodes an UPSCALED image, so it additionally needs the
    VAE ENCODER to accept a larger-than-native image (dynamic H/W on its "image"
    input) — beyond what _detect_hires_capable checks (UNet + decoder).

    Derived from the exported encoder graph (ground truth), same mechanism and
    fail-closed policy as _detect_hires_capable: SD1.5 (encoder always dynamic) ->
    True; a --static (static-encoder) SDXL export -> False; the default dynamic-
    spatial SDXL export -> True once the encoder carries the axes. A model can be
    hires_capable (dynamic
    UNet + decoder) yet NOT pixel_hires_capable (static encoder): that is exactly
    the pre-dynamic-encoder SDXL case, which must run latent-mode hires. An
    unprobeable graph fails CLOSED (False) — a wrong "capable" makes the runtime
    hard-error at hires time instead of cleanly disabling the Pixel control.
    """
    enc_dyn = _graph_has_dynamic_spatial(
        os.path.join(output_dir, "vae_encoder.onnx"), input_name="image")
    if enc_dyn is None:
        print(
            "VERIFY:warn:capability:could not probe dynamic H/W axes on "
            "vae_encoder.onnx (missing file, onnx import failure, or parse error) "
            "- defaulting pixel_hires_capable=False",
            flush=True,
        )
        return False
    return bool(enc_dyn)


# ── LoRA compatibility ────────────────────────────────────────────────────────
# At generation time the C++ LoraInjector patches a layer only when (1) the ONNX
# graph stores it as a named EXTERNAL initializer and (2) the companion
# <component>_weights.safetensors holds a base weight under exactly that name,
# with the same element count. The export guarantees the files exist; this
# measures whether the names still line up (an exporter change that renames
# initializers, e.g. to onnx::MatMul_123, makes every layer miss silently).

# Share of a component's companion weights that must be usable. A healthy export
# sits near 1.0 and a renamed one near 0.0, so the exact value matters little.
LORA_MIN_USABLE = 0.5


def lora_components(arch: str) -> list[str]:
    """Components the runtime injects LoRA into (the VAE has no LoRA layers)."""
    names = ["text_encoder", "unet"]
    if arch == "sdxl":
        names.append("text_encoder_2")
    return names


def read_safetensors_shapes(path: str) -> dict[str, list[int]] | None:
    """{tensor name: shape} from a safetensors header (no tensor data, no deps).

    None when the file is missing or its header cannot be read.
    """
    try:
        with open(path, "rb") as f:
            raw = f.read(8)
            if len(raw) < 8:
                return None
            header_size = struct.unpack("<Q", raw)[0]
            if header_size == 0 or header_size > 512 * 1024 * 1024:
                return None
            header = json.loads(f.read(header_size).decode("utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(header, dict):
        return None
    shapes: dict[str, list[int]] = {}
    for name, entry in header.items():
        if name == "__metadata__" or not isinstance(entry, dict):
            continue
        shape = entry.get("shape")
        if isinstance(shape, list) and all(isinstance(d, int) for d in shape):
            shapes[name] = shape
    return shapes


def _external_initializer_shapes(onnx_path: str) -> dict[str, list[int]] | None:
    """{initializer name: dims} for the initializers stored as external data —
    the only ones the C++ side indexes. Graph structure only (no tensor bytes).
    None when the graph cannot be inspected."""
    if not os.path.exists(onnx_path):
        return None
    try:
        import onnx
        model = onnx.load_model(onnx_path, load_external_data=False)
    except Exception:
        return None
    return {
        init.name: list(init.dims)
        for init in model.graph.initializer
        if init.data_location == onnx.TensorProto.EXTERNAL
    }


def _elements(shape: list[int]) -> int:
    n = 1
    for d in shape:
        n *= d
    return n


def lora_overlap(companion: dict[str, list[int]],
                 initializers: dict[str, list[int]]) -> tuple[int, int]:
    """(usable, total): companion base weights that have a same-named external
    initializer with the same element count, out of all companion weights."""
    usable = sum(
        1 for name, shape in companion.items()
        if name in initializers and _elements(initializers[name]) == _elements(shape)
    )
    return usable, len(companion)


def lora_usable(usable: int, total: int) -> bool:
    return total > 0 and usable / total >= LORA_MIN_USABLE


def _detect_lora_compatible(output_dir: str, arch: str) -> bool:
    """True when LoRA injection can work on this export's UNet.

    The UNet decides: every LoRA targets it, and a text encoder that does not
    line up only loses that part of the adapter (warned, not fatal). Fails OPEN
    when a file cannot be inspected: a wrong "not compatible" hides a feature
    that probably works, and the user cannot turn it back on.
    """
    compatible = True
    for comp in lora_components(arch):
        companion = read_safetensors_shapes(
            os.path.join(output_dir, f"{comp}_weights.safetensors"))
        initializers = _external_initializer_shapes(os.path.join(output_dir, f"{comp}.onnx"))
        if companion is None or initializers is None:
            unreadable = f"{comp}_weights.safetensors" if companion is None else f"{comp}.onnx"
            print(
                f"VERIFY:warn:capability:could not inspect {unreadable} - "
                "LoRA compatibility of this component was not checked",
                flush=True,
            )
            continue
        usable, total = lora_overlap(companion, initializers)
        print(f"LoRA base weights usable for {comp}: {usable}/{total}", flush=True)
        if lora_usable(usable, total):
            continue
        if comp == "unet":
            print(
                f"VERIFY:warn:capability:only {usable}/{total} UNet base weights match "
                "an ONNX initializer by name and size - LoRA cannot be applied to this "
                "model (lora_compatible=False)",
                flush=True,
            )
            compatible = False
        else:
            print(
                f"VERIFY:warn:capability:only {usable}/{total} {comp} base weights match "
                "an ONNX initializer - LoRA will apply to the UNet only",
                flush=True,
            )
    return compatible


def verification_components(arch: str) -> list[str]:
    """The components verify_model.py runs a forward pass on, per architecture."""
    names = ["text_encoder"]
    if arch == "sdxl":
        names.append("text_encoder_2")
    return names + ["unet", "vae_decoder"]


def parse_verify_line(line: str) -> tuple[str, str] | None:
    """`VERIFY:<status>:<check>:<detail>` -> (check, status), else None."""
    if not line.startswith("VERIFY:"):
        return None
    parts = line.split(":", 3)
    if len(parts) < 3 or not parts[2]:
        return None
    return parts[2], parts[1]


def summarize_verification(checks: dict[str, str], arch: str) -> dict[str, str]:
    """What the smoke test really established, per component.

    Values: "ok" (ran and passed), "warn" (ran with a concern, or could not be
    executed - see the import log), "skipped" (deliberately not run, e.g. an fp16
    UNet without a GPU ONNX Runtime), "not_run" (the verifier never reported on
    it: crash, timeout, missing script).
    """
    status = {"ok": "ok", "warn": "warn", "skip": "skipped", "fail": "fail"}
    return {name: status.get(checks.get(name, ""), "not_run")
            for name in verification_components(arch)}


def write_capabilities(output_dir: str, arch: str,
                       verify_checks: dict[str, str] | None = None) -> None:
    """Extend model.json with a capabilities block after a successful export.

    This is the authoritative source of truth that the C++ pipeline reads to
    know what the model supports — VAE encoder availability and LoRA compatibility.
    Written only after validate_output() confirms all expected files exist.

    verify_checks is the {check: status} map collected from the verifier's
    VERIFY: lines; it becomes the "verification" block and decides "verified".
    """
    path = os.path.join(output_dir, "model.json")
    try:
        with open(path) as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        raise RuntimeError(
            f"model.json missing or corrupt before writing capabilities: {e}\n"
            f"Expected at: {path}"
        ) from e

    vae_encoder_available = os.path.exists(os.path.join(output_dir, "vae_encoder.onnx"))

    verification = summarize_verification(verify_checks or {}, arch)
    data["verification"] = verification

    data["capabilities"] = {
        "vae_encoder_available": vae_encoder_available,
        # Measured, not assumed: the UNet's companion base weights must line up
        # with its ONNX initializers (see _detect_lora_compatible).
        "lora_compatible":       _detect_lora_compatible(output_dir, arch),
        # Derived from the exported graphs, not the arch: hires needs the UNet AND
        # VAE decoder to both accept a larger-than-native latent (dynamic H/W).
        # SD1.5 always exports both dynamic → True. SDXL derives True from its
        # default (dynamic-spatial) export; a --static SDXL export → False.
        "hires_capable":         _detect_hires_capable(output_dir, arch),
        # Pixel-mode hires additionally needs a DYNAMIC-shape VAE encoder (it
        # re-encodes the upscaled image). Separate from hires_capable: an SDXL model
        # with a static encoder is hires_capable (latent mode) but NOT
        # pixel_hires_capable. SD1.5 (dynamic encoder) derives True automatically.
        "pixel_hires_capable":   _detect_pixel_hires_capable(output_dir),
        # True only when every component ran a forward pass and passed. A check
        # that was skipped (fp16 UNet without a GPU ONNX Runtime) or never ran
        # leaves this false; the "verification" block says which one.
        "verified":              all(v == "ok" for v in verification.values()),
    }

    with open(path, "w") as f:
        json.dump(data, f, indent=2)


# ── Verification (isolated subprocess) ────────────────────────────────────────

def run_verification(scripts_dir: str, output_dir: str, arch: str,
                     timeout: int = 900) -> tuple[int, dict[str, str]]:
    """Run verify_model.py in a fresh interpreter, relaying its VERIFY: lines.

    Returns (exit code, {check: status}). The exit code:
        0  — all hard checks passed (or only warnings)
        3  — a genuine hard failure (reject the import)
        other / negative — crash, OOM, timeout (inconclusive)
    The map holds the last status the verifier reported for each check; a check
    it never reached is absent.
    """
    import subprocess

    checks: dict[str, str] = {}
    script = os.path.join(scripts_dir, "verify_model.py")
    if not os.path.exists(script):
        print(f"VERIFY:warn:inference:verify_model.py not found at {script}", flush=True)
        return 0, checks  # nothing to run — don't block the import

    proc = subprocess.Popen(
        [sys.executable, script, "--output", output_dir, "--arch", arch],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip("\n")
            # Swallow the child's internal end markers; relay everything else so
            # the C++ parent sees the VERIFY: check lines and log output.
            if line in ("VERIFY:done", "VERIFY:rejected"):
                continue
            parsed = parse_verify_line(line)
            if parsed:
                checks[parsed[0]] = parsed[1]
            print(line, flush=True)
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        print("VERIFY:warn:inference:verification timed out", flush=True)
        return 124, checks
    except BaseException:
        # Interrupted (Ctrl+C, an error while relaying): never leave the
        # verifier running on its own with multi-GB models loaded.
        proc.kill()
        raise
    return proc.returncode, checks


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

    t0 = time.time()
    if arch == "sd15":
        print(f"PROGRESS:exporting_sd15", flush=True)
        from export_onnx_models import export_sd15
        export_sd15(model_file, output_dir, resume=resume, validate=False)
    elif arch == "sdxl":
        print(f"PROGRESS:exporting_sdxl", flush=True)
        from sdxl_export_onnx_models import export_sdxl
        # dynamic_spatial=True is the in-app default for SDXL: it exports the UNet +
        # VAE decoder with dynamic H/W axes (enabling hires), is far faster than the
        # static export (~2-3 min vs ~1 h — the UNet/decoder trace at a tiny latent
        # instead of full 1024), and produces identical output at native 1024.
        # hires_capable is then derived true from the graphs. emit_fp32_hedge=False:
        # the in-app model is lean fp16-only (fp16 validated stable; no in-app swap
        # mechanism to use the ~200 MB spare).
        export_sdxl(model_file, output_dir, resume=resume, validate=False,
                    dynamic_spatial=True, emit_fp32_hedge=False)
    else:
        print(f"ERROR:Unknown architecture '{arch}'", flush=True)
        sys.exit(1)

    print("PROGRESS:validating", flush=True)
    validate_output(output_dir, arch)

    # Inference smoke test — proves the exported graphs actually run and produce
    # finite, prompt-sensitive output. Gates registration: a model that fails
    # here (e.g. text-encoder attention collapse) is never added to the registry.
    #
    # Run it in a *separate* process from this one. The export above imported
    # torch and loaded a full pipeline; loading the multi-GB ONNX models for
    # verification on top of that resident memory can OOM-kill the process. A
    # fresh interpreter (ORT + numpy only) is both lighter and crash-isolated:
    # if it dies we treat verification as inconclusive rather than failing an
    # otherwise-clean export.
    print("PROGRESS:verifying", flush=True)
    rc, verify_checks = run_verification(scripts_dir, output_dir, arch)
    if rc == 3:
        print(
            "ERROR:Model failed inference verification - see VERIFY:fail lines "
            "above. The export produced files but they do not run correctly.",
            flush=True,
        )
        sys.exit(1)
    elif rc != 0:
        # Crash / OOM / timeout inside the isolated verifier — not a proven defect.
        # Import the model but flag that the full inference check did not complete.
        print(
            f"VERIFY:warn:inference:verification did not complete on this machine "
            f"(exit {rc}) - imported without full inference check",
            flush=True,
        )

    write_capabilities(output_dir, arch, verify_checks)

    elapsed = time.time() - t0
    print(f"Import complete in {elapsed:.0f}s", flush=True)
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
    parser = argparse.ArgumentParser(description="Import a safetensors model into ONNX format")
    parser.add_argument("--input",  required=True, help="Path to .safetensors checkpoint")
    parser.add_argument("--output", required=True, help="Output directory for ONNX files")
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
        help="Skip components whose output files already exist (resume an interrupted export)",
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
