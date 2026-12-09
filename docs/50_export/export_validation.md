# Export & Import Validation

Validation happens in **two layers** after an export completes. Both run inside
`scripts/import_model.py` during the import pipeline; the second layer gates
registration (see `docs/55_import/import_pipeline.md`).

---

# Layer 1 — file / structure validation

`import_model.py::validate_output()` — cheap, no inference.

Detects:
- missing component files (`*.onnx`, `*.onnx.data`) for the arch
- missing per-component LoRA weight sidecars
- (during per-component export) dtype mismatch and invalid graph structure via a
  dummy ORT forward pass (`validate_with_ort` in `export_trace.py`)

This proves the files exist and load — it does **not** prove they produce useful
output.

---

# Layer 2 — inference smoke test (`scripts/verify_model.py`)

`PROGRESS:verifying` phase. Loads the exported components in ONNX Runtime (CPU)
and runs a real end-to-end pass. Arch-aware (sd15 / sdxl); reads each session's
own input metadata so it feeds the exact dtype/shape the graph expects (no
hard-coded fp16/fp32).

The text encoders are run as the app runs them: token ids only, and all ones on the
`attention_mask` input of the exports that still have one (never zeros on the padding).

| Check | Gate | Catches |
|---|---|---|
| `text_encoder` finite + two different prompts diverge (cosine < 0.9995) | **hard** | fp16 attention collapse (all prompts → identical embeddings, CFG dead) |
| `text_encoder_2` (SDXL) same | **hard** | same, on OpenCLIP-G |
| `unet` single forward is finite | **hard** if it runs | fp16 overflow producing NaN/Inf latents |
| `vae_decoder` finite + non-degenerate variance | **hard** on NaN | dead/constant VAE |

### Execution model — isolation, CPU/GPU gating

- `verify_model.py` runs in a **separate process** spawned by `import_model.py`
  (`run_verification`), not in-process. The export step loaded torch + a full
  pipeline; loading the multi-GB ONNX on top of that resident memory can OOM-kill
  the process. A fresh interpreter (ORT + numpy only) is lighter and crash-isolated.
- Exit codes: `0` = pass, `3` = genuine hard failure (reject import), anything
  else (signal / OOM / access violation / timeout) = **inconclusive → import
  proceeds with a warning**. This is why a verifier crash never blocks a clean
  export.
- The **text-encoder** check runs on the **CPU** EP (fp32, always safe) and is the
  hard gate.
- The **UNet/VAE forward** passes run **only when a GPU ORT provider is present**
  (`CUDA` / `DirectML` / `ROCm`). On a CPU-only `onnxruntime` build they are
  **skipped** (`VERIFY:skip`), because the CPU EP can hard-crash on fp16 UNet
  graphs (access violation). The CUDA state of the import environment has
  `onnxruntime-gpu` (docs/55_import/import_pipeline.md, "The two states").
- **The provider a session got is read, not the one asked for**
  (`_gpu_provider_of`, from `sess.get_providers()`). ONNX Runtime opens a session
  on the processor, with a log line and no error, when the CUDA libraries cannot
  be loaded. A check that asked for the card and got the processor is **skipped**
  with that reason (`… the card was asked for and the session opened on the
  processor`) and not run: it would be the fp16 graph on the CPU EP. A pure-fp32
  VAE decoder is then run in a session opened for the processor. The `ok` line of
  the UNet names the provider it ran on.
- **The CUDA libraries are preloaded once, before the first session**
  (`_preload_cuda_libraries`, `onnxruntime.preload_dlls()`), when the package has
  the CUDA provider. The verifier runs in a Python where torch is not imported;
  without the call, on Windows, a session finds those libraries only on a
  computer that has a CUDA of its own on `PATH`. With it, the ones inside the
  torch package are used. Not called in a package without the CUDA provider
  (not tried there).
- **Exception: a pure-fp32 VAE decoder is checked on CPU too.** The verifier
  reads the ONNX proto (no session, no weights) and, when no input, output or
  initializer is float16 — the SD1.5 decoder, exported in fp32 — runs it on the
  CPU EP at BASIC graph optimisation. An fp16 decoder is still skipped without a
  GPU provider (`… (fp16 VAE)`).
- The decoder is run twice on the same random latent: at unit scale (NaN → **hard**
  fail) and at ×6, the magnitude the pipeline really feeds it after dividing by the
  scaling factor (NaN → `VERIFY:warn`, "some seeds may fail to decode" — the fp16
  overflow that produced black / failed images before the fp32 decoder).

Near-identical cond/uncond or low prompt separation warn rather than fail.

`verify_model()` returns `False` if any **hard** check failed; `import_model.py`
then emits `ERROR:` and exits `3`, so the model is **never added to the
registry**.

## Protocol

Each check emits one line consumed by the C++ `ModelImporter`:

```
VERIFY:ok:<check>:<detail>      passed
VERIFY:warn:<check>:<detail>    non-fatal
VERIFY:skip:<check>:<detail>    not run (e.g. no GPU ORT for fp16 UNet/VAE)
VERIFY:fail:<check>:<detail>    fatal — import rejected
```

The modal renders these as a colour-coded verification list.

`import_model.py` (`run_verification`) also collects the last status of each
component check and persists it as the `verification` block of `model.json`;
`capabilities.verified` is true only when every component is `ok`. A skipped or
never-run UNet check therefore leaves the model registered but **not** marked
verified — see `docs/55_import/import_pipeline.md` (Capabilities block).

---

# Why a real forward pass

File checks cannot see the two failure modes we have actually hit:

1. **Attention collapse** — an fp16 CLIP encoder run natively in fp16 maps every
   prompt to nearly the same embedding. Files are all present and load fine; the
   model is useless. Only a divergence probe between two different prompts
   catches it. (Fix: export text encoders in fp32 — see
   `docs/50_export/sdxl_fp16_fixes.md`.)
2. **fp16 UNet overflow** — a bad export produces NaN/Inf on the first denoise
   step. A single real forward surfaces it.
