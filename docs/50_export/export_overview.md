# Export Pipeline

Converts Stable Diffusion models to ONNX for use with ONNX Runtime.

---

# Scripts

| Script | Purpose |
|---|---|
| `scripts/import_model.py` | **Unified in-app entry point** — auto-detects arch and delegates to the scripts below; emits `PROGRESS:` protocol for the C++ import pipeline |
| `scripts/export_onnx_models.py` | Full SD 1.5 export (text encoder + UNet + VAE decoder + VAE encoder) |
| `scripts/sdxl_export_onnx_models.py` | Full SDXL export (2× text encoders + UNet + VAE decoder + VAE encoder) |
| `scripts/export_vae_encoder.py` | Retrofit: add or replace `vae_encoder.onnx` in an older existing model directory |
| `scripts/patch_unet_resize.py` | Retrofit: fix fp16 Resize nodes in an already-exported directory |
| `scripts/validate_dynamic_sdxl.py` | Standalone GPU-box validator for a dynamic-spatial SDXL export (see Rules) |
| `scripts/export_controlnet.py` | SD 1.5 ControlNet export (one component, `controlnet.onnx` + `controlnet.json`). Called through `import_model.py --kind controlnet` when a ControlNet file is given to the Import dialog (docs/55_import/import_pipeline.md); standalone for debug |

`import_model.py` is the only script the application calls directly. The per-architecture scripts are invoked through it and should not be called directly when using the in-app import flow.

The export scripts share these modules (split out of `export_common.py` on 2026-12-04, no change of behaviour: an SD 1.5 import gives the same files byte for byte):

| Module | What it holds |
|---|---|
| `scripts/export_common.py` | Exporting one component from its description: `ExportComponentSpec`, `export_component_to_dir()` (trace, single weight file, fp16 conversion, graph fixes, checks, completion marker), `model.json`, the LoRA base weights, the VAE wrappers |
| `scripts/export_env.py` | Before a trace: dependency and file checks, the patches applied to the libraries, loading a checkpoint |
| `scripts/export_policy.py` | What differs between families: free axes, exporter and graph fixes per component (`SD15ExportPolicy`, `SDXLExportPolicy`) |
| `scripts/export_trace.py` | `onnx_export()` (legacy tracer or dynamo) and `validate_with_ort()` |
| `scripts/export_graph_fixes.py` | `convert_graph_to_fp16()`, `fix_fp16_graph()`, `simplify_with_onnxsim()`. No torch |
| `scripts/export_files.py` | Stale files, `consolidate_external_data()`, `check_external_data_layout()`, `verify_export()`, the completion marker. No torch |
| `scripts/export_console.py` | Console output that replaces a character it cannot encode; imported by every module above |

**ControlNet export (2026-12-04; the app runs its output from the headless flags, docs/10_pipeline/controlnet.md, and calls the script through `import_model.py --kind controlnet`).** `export_controlnet.py` loads a single-file SD 1.5 ControlNet and exports it through `export_component_to_dir()`, traced in fp32 and converted to fp16 like the SD 1.5 UNet. Inputs: `latent`, `timestep`, `encoder_hidden_states` (as the UNet, text length free), `control_image` (`[batch, 3, 8 x latent height, 8 x latent width]`, values 0 to 1) and `conditioning_scale` (`[1]`, the strength, applied inside the graph). Outputs: `down_block_residual_0` .. `11` and `mid_block_residual`, in the order of the UNet's skip connections. `controlnet.json` records the family and the number of skip connections. Checked with `control_v11p_sd15_canny`: the export takes under 30 s on the Linux box, and an fp32 copy (`--fp32`, debug) gives PyTorch's 13 outputs to 2e-6 on another image size, batch, text length and strength than the trace. The fp16 graph runs in the app on the GPU (docs/10_pipeline/controlnet.md). Not checked: Windows.

**SDXL ControlNets (2026-12-04, evening).** The same script exports them: the family is read from the ControlNet's configuration (`controlnet_family()`: text width 768 without extra conditioning = SD 1.5, 2048 with `text_time` = SDXL; anything else is refused). An SDXL ControlNet takes two more inputs, `text_embeds` (`[batch, 1280]`) and `time_ids` (`[batch, 6]`), those of the SDXL UNet, and gives `down_block_residual_0` .. `8` and `mid_block_residual`. It is traced in fp32 and converted, like the SD 1.5 one (the SDXL UNet is traced in fp16 only to avoid a 10 GB fp32 file; a ControlNet is at most half of that). diffusers recognises the three shapes published by its team (`controlnet-canny-sdxl-1.0`, `-mid`, `-small`) from the tensors and fetches the matching configuration; a ControlNet of another shape would be loaded with the wrong one and fail. Checked on the Linux box: the mid-size one (545 MB) exports in 34 s with a peak of 5 GB of memory, the full-size one (2.5 GB) in 124 s with a peak of 12 GB; an fp32 copy of the mid-size one gives PyTorch's 10 outputs to 8e-5 (on values of 0.2 to 4.6) on another image size, batch, text length and strength than the trace, and they change with the pooled text. Not checked: the small one, Windows. The first export of a ControlNet fetches its small config from Hugging Face, like the first import of a checkpoint.

The two modules without torch, and the parts of `import_model.py` that need no export, have tests on small hand-made graphs (`tests/scripts/`, see docs/00_overview/build_system.md).

---

# Outputs

Each full export produces per component:
- `.onnx` — graph structure
- `.onnx.data` — weight tensor sidecar (single consolidated file)
- `_weights.safetensors` — LoRA base weights (text encoder + UNet only). Holds the 2-D parameters (linear layers, embeddings) and, on SD 1.5, the attention blocks' 1×1-convolution `proj_in` / `proj_out` weights (`_is_lora_base_weight`). Models exported before that addition lack the `proj_in` / `proj_out` entries: those 32 UNet layers are then read from `unet.onnx.data` instead, like the convolution weights a LoCon patches, which are never in this file (docs/30_lora/lora_matching.md)

Full exports include `vae_encoder.onnx` and `vae_encoder.onnx.data` by default so img2img is available immediately. `export_vae_encoder.py` remains only as a retrofit tool for older model directories.

---

# Adding the VAE encoder to an existing model

Use the retrofit script only for model directories exported before the default pipeline included `vae_encoder.onnx`:

```bash
# SD 1.5
python scripts/export_vae_encoder.py models/my_model checkpoints/my_model.safetensors

# SDXL
python scripts/export_vae_encoder.py models/my_sdxl_model checkpoints/sdxl.safetensors

# Re-export (overwrite)
python scripts/export_vae_encoder.py models/my_model checkpoints/my_model.safetensors --force
```

The script auto-detects SD1.5 vs SDXL from `model.json`.  All other files in the model directory are left untouched.

---

# Additional CLI knobs (standalone export scripts)

These flags exist on `export_onnx_models.py` / `sdxl_export_onnx_models.py` for
manual/standalone use. The in-app import never passes them (it calls the export
functions directly), so they are documented here rather than in the import flow:

| Flag | Script(s) | Effect |
|---|---|---|
| `--optimize-memory` | SDXL | Turns on attention slicing — lower peak RAM, slower export. For machines that OOM on the default fast path. |
| `--simplify-vae` | SDXL | Runs `onnxsim` on `vae_decoder.onnx` after export (slower; rarely needed). |
| `--output-dir` | both | Override the output directory path (default: `../models/<name>`). |
| `--validate` | both | Run a full ORT CPU forward pass after **each** component export to catch dtype/shape errors early. Slow on large models; a debugging aid. |

**Text encoders take `input_ids` only.** The SD 1.5 and SDXL text encoders are exported without an `attention_mask` input: Stable Diffusion never masks the padding for CLIP (docs/10_pipeline/pipeline_orchestration.md). Exports made between May and December 2026 have that input; the runtime and `verify_model.py` feed it with ones, so they need no re-import.

**SD 1.5 UNet: traced in fp32, converted to fp16 after the export.** `export_sd15` moves the UNet to fp32 for the trace, then `convert_graph_to_fp16` (`export_graph_fixes.py`, `ExportComponentSpec.convert_to_fp16`) converts the graph and its weights with `onnxconverter-common`: inputs, outputs and initializers become fp16, initializer names are unchanged, `Resize` stays in fp32 between Casts (the converter's default block list, so `fix_resize_fp16` is not applied on top), and the graph's own `Cast(to=FLOAT)` nodes are retargeted to fp16 first (the converter leaves them, and ONNX Runtime then rejects the graph). No forward pass is run. `unet_weights.safetensors` is written in fp16 from the fp32 model. Reason: speed. Tracing the UNet in half precision on the CPU made an SD 1.5 import take about 9 minutes; the fp32 trace converted afterwards takes about 1.5 and gives the fp32 images at fp16 speed (checked Dec 2026 on `dreamshaper_8`, Linux CUDA: plain, LoRA 192/192 layers, hires x2). The conversion holds the weights in memory once (import peak about 9 GB of RAM on Linux, 13.6 GB measured on Windows). This change was first believed to cure the formless `dreamshaper_8` and all-NaN `toonyou_beta6` exports; it does not, those came from damaged weight files (below). A variant that also kept `InstanceNormalization` / `LayerNormalization` in fp32 crashed ONNX Runtime 1.24.4 at session load and is not used. SDXL is unchanged (still traced in fp16).

**Weight files damaged by `onnx` 1.21.0 on Windows.** `onnx` 1.21.0 reopened the `.onnx.data` file in text mode for each tensor it wrote; on Windows the C runtime then removed a trailing `0x1A` byte (Ctrl-Z), the next tensor was appended one byte early, and the previous tensor read its last byte from it: one wrong weight per affected tensor, about 1% of fp16 tensors. Imports reported success. Depending on which weight was hit the model looked fine (`perfectdeliberate_v5SD15`, 6 tensors), gave formless images (`dreamshaper_8`) or NaN (`toonyou_beta6`); SD 1.5 UNets and VAE encoders were affected, the SDXL exports on the share were not, and Linux never is. Found in QA pass 9 (Dec 2026) by comparing a Windows export with a Linux one. Fixed upstream (onnx/onnx#7790); the pin is `onnx==1.23.2`, which on Linux writes the same weight files byte for byte as 1.21.0. `verify_export` → `check_external_data_layout` now refuses an export in which a tensor overlaps the next one or the data file is shorter than its index, so a damaged export fails the import. An SD 1.5 model imported on Windows before this fix must be re-imported.

**Debug only, SD 1.5:** with the environment variable `IMAGEGEN_DEBUG_SD15_UNET_FP32=1` set for the export process (set it before starting the app, the import subprocess inherits it), `export_sd15` skips that conversion and leaves the UNet in fp32. The file is twice as large and the app never asks for it. It exists to compare an fp32 UNet with the converted one. The runtime reads the dtype from the graph (`ctx.unetExpectsFp32`); LoRA on such a model is untested.

---

# Rules

- SD 1.5 VAE **decoder** *and* **encoder** export with dynamic H/W axes (`{0:batch, 2:height, 3:width}`, legacy tracer — dynamo cannot express spatial axes) so the decoder can decode hires latents larger than native and the encoder can re-encode the upscaled image for **pixel-mode** hires. The SDXL UNet + VAE decoder/encoder now export with dynamic H/W axes **by default** (legacy tracer); the static 1024×1024 dynamo graph is opt-in via `--static`.
- **SDXL dynamic-spatial (the default for both entry points):** the **UNet + VAE decoder + VAE encoder** export with dynamic H/W axes (legacy tracer, traced at a tiny input — UNet 16×16, decoder 8×8 latent, encoder 64×64 image — so the fp16-CPU forward stays cheap). This is what `import_model.py` runs for SDXL (`export_sdxl(..., dynamic_spatial=True)`): it enables hires (incl. sharp pixel mode), produces identical output at native 1024, and is **far faster to export** than the static path (the full-size fp16 UNet trace is the ~1 h bottleneck; the tiny trace makes it ~2–3 min). The standalone `sdxl_export_onnx_models.py` **also defaults to this dynamic export**; pass `--static` only for the legacy static-1024 graph (see the `--static` escape-hatch note below). Two capability flags in `model.json` are derived from the actual graphs (fail closed to `false` if a graph can't be probed): `hires_capable` (`_detect_hires_capable`) is `true` only when **both** the UNet and VAE decoder carry dynamic H/W axes; `pixel_hires_capable` (`_detect_pixel_hires_capable`) is `true` only when the VAE **encoder** carries them. A model can be `hires_capable` (latent mode) but not `pixel_hires_capable` (static encoder) — that is exactly the pre-dynamic-encoder SDXL case. `scripts/validate_dynamic_sdxl.py` is the GPU-box validator for such an export.
  - **fp32 encoder hedge — deliberately NOT emitted.** The decoder ships an fp32 hedge because fp16 *decode* (latent→pixel, the amplifying direction) can NaN/wash-out at >native latents. The encoder runs image→latent (contracting/normalizing, the numerically stable direction), and the SD1.5 dynamic encoder ships fp16-only and works. Adding an encoder hedge would be dead weight against no established failure mode. If GPU validation shows fp16 encoder blow-up at 1536, add it then by mirroring the decoder hedge (cheap, ~1.3 s).
- **SDXL fp32 VAE-decoder hedge (standalone CLI default export only, NOT `--static`, NOT in-app):** the default (dynamic) CLI run *also* emits `vae_decoder_fp32.onnx` (+`.data`) beside the fp16 `vae_decoder.onnx` — an unregistered spare (absent from `model.json` `components`, inert to the runtime). The **in-app import ships a lean fp16-only model** (`emit_fp32_hedge=False`): fp16 was validated stable, and there is no in-app swap mechanism, so the ~200 MB spare would be dead weight. The hedge is an investigation / manual-swap tool. SDXL fp16-VAE can produce NaN/washed-out output at >native latents; shipping the fp32 fallback in the same run means the fix is a **file swap, never a second export**. The C++ runtime auto-detects decode dtype from the decoder's input element type (`SdLoader.cpp:475-477 → ctx.vaeExpectsFp32`, consumed in `SdVae.cpp:30`), so the swap needs **zero C++ changes**. **Swap procedure** (only if fp16 decode fails validation): the runtime loads the hard-coded path `vae_decoder.onnx` (`SdLoader.cpp:279` — it does *not* read the filename from `model.json`), so put the fp32 content there. The VAE is plain-loaded by ORT (never LoRA-injected), so ORT resolves external data via the location string embedded in the `.onnx`:
  ```bash
  cd models/<name>
  mv vae_decoder.onnx      vae_decoder.onnx.fp16bak
  mv vae_decoder.onnx.data vae_decoder.onnx.data.fp16bak   # orphaned fp16 weights (optional tidy)
  cp vae_decoder_fp32.onnx vae_decoder.onnx                # embeds vae_decoder_fp32.onnx.data, which stays put
  # model.json is unchanged (filename still vae_decoder.onnx); no re-export, no re-import needed
  ```
- **SD 1.5 VAE decoder is exported in fp32** (the encoder stays fp16; the UNet ships fp16, see above): the fp16 decoder turns large-excursion latents into an all-NaN image (docs/10_pipeline/dtype_handling.md). The fp16 Resize fix is therefore not applied to it.
- **The base model config is read from the local Hugging Face cache first** (`load_single_file_pipeline`: `local_files_only=True`, then an online retry when the cache does not have it). diffusers otherwise asks huggingface.co for the repo revision on every load, which fails behind an HTTPS-intercepting antivirus (`CERTIFICATE_VERIFY_FAILED`) or offline even though the config is cached.
- SD 1.5 VAE encoder is dynamic H/W (traced at a tiny 64×64 image); SDXL VAE decoder/encoder are dynamic H/W by default (decoder traced at 8×8 latent, encoder at 64×64 image), static 1024×1024 only under `--static`
- **`--static` escape hatch (SDXL CLI only):** dynamic-spatial is the default export, but `sdxl_export_onnx_models.py --static` still produces the legacy static-1024 dynamo graph — UNet batch-only, VAE decoder/encoder fixed at 1024, **no hires (latent or pixel), no fp32 hedge**. This is the byte-for-byte pre-hires export, kept as the proven fallback for one case: a future torch/ORT release regresses the legacy-tracer dynamic path (dynamo cannot express spatial axes, so the dynamic graphs must go through the legacy tracer). The in-app import cannot pass `--static` — it always calls `export_sdxl(dynamic_spatial=True)` — so this affects the standalone CLI only.
- **Encoder fp16 fix-pass selection (deliberate, not inherited):** the dynamic (legacy-traced) SDXL encoder runs `fix_resize` but **NOT** `fix_fp32_constants` — the same choice as the dynamic decoder and the SD1.5 encoder. `fix_fp32_constants` converts an fp32 initializer feeding an otherwise-fp32 `Div` (GroupNorm variance) to fp16, leaving a mixed-operand `Div` that ORT rejects at load (`Div bound to different types (float16 and float)`). The **static dynamo** encoder keeps `fix_fp32_constants` unchanged. See `SDXLExportPolicy.should_fix_fp32_constants`.
- fp16 Resize patching is applied by default to the components traced in fp16 (not to the SD 1.5 VAE decoder, which is fp32, nor to the SD 1.5 UNet, whose conversion keeps `Resize` in fp32 itself); `patch_unet_resize.py` is only for older exports
- SDXL VAE decoder/encoder require the same fp32-constant and fp16-Resize fixes as the UNet (all applied in a single `fix_fp16_graph` pass)

---

# SDXL dynamic-spatial: GPU-box run sequence

The dev box has no torch/GPU/SDXL checkpoint, so the (now default) dynamic-spatial
export is validated on the GPU box. Guillaume's flow — **one export, validate, then one import
decision** (there is no static SDXL to fall back to):

```bash
# 1. Export (dynamic UNet + fp16 decoder + fp32 decoder hedge + dynamic encoder).
#    Dynamic-spatial is the default now — no flag needed (pass --static for the
#    legacy static graph). Traces UNet at 16×16, both decoders at 8×8, encoder at
#    64×64 image, so it is far faster than a static export (see docs/90_debug/performance.md).
python scripts/sdxl_export_onnx_models.py <sdxl.safetensors> --name sdxl_dyn

# 2. Validate the graphs + numerics. Run nvidia-smi alongside to capture VRAM peaks
#    (the validator prints a ">>> ... watch nvidia-smi now" marker before each forward).
nvidia-smi -l 1 &                 # in another terminal, or: nvidia-smi dmon
python scripts/validate_dynamic_sdxl.py --model models/sdxl_dyn \
       --torch-reference <sdxl.safetensors> --sizes 128,160,192

# 3. Read the checks:
#    - unet.dynamic / vae_decoder.dynamic / vae_encoder.dynamic -> H/W are symbolic
#    - unet.run@{128,160,192}              -> finite, time_ids scaled per size accepted
#    - vae.run@{...} std                   -> finite, non-degenerate (NaN/near-constant = fp16 VAE fails)
#    - *.numerics                          -> ONNX matches torch to fp16 precision
#    RESULT: PASS = go.

# 4. PIXEL-MODE hires additions (this change — the encoder is now dynamic):
#    - Confirm vae_encoder input "image" H/W are symbolic (pixel_hires_capable=true):
#        python -c "import onnx;m=onnx.load('models/sdxl_dyn/vae_encoder.onnx',load_external_data=False);\
#          d=[i for i in m.graph.input if i.name=='image'][0].type.tensor_type.shape.dim;\
#          print('image dims:',[x.dim_param or x.dim_value for x in d])"
#    - Encoder forward at the hires image sizes with VRAM sampled (NEW profile, never
#      measured): feed 1216×1216 and 1536×1536 images, watch nvidia-smi peaks.
#    - In-app A/B at scale=1.2, SAME seed: pixel mode vs latent mode. The staircase
#      artifact must be ABSENT in pixel and PRESENT in latent (confirms the fallback
#      diagnosis and the fix). model.json capabilities show pixel_hires_capable=true.

# 4a. If vae.run showed NaN/near-constant (SDXL fp16 VAE instability at >native): swap in
#     the fp32 decoder hedge (see the "SDXL fp32 VAE-decoder hedge" rule above), then re-run
#     the validator to confirm vae_fp32 decodes cleanly. No re-export.
# 4b. Import ONCE into the app (in-app import produces a static SDXL; to keep the dynamic
#     model, point the app's model dir at models/sdxl_dyn — it already has a full model.json
#     with the derived hires_capable flag).
```
