# Model Loading

Handled by:
- `SdLoader.cpp`

---

# Responsibilities

- Parse `model.json`
- Detect model type
- Load ONNX sessions
- Build ModelInstance

---

# Model selection

Configured via `model.json` at the model root:

```json
{ "type": "sdxl", "vae_scaling_factor": 0.13025 }
```

If `model.json` is absent → default = SD1.5.

If `model.json` is present but unusable (invalid JSON, a wrong-typed field, a `type` other
than `sd15` / `sdxl`), `loadModelConfig()` throws a `std::runtime_error` naming the file —
it never falls back to SD1.5. The generation service surfaces it as a normal generation
error. `ModelConfig` and `loadModelConfig()` live in `sd/SdModelConfig.{hpp,cpp}` (no ONNX
Runtime dependency, covered by `domain_tests`).

Models imported via the in-app pipeline also carry a `capabilities` block (written by `scripts/import_model.py`):

```json
{
  "type": "sdxl",
  "vae_scaling_factor": 0.13025,
  "capabilities": {
    "vae_encoder_available": true,
    "lora_compatible": true,
    "components": {
      "text_encoder":   { "dtype": "fp32" },
      "text_encoder_2": { "dtype": "fp32" },
      "unet":           { "dtype": "fp16" },
      "vae_decoder":    { "dtype": "fp16" },
      "vae_encoder":    { "dtype": "fp16" }
    }
  }
}
```

`SdLoader` reads the `capabilities` block when present and stores the values in `ModelConfig` (`vaeEncoderAvailable`, `loraCompatible`). Both default to `true` so models without a capabilities block behave as before. The block is the authoritative record written by the import pipeline after all output files are validated.

The `type` field drives:
- Output resolution (512×512 for SD1.5, 1024×1024 for SDXL)
- Number of CLIP text encoders (1 for SD1.5, 2 for SDXL)
- UNet input shape (latent channels and conditioning dimensions)

The `vae_scaling_factor` field sets the latent scaling constant used by `encodeImage()` and stored in `ctx.vaeScalingFactor`. Defaults: `0.18215` for SD1.5, `0.13025` for SDXL. Written automatically by the export pipeline; only needs to be set manually for non-standard VAEs.

---

# Session creation

**The UNet is loaded with its text length freed** (2026-12-04, `loadUnetSession` in
`SdLoader.cpp`). The exports declare the `encoder_hidden_states` input as
`[batch, 77, dim]`; nothing in the graph depends on the 77 (checked on an SD 1.5 and an
SDXL export: no shape constant holds it, and both run with texts of 154 and 231). The
loader reads `unet.onnx` (a few MB, the weights are external), frees that dimension in
memory with `sd::freeTextLength()` (`OnnxTextLength.{hpp,cpp}`, headless, in
`domain_tests`; it also leaves out the shapes recorded at export time), and builds the
session from those bytes, with the session option
`session.model_external_initializers_file_folder_path` pointing at the model folder so
the weights are read from disk as before. No file of the model is changed and no
re-import is needed. This is what lets a prompt of several chunks reach the UNet
(docs/10_pipeline/pipeline_orchestration.md).

- On SD 1.5 the same bytes then get the inputs for a ControlNet's corrections
  (`sd::addControlInputs()`, docs/10_pipeline/controlnet.md). The log line is
  `Loading unet (text length freed, ControlNet inputs added)...`.
- The three places a UNet session is built go through it: the plain load, the LoRA load
  (the option is added to the LoRA path's own clone, which carries the overrides) and
  `cpu_unet`.
- Anything that fails (file not understood, session refused) falls back to loading the
  file as it is; `ctx.unetTextLengthFree` is then false and prompts stay at one chunk.
  The log has `UNet text length : free (...)` or `77 (one chunk)`.
- The LoRA load was checked on 2026-12-04: the SD 1.5 LoRA golden matches exactly.
  Not checked yet: the DML and CPU builds, Windows (`qa.md`).

Each model produces:
- UNet session
- VAE decoder session
- VAE encoder session (optional — loaded only when `capabilities.vae_encoder_available` is true **and** `vae_encoder.onnx` exists)
- CLIP session(s)
- optional SDXL encoder2 session

`vaeEncoderAvailable` is set to `true` only when both conditions hold. For models without a capabilities block the file-existence check alone decides, preserving legacy behaviour.
