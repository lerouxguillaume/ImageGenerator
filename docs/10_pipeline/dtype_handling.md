# Dtype Handling

ImageGenerator never hardcodes tensor precision.

---

# Detection system

At model load:

- `ctx.unetExpectsFp32`
- `ctx.vaeExpectsFp32`

Derived from:
- ONNX input tensor type inspection

---

# Supported configurations

| Component | SD1.5 | SDXL |
|----------|------|------|
| UNet     | fp16 | fp16 |
| VAE decoder | fp32 (fp16 in exports made before Dec 2026) | fp16 |
| VAE encoder | fp32 (fp16 in exports made before 2026-12-03; see docs/50_export/export_overview.md) | fp16 |
| CLIP     | fp32/fp16 | fp32/fp16 |

---

# SD1.5 VAE decoder is fp32

The SD1.5 VAE decoder overflows fp16 on latents with large excursions (roughly
|x| > 10 in scheduler space — common on anime checkpoints at CFG 7 with an empty
negative prompt, and on hires pass 2). Every output value becomes NaN, and it is
deterministic for a given latent: retrying the decode never helps. The export
(`scripts/export_onnx_models.py`) therefore writes `vae_decoder.onnx` in fp32;
the runtime picks that up through `ctx.vaeExpectsFp32` with no code change.

Models imported before this change still carry an fp16 decoder and must be
re-imported to get the fix. Until then the pipeline fails the generation with a
named error instead of saving a black image (`SdVae.cpp::decodeLatent`).

The SDXL decoder stays fp16 (no NaN observed; see the fp32 hedge in
docs/50_export/export_overview.md).

---

# Why this matters

Incorrect dtype leads to:
- ORT runtime errors
- NaN outputs
- silent image corruption

---

# Rule

Never assume dtype.
Always use detected flags.