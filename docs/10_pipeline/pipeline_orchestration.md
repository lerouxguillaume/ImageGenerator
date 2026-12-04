# Pipeline Orchestration

Main entry:
- `sd::runPipeline()`

---

# Execution stages

| Stage | `GenerationStage` value | Notes |
|---|---|---|
| Model load | `LoadingModel` | Fast when cached by `ModelManager` |
| Text encoding | `EncodingText` | CLIP or SDXL dual encoder |
| Image encoding | `EncodingImage` | img2img only; absent for txt2img |
| Denoising | `Denoising` | `progressStep` counter is live here |
| VAE decode | `DecodingImage` | |
| Complete | `Done` | Set by `GenerationService::run()` before calling `onResult` |

`runPipeline()` writes `stage` atomically at each transition. `GenerationService::run()` owns the final `Done` transition after the pipeline returns. Callers that don't need stage reporting pass `nullptr`.

Exceptions thrown anywhere inside `run()` are caught by the service, which calls `onError(message)` instead of propagating. The caller thread is always left in a clean state.

---

# Denoising loop

For each timestep:

- Run UNet (uncond)
- Run UNet (cond)
- Apply CFG blending
- Update latent

---

# Context object

All state is stored in:
- `GenerationContext`

Includes:
- latents
- embeddings
- model sessions
- dtype flags
- cancellation state

---

# Img2img

Controlled by two fields in `GenerationParams`:

| Field | Type | Meaning |
|---|---|---|
| `initImagePath` | `std::string` | Path to input image; empty = txt2img |
| `strength` | `float` [0, 1] | Denoising fraction; 1.0 = full noise (= txt2img) |

**Start step**: `startStep = int((1 - strength) * numSteps)`, clamped to `[0, numSteps-1]`.

**Fail fast**: the input image is read at the very top of `runPipeline()`, before the model load. A missing or unreadable file throws immediately ("Could not read the source image for img2img") — it never falls back to txt2img.

**Latent init**: the input image is loaded and encoded **once before the per-image loop** via `sd::encodeImage()` with `sample=false` (posterior mean — deterministic). The same `initLatent` is reused for every image in the batch; per-image variety comes from the noise added at `sigmas[startStep]`, not from re-encoding. Noise is added at `sigmas[startStep]` rather than `sigmas[0]`.

**Noise source**: all pipeline noise comes from `sd::NoiseRng` (`src/portraits/sd/SdNoise.hpp`, reached through `seedRng()` / `randNormal()` in `SdUtils.hpp`): `std::mt19937_64` seeded with the full 64-bit seed, and a written-out Box-Muller rather than `std::normal_distribution`, so a seed gives the same noise on Linux and Windows. It replaced `rand()` / `srand()`, which cut the seed to 32 bits and on Windows had 15 bits of resolution (`RAND_MAX` = 32767). **Every image made before that change has a different seed-to-image mapping**; goldens captured before it are stale. A run with no seed draws one with `sd::randomSeed()` (62 bits, never negative, so the batch index and the hires / img2img stream offsets added to it cannot overflow); the pipeline and the Generate screen both use it.

**Noise seed**: the img2img base pass draws its noise from `seed + kImg2ImgSeedOffset` (`SdPipeline.cpp`), not from `seed` itself. The source image is usually this app's own txt2img output; with the seed lock on, reusing its seed added back the exact noise that image was denoised from, and the result came out blocky / mosaic with crushed contrast (QA pass 4, SD 1.5 and SDXL). txt2img still draws from `seed`, and the hires pass from `seed + kHiresSeedOffset`, so the three streams are disjoint. The logged and displayed seed is unchanged.

**Requires**: `vae_encoder.onnx` in the model directory. New full exports include it by default. If absent, `runPipeline()` logs a warning and falls back to txt2img; use `scripts/export_vae_encoder.py` only for older model directories.

---

# Batch failure policy

A NaN/Inf UNet or VAE output is thrown as `sd::NonFiniteOutputError` (`SdTypes.hpp`). It depends on that image's latent (seed), not on pipeline state, so the per-image loop in `runPipeline()` **skips that image and continues the batch**: it logs `Image i/N (seed S) skipped: …`, saves nothing for it, and the other images keep their own seeds (`seed + i`) and `_N` file names.

After the loop the run still ends as a failure, so the UI shows the error banner and the headless run exits non-zero: `Saved 2 of 3 images. Image 2 (seed 6) failed: <reason>`. A single-image run rethrows the original message unchanged. Nothing is reported when the run was cancelled.

Every other error still aborts the batch at once: out of GPU memory and other ORT errors, an unwritable output file, cancellation.

---

# Determinism

Pipeline is deterministic given:
- same seed
- same scheduler
- same model + LoRA set
- same `initImagePath` and `strength` (img2img)

---

# Text encoding: 75 tokens

A prompt longer than 75 CLIP tokens (about 300 characters of English) is cut there; the
rest has no effect on the image. There is no chunking. `encodeText` / `encodeTextSDXL`
log it: `Prompt is N tokens: CLIP reads 75, the last M are ignored`. The prompt fields
accept 2000 characters; the PROMPT card shows the token count and turns it red past 75
(docs/70_ui/ui_architecture.md).

# Text encoding: no padding mask

The CLIP text encoders are run on the 77 token ids with **no attention mask on the
padding**. This is how Stable Diffusion is run everywhere (diffusers, A1111) and what
the UNet was trained on: the padding positions carry part of the conditioning.

- Text encoders exported since December 2026 take one input, `input_ids`.
- Exports made between May and December 2026 also have an `attention_mask` input
  (`ctx.te_has_attn_mask` / `ctx.te2_has_attn_mask`, detected in `SdLoader.cpp`).
  ONNX Runtime needs it fed, so `SdTextEncoder.cpp` fills it with ones. Both shapes give
  byte-identical images (checked on SD 1.5 and SDXL, Dec 2026).
- During those months the app put zeros on the padding (7 of 77 positions kept for
  `a photo of a cat`, 2 for an empty negative prompt). Every image then came out
  brownish and painting-like on SD 1.5, harsh and over-contrasted on SDXL. diffusers
  reproduces that look when given the same mask.

Never reintroduce a padding mask for SD 1.5 or SDXL.

## SDXL: each encoder has its own padding token

Since the padding is not masked, the token used for it matters. The two SDXL encoders
get the same tokens but not the same padding (`encodeTextSDXL`):

- CLIP-L: padded with the end-of-text token (49407), like SD 1.5.
- OpenCLIP-G: padded with id 0 (`!`) after the first end-of-text token, as its
  reference tokenizer does.

Padded with end-of-text, OpenCLIP-G returns unrelated embeddings on the padding
positions (cosine 0.03 to 0.19 against the reference padding, measured Dec 2026); the
real positions and the pooled output do not depend on the padding.
