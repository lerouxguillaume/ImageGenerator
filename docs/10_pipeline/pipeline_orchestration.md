# Pipeline Orchestration

Main entry:
- `sd::runPipeline()`

# Files

| File (`src/sd/`) | What it holds |
|---|---|
| `SdPipeline.cpp` | `runPipeline()`: the order of a run. Each step it names is a function of the same file: `readSourceImages`, `applyRequestedSize`, `encodePrompts`, `prepareInpainting`, `buildRecord`, `generateOneImage`, `saveImage`, `describeOrtFailure`, `throwForSkipped` |
| `SdDenoise.{hpp,cpp}` | `denoiseLatent()`: one denoising pass (base pass, img2img, hires pass 2) |
| `SdHires.{hpp,cpp}` | `planHires()` (once per run: whether hires runs, its size and schedule) and `runHiresPass()` (once per image) |
| `SdRun.hpp` | `RunHooks` (progress counters, stage, cancel token: one value handed to every pass) and `DenoiseSchedule` (sigmas, steps, start step) |
| `SdUNet.{hpp,cpp}` | One UNet step with guidance |
| `SdControlNet.{hpp,cpp}` | ControlNet: the second network of a step (docs/10_pipeline/controlnet.md) |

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

# State: the loaded model, the run, the pass

Three objects with three lifetimes (`src/sd/SdTypes.hpp`):

- `GenerationContext`: the loaded model. ONNX Runtime sessions, input / output names,
  dtype flags, the VAE scaling factor. It lives in the model cache across runs
  (docs/20_models/model_cache.md) and holds nothing about a particular run, except the
  cancel handle `run_opts` (reset by `ModelManager::get()`), the GPU failure flag
  (docs/10_pipeline/gpu_fallback.md) and the encoded text of the last run (`keptText`,
  "Text encoding: the text of the last run is kept" below).
- `Conditioning`: what one run conditions the UNet with. The two prompts' embeddings
  and their shape, the SDXL pooled embeddings, the guidance scales. Built once in
  `runPipeline()`, the same for every image and pass.
- `PassGeometry`: one denoising pass. The latent grid it denoises and, on SDXL, the
  `time_ids` for that size. The base pass and the hires pass each build their own.

The last two are local values handed down to the denoise loop and the UNet call. Until
2026-12-04 they were fields of the cached `GenerationContext`, and a pass at another
size had to put them back afterwards (`ScopedLatentResolution`, `ScopedTimeIds`); a
cancel or an error in the hires pass now leaves nothing to restore.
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

**Noise source**: all pipeline noise comes from `sd::NoiseRng` (`src/sd/SdNoise.hpp`, reached through `seedRng()` / `randNormal()` in `SdUtils.hpp`): `std::mt19937_64` seeded with the full 64-bit seed, and a written-out Box-Muller rather than `std::normal_distribution`, so a seed gives the same noise on Linux and Windows. It replaced `rand()` / `srand()`, which cut the seed to 32 bits and on Windows had 15 bits of resolution (`RAND_MAX` = 32767). **Every image made before that change has a different seed-to-image mapping**; goldens captured before it are stale. A run with no seed draws one with `sd::randomSeed()` (62 bits, never negative, so the batch index and the hires / img2img stream offsets added to it cannot overflow); the pipeline and the Generate screen both use it.

**Noise seed**: the img2img base pass draws its noise from `seed + kImg2ImgSeedOffset` (`SdPipeline.cpp`), not from `seed` itself. The source image is usually this app's own txt2img output; with the seed lock on, reusing its seed added back the exact noise that image was denoised from, and the result came out blocky / mosaic with crushed contrast (QA pass 4, SD 1.5 and SDXL). txt2img still draws from `seed`, and the hires pass from `seed + kHiresSeedOffset`, so the three streams are disjoint. The logged and displayed seed is unchanged.

**Requires**: `vae_encoder.onnx` in the model directory. New full exports include it by default. If absent (or `model.json` says the model has none), `runPipeline()` throws before the model is loaded: an edit is never run as txt2img. The window does not offer Edit for such a model, so this is met through the headless flags only. Use `scripts/export_vae_encoder.py` only for older model directories.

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

# Text encoding: chunks of 75 tokens

CLIP reads 75 tokens at once (77 with begin and end). A longer prompt is cut into
**chunks**; each chunk goes through the text encoder on its own and the hidden states
are put end to end, so the UNet gets a text of 77 x chunks positions (since 2026-12-04;
before, the prompt was cut at 75 and the rest had no effect).

The cutting is `prompt_chunks::plan()` (`src/prompt/PromptChunks.{hpp,cpp}`, headless,
in `domain_tests`):

- At most `kMaxChunks` = 3 chunks (225 tokens), the longest text the UNets were run
  with. What falls past the third chunk is not read; the log says how many tokens.
- The word `BREAK`, in capitals, ends a chunk: what follows starts a new one. It is a
  keyword, not prompt text, in the window and in `--headless-generate`.
- A part longer than a chunk is cut after the last comma found in the 20 tokens before
  the limit, else at the limit.
- A prompt written in blocks is compiled with `BREAK` between blocks when it needs more
  than one chunk (`prompt_chunks::compileBlocks`, docs/85_prompt/prompt_dsl.md).
- A prompt that fits in one chunk gives the ids and weights it always gave: the SD 1.5
  goldens match exactly with this code in (2026-12-04).

`planPrompts()` (`SdTextEncoder.cpp`) cuts the prompt and the negative prompt and gives
both the same number of chunks, the shorter one padded with empty chunks: the UNet step
uses one text shape for the two. Weights `(text:1.3)` apply to their tokens in whatever
chunk these fall. SDXL runs both encoders per chunk; the pooled vector is the one of the
first chunk. Log lines: `Prompt is N tokens: K chunks`, then one `encodeText: ... chunk
i/K` line per chunk.

**The UNet must take a text of any length.** The exports declare 77, but nothing in the
graph depends on it; the loader frees the declared length in memory
(docs/20_models/model_loading.md) and sets `ctx.unetTextLengthFree`. When that is false
(the freeing failed on some export) the model keeps one chunk: the prompt is cut at 75
as before and the log says `CLIP reads 75, the last M are ignored`.

Seen on 2026-12-04 (Linux CUDA, headless): a subject written at tokens 90 to 105 appears
in the image on SD 1.5 and on SDXL. Not measured: what long prompts do to image quality
in general. Each chunk is encoded without knowing the others, and the more text the
UNet gets, the less each word weighs.

Checked against diffusers on 2026-12-07 (`scripts/golden/pytorch_reference.py`, which
cuts at `BREAK` as the app does; `perfectdeliberate_v5SD15`, seed 1, 25 steps, CFG 7):
`a knight BREAK a castle at night` gives the same image as the reference, 0.93 on 255
apart, 98.6 % of the pixels within 8 (the one-chunk `a knight, a castle at night`: 2.67
and 90.1 %). Both draw a castle and no knight, where the one-chunk prompt has one: the
knight lost to `BREAK` (QA pass 14, H3) is the model's, not the joining of the chunks.

The PROMPT card shows the count and the chunks (docs/70_ui/ui_architecture.md).

# Text encoding: the text of the last run is kept

Since 2026-12-05. The encoded text depends on the two prompts and on the loaded model
only (its text encoders with their LoRAs, the number of chunks its UNet takes). The model
cache holds one `GenerationContext` per model folder and LoRA set and a re-import clears
it, so the context keeps the encoded text of its last run (`KeptText`,
`src/sd/TextReuse.hpp`) with the two prompt strings as the whole key.

`planTextStep()` (same file, headless, `domain_tests`) says what a run does:

- **reuse**: the two prompts are those of the last run with this model. Nothing is
  encoded and no text encoder is needed; the log says `Text: the same prompts as the
  last run, not encoded again`. The lines about a prompt that is cut are not written
  again either.
- **reload**: another text, and the text encoders were released by an earlier run. The
  ControlNet of that run is released, then the encoders are loaded again with the LoRAs
  of the model (`reloadTextEncoders()`, about 3 s on SDXL).
- **release**: on SDXL the text encoders leave the card once the text is there, in every
  run where they are on the card (CUDA). They are about 3.3 GB used for under 0.1 s, and
  a 12 GB card is full without that room (docs/00_overview/gpu_memory.md). On the
  DirectML and CPU builds they are in RAM and only leave for a ControlNet, as before.
  SD 1.5 never releases its encoder.

The kept values are the encoders' own output, so the image is the same file: the SD 1.5
and SDXL goldens match exactly, and `cancel-restore` on SDXL, whose second run takes the
kept text, gives the golden image (2026-12-05).

---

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
