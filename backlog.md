# Technical Debt Backlog

## High Priority

- Split cached model state from per-run mutable state in the SD pipeline.
  Today `ModelManager` returns a shared `GenerationContext` that is mutated during each run
  (guidance, embeddings, time ids, latent shape, `run_opts`). This blocks safe concurrent
  generation and makes future background work fragile. Introduce an immutable `LoadedModel`
  for sessions/config/tokenizer-facing assets and a fresh `RunContext` per generation.

- Bound the LoRA injector cache.
  `ModelManager` now keeps one resident model, but the static `s_injectors` cache
  (`LoraInjector.hpp`, `SdLoader.cpp`) is never erased: each entry keeps `baseWeights_` (the
  companion weights upcast to fp32) plus one `mergeCache_` entry per distinct LoRA set and scale
  step. Nudging a LoRA strength N times stores N full copies of the patched tensors, and model
  eviction frees none of it. Clear injectors for other models on eviction and cap `mergeCache_`
  to one or two entries.

- Replace `rand()` noise with a seeded 64-bit generator.
  (`SdUtils.hpp`) The seed is truncated to 32 bits (seeds `s` and `s + 2^32` give the same
  image) and noise comes from the global `rand()`/`srand()`. On Windows `RAND_MAX` is 32767, so
  the noise is 15-bit quantised and seeds are not reproducible across platforms. Use a local
  `std::mt19937_64` + `normal_distribution`. This changes every image for a given seed, so do it
  deliberately and re-capture the goldens.

- Make import ids collision-safe and resume trustworthy.
  (`ModelImporter.cpp`) The model id is only the sanitized file stem: `my model.safetensors` and
  `my_model.safetensors` (and all non-ASCII stems) map to the same directory. After a cancelled
  import, the next one runs with `--resume` and skips components whose files exist, so the result
  can mix model A's text encoder with model B's UNet and still pass validation. Re-importing an
  existing id also re-exports in place over a registered, possibly loaded model. Write a source
  fingerprint (path, size, mtime) into the output dir and resume only on a match; otherwise wipe
  or pick a unique id.

- SD1.5 img2img gives a darker image with blocky / mosaic artefacts.
  (QA Dec 2026) Seen on anything-v5 ("a photo of a cat", strength 0.5, CFG 7, init = its own
  txt2img output); SDXL img2img was clean. Present since QA pass 1, so not a regression. Ruled
  out: the fp16 VAE encoder (an fp32 PyTorch encode matches the app's latent stats to 3
  decimals), the noising / denoise-loop maths, and the encoder export (same wrapper as SDXL).
  Suspected cause (code reading, unconfirmed): img2img seeds its noise with `imgSeed`, the same
  seed as the txt2img that made the source, so the added noise is correlated with the image and
  the UNet cannot separate them. The hires pass avoids this with `kHiresSeedOffset`. In the GUI
  it needs the seed lock on. Confirm on the GPU box first: rerun with a different `--seed` than
  the source image's. If clean, give the img2img base pass its own seed offset
  (`SdPipeline.cpp`, `generateOneImage`); this changes every img2img result per seed, so
  re-capture the golden. Does not explain why SDXL looked clean.

- Import never runs the fp16 UNet, so a broken UNet export is still registered.
  (QA Dec 2026) toonyou_beta6 returns NaN at step 1 on every seed and is listed as usable. The
  import venv installs CPU-only `onnxruntime`, so `verify_model.py` skips the UNet forward on
  every machine. `model.json` now records this honestly (`verification.unet: "skipped"`,
  `verified: false`) and the all-images-NaN error points at the export, but nothing detects the
  defect at import time. Run one real UNet forward on a GPU: either a GPU `onnxruntime` in the
  import venv, or a one-step probe in the C++ app after import. Needs the GPU box to validate;
  the new error wording is also unseen there.

## Medium Priority

- Confirm the `(text:nan)` fix on the GPU box.
  (QA Dec 2026) Fixed in `372bf3f` (shared `PromptParser::splitGroupWeight`,
  `src/prompt/WeightedPrompt.*`) and covered by `ctest`, but never run headless on Windows.
  Expected: `--prompt "(a knight:nan)"` tokenizes to `49406 320 7355 49407` with no `[weighted]`
  tag.

- NaN batch-skip is only proven for UNet failures.
  (QA Dec 2026) A failed (NaN) image is skipped and the batch continues, but this was never
  observed for a decode NaN or a partial batch: the only failing model fails at the UNet on
  every image.

- Haze / washed-out whites on both SD1.5 models.
  (QA Dec 2026) Unchanged by the fp32 VAE decoder (pixel-identical to the fp16 output). Likely
  the checkpoint's baked-in VAE; not investigated.

- Import script: detect actual LoRA compatibility.
  `import_model.py` still writes `lora_compatible: true` in the capabilities block. Define the
  compatibility rule in terms of exported companion weight files and/or key compatibility, then
  write `lora_compatible` from that check instead of defaulting to true.

- Replace per-image thumbnail `std::async` spawning with a bounded thumbnail worker queue.
  Gallery refresh (`scheduleThumbnailLoad` / `flushPendingThumbs` in `ImageGeneratorController`)
  launches one async task per image with no upper bound. Move to a fixed-size worker pool
  (4–8 workers), lazy loading for visible items, and an on-disk or in-memory thumbnail cache
  keyed by image path + mtime.

- VRAM-aware SDXL hires: warn/limit instead of OOM-mid-run.
  SDXL hires at 1.5× (1536px) OOMs the VAE decode on a ~12 GB card — in-app the UNet session's
  CUDA arena stays resident, leaving no room for the mid-block self-attention buffer (O(N²),
  ~2.7 GB at 1536px). Today the user gets a clear "out of GPU memory" error only *after* sitting
  through the (slow, high-res) hires denoise. Improve the UX: surface the VRAM limitation in the
  SettingsPanel hires controls (e.g. a note that high scales need lots of VRAM, or a soft cap
  derived from detected VRAM), so the failure is explained up front rather than discovered
  mid-run. The heavier structural fix — tiled VAE decode (`VaeDecodeStrategy` stub in `SdVae.cpp`)
  so large decodes never allocate one giant attention buffer — would remove the ceiling entirely;
  pair it with the arena-shrinkage option (release the UNet arena before decode) if pursued.
  Related: the "split cached model state from per-run mutable state" high-priority item.

- Make venv setup and LLM enhancement cancellable.
  (`ModelImporter.cpp`, `PythonEnvManager.cpp`, `OrtLlmEnhancer.cpp`) `activeSubprocess_` is only
  set for the export step, so Cancel during "Setting up Python" does nothing until pip finishes,
  and closing the app then blocks in `~ModelImporter` for minutes. The LLM generation loop has no
  stop flag or deadline, so closing the app mid-enhance blocks in the `std::async` future
  destructor. Pass a cancel flag into `runCommand`, and check an atomic stop flag + deadline per
  token. Also kill the whole process group on cancel (`setpgid` + `killpg`, a Job object on
  Windows): `verify_model.py` spawned by `import_model.py` is currently orphaned.

- Check the LLM token budget and stop faking a response on failure.
  (`OrtLlmEnhancer.cpp`, reported by review — not verified) `max_length=800` probably counts
  prompt + output while the system prompt alone is ~600 tokens, so longer outputs truncate
  mid-JSON. The silent fallback returns the original prompt plus `defaultNeg`, which is then
  merged into the user's negative prompt ("enhance did nothing but changed my negative"). Set
  `max_length = inputTokens + N` and return a failure flag instead.

- Responsive layout for small windows.
  The settings rail is a fixed ~450 px, so at a 760 px wide window the result panel is squeezed
  to under 300 px. Scale the rail (or collapse it) below a width threshold.

- Prompt editing gaps in `MultiLineTextArea`.
  No undo, no partial selection, no Ctrl+X; non-ASCII input is dropped silently on typing and
  paste; Enter does nothing. The Settings and preset-name fields have no paste at all.

## Low Priority

- Wheel direction over the settings rail looked inverted to the QA tool.
  (QA Dec 2026) The code uses the same sign as the gallery, so this is probably the tool; check
  by hand.

- LoRA in the GUI is not covered by any QA pass.
  (QA Dec 2026) There were no LoRA files on the QA box.

- Enhance overwrites edits made while it ran.
  The merged LLM result replaces the prompt fields from the text captured at launch; edits typed
  during the enhancement are lost.

- Non-blocking import file picker with a typed-path fallback.
  The picker blocks the render loop, and without zenity (Linux) there is no way to enter a path.

- Rebuild a broken Python venv automatically.
  (`PythonEnvManager.cpp`, plausible) `isReady()` only checks the sentinel file; a venv whose
  `bin/python3` symlink broke after a distro Python upgrade fails forever with "Venv Python not
  found". Also check `exists(pythonPath())` and rebuild.

- Windows path robustness in `Subprocess`.
  (plausible) Quoting mishandles an argument ending in `\`, and the ANSI APIs probably fail on
  non-ASCII paths (accented user name or model file name). Move to the wide-char APIs.

- Clean local/project hygiene entries.
  The repo has an untracked `.codex` file, an empty `src/services` directory, and an unignored
  empty `cache_dir`. Decide whether `cache_dir` and `src/services` are intentional, then remove
  or ignore/document them.

- Replace `BrowseTarget` enum with a string-keyed map.
  (`ImageGeneratorController.hpp`) Each new configurable path requires a new enum value, a new
  switch case in `update()`, and a new entry in `openSettings()`. A map of browse targets and
  their descriptions removes all three edits.

- Replace `GLOB_RECURSE` in CMake with explicit file lists (or document the tradeoff).
  (`CMakeLists.txt`) Any `.cpp` dropped in `src/` compiles automatically, including accidental
  debug files. Either switch to explicit lists or add a comment so future contributors know the
  current approach is intentional.

- Replace timestamp-only preset IDs with an ID provider.
  `PresetManager` generates IDs from millisecond timestamps (`generateId()`). Introduce a small
  `IdGenerator` abstraction so IDs are collision-resistant and tests can inject deterministic IDs.

- Evaluate FLUX.2 klein 4B support (undecided — spike first).
  New base models have left the SD1.5/SDXL architecture; klein 4B (Apache 2.0, 4-step distilled)
  is the forward-looking candidate that could fit the ~12 GB card. Qwen-Image (~27B) and klein 9B
  (non-commercial, too big) are ruled out. Not a new `ModelType` branch: needs a separate pipeline
  path (Qwen tokenizer, Qwen3 text encoder as feature extractor → `prompt_embeds[1,512,7680]`,
  flow-matching sampler, 32-ch latent + patchify/position ids, no CFG pair so the negative prompt
  is inert). LoRA, hires fix, img2img and prompt weighting do not carry over.
  - Spike (~1 day, Python ORT on the CUDA box): run a community ONNX export
    (e.g. `hlhc/FLUX.2-klein-4B-onnx`, `-int4`, `julienkay/FLUX.2-klein-4B-onnx`); measure peak
    VRAM and s/image. Open questions: is int8 `MatMulNBits` fast on CUDA vs fp16; does
    load-encoder → release → load-transformer work; is an ORT upgrade needed (one export pins
    1.30, we build against 1.24.4).
  - If the spike passes: txt2img-only integration, rough estimate 2–3 weeks.
  - No prompt refusals when run locally (filters live in BFL's reference repo, not the weights),
    but NSFW-filtered training data means some content renders weakly.
