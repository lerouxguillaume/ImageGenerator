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

- Re-import in place is not atomic.
  (`ModelImporter.cpp`, `import_plan`) Ids are now collision-safe and `--resume` only reuses
  components of the same checkpoint that finished exporting. What remains: re-importing an
  existing model re-exports over its files while it may be loaded, and a cancelled or failed
  re-import leaves the registered model half-replaced until the next successful import. Export
  into a staging directory and swap on success; needs testing on Windows with the model's files
  open. Also still true for models imported before fingerprints: a different file with the same
  name overwrites them once.
  Seen in QA pass 4 (E5): cancelling a re-import during verification left the registered
  model's `model.json` with no `verification` / `capabilities` blocks.

- Enhance right after an SDXL generation takes 11-32 s instead of about 1 s.
  (QA pass 5, D2/D4) The image model stays cached, so the LLM reloads next to it and
  shared GPU memory climbs to about 10.5 GB. From the second Enhance -> Generate cycle the
  SDXL step time also settles about 15 % higher (372 -> 425 ms); the guess that part of
  SDXL stays in shared memory afterwards is unconfirmed. Undecided: evict the image model
  when the LLM reloads (fast Enhance, but the next Generate pays the ~19 s SDXL reload) or
  leave it.

- Pixel hires fix on SD1.5 gives a blocky / staircase mosaic.
  (QA pass 4, Dec 2026) anything-v5, x2, pixel mode, seed 3: strong mosaic across the
  background (latent mode is very blurred instead). Not the same-seed img2img defect fixed by
  `kImg2ImgSeedOffset`: the hires pass already draws from `seed + kHiresSeedOffset`. Cause
  unknown. Pass 2 also runs at 1.9-7 s/step there.

- Import never runs the fp16 UNet, so a broken UNet export is still registered.
  (QA Dec 2026) toonyou_beta6 returns NaN at step 1 on every seed and is listed as usable. The
  import venv installs CPU-only `onnxruntime`, so `verify_model.py` skips the UNet forward on
  every machine. `model.json` now records this honestly (`verification.unet: "skipped"`,
  `verified: false`) and the all-images-NaN error points at the export, but nothing detects the
  defect at import time. Run one real UNet forward on a GPU: either a GPU `onnxruntime` in the
  import venv, or a one-step probe in the C++ app after import. Needs the GPU box to validate.
  QA pass 4: the new error wording was seen on toonyou_beta6. A second kind of broken export
  showed up: `dreamshaper_8` imports cleanly and generates corrupted images with no NaN (final
  eps about +-4.3 against +-1.7 on a working SD 1.5 model), while the same exporter on
  anything-v5 weights is fine. A finite-output check alone would not catch it.
  The `dreamshaper_8` export was deleted from the share on 2026-12-03: to look at it again,
  re-import `shared_vm/safetensorts/dreamshaper_8.safetensors` (about 9 minutes; with
  unpinned import packages the new export may not show the same defect).

## Medium Priority

- NaN batch-skip is only proven for UNet failures.
  (QA Dec 2026) A failed (NaN) image is skipped and the batch continues, but this was never
  observed for a decode NaN or a partial batch: the only failing model fails at the UNet on
  every image.

- Haze / washed-out whites on both SD1.5 models.
  (QA Dec 2026) Unchanged by the fp32 VAE decoder (pixel-identical to the fp16 output). Likely
  the checkpoint's baked-in VAE; not investigated. Still there in QA pass 4 (clean images
  never reach full white, max luma 214-249).

- Enhancing an already-enhanced prompt appends to it.
  (QA pass 5) The merge is by design, but the joins read `...forest glade., huddled...`
  (a `.,` sequence) and phrases repeat. After four cycles the positive prompt was about 900
  characters, past CLIP's 77 tokens, so the images stopped changing. Look at `PromptMerge`
  and at what the LLM is given as the current prompt.

- The selected model is not kept across restarts.
  (QA pass 5) The Generate screen always comes back on the first model of the list.

- SDXL VAE decode spills 5.5 GB into shared GPU memory at 1024.
  (QA pass 5, D1) With the LLM already unloaded: 162 MB before, 5,541 MB during the 7.6 s
  decode, dedicated peak 11,958 of 12,282 MiB. Step time is not affected. No baseline from
  earlier passes. Related: the VRAM-aware SDXL hires item.

- Import package versions are not pinned.
  (QA pass 4, F3) `requirements_import.txt` only sets lower bounds, so a venv rebuild pulled
  torch 2.15 / onnx 1.23 / onnxruntime 1.32 where the previous environment had 2.11 / 1.21 /
  1.25, and the same checkpoint then exported to a different image for the same seed. Pin the
  versions the exports were validated with.

- The exporter goes online for a config that is already cached.
  (QA pass 4, E0) `import_model.py` asks huggingface.co for the SD 1.5 config even when it is
  in the local cache, and fails with `CERTIFICATE_VERIFY_FAILED` behind an HTTPS-intercepting
  antivirus (Avast). `HF_HUB_OFFLINE=1` works around it. Try the local cache first, or fall
  back to it when the request fails. Since QA pass 5 the failure at least says so in one
  short line that names `HF_HUB_OFFLINE=1`.

- A full checkpoint that also carries LoRA keys is refused as a LoRA.
  (QA pass 4, E3) `perfectdeliberate_v5SD15` has 216 `lora_te_*` keys next to the full model
  and `SafetensorsInspector` classifies it as a LoRA ("LoRA adapters are not supported in this
  import flow"). Classify on the presence of the full UNet / VAE / text-encoder keys.

- SD 1.5 hires pass 2 is several times slower than SDXL at the same size.
  (QA pass 4, A6/A7) 1.9-7.1 s/step at 1024 on anything-v5, against 0.36 s/step for SDXL at
  1024. Not explained; the QA guess (the static 64x64 UNet export run at 128x128) is
  unconfirmed.

- A registered model whose folder is missing disappears without a word.
  (QA pass 4, A4) `ImportedModelRegistry` skips it with an INFO log line; the GUI never says
  the model is unavailable. Headless reports `resolveBundle: model file not found: ...
  text_encoder.onnx` after "No model.json found - assuming SD 1.5"; say the folder is missing.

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

- The initial LLM model load cannot be interrupted.
  (`ImageGeneratorController`, `OrtLlmEnhancer`) `OgaModel::Create` has no cancel hook, so
  closing the app while the LLM is still loading waits for the load to finish. Enhancement
  itself stops within one token; there is no user-facing "cancel enhance" button yet (the stop
  token is in place for one).

- Enhancement strength comes from the img2img strength slider.
  (`ImageGeneratorController::launchEnhancement`) The LLM request's `strength` is
  `generationParams.strength`, which is 1.0 unless an image is being edited, so prompt
  enhancement always runs in "strong" mode. Probably unintended: give the enhancer its own
  setting or a fixed moderate default.

- Responsive layout for small windows.
  The settings rail is a fixed ~450 px, so at a 760 px wide window the result panel is squeezed
  to under 300 px. Scale the rail (or collapse it) below a width threshold.

- Numeric fields still edit by hand.
  The seed and LoRA-strength fields in `SettingsPanel` keep their own editing code (digits
  only, no selection range, no undo). Low value; move them onto `TextEditBuffer` with an
  input filter only if they need more.

## Low Priority

- Wheel direction over the settings rail looked inverted to the QA tool.
  (QA Dec 2026) The code uses the same sign as the gallery, so this is probably the tool; check
  by hand.

- Not verified yet: no time-left estimate on a resumed export.
  (QA pass 5, E4) The test ran on a folder that still had `model.json` from a finished
  import, so the importer did a full re-import (no `--resume`) and the estimate shown was
  correct. Needs a folder with a fingerprint and no `model.json`, or a check by hand. The
  fixes made after pass 5 (Generate stops a running Enhance; wrapped failure reason and log
  path; the certificate message) are not verified on Windows either.
  Same for the compiled-positive line of SD 1.5, moved from under the Negative field to
  under the Positive field (it was read as a preview of the negative): never looked at in
  the app.

- Small findings of QA pass 4, none investigated.
  - Headless `--neg` takes a following `--seed` as its value when the shell drops an empty
    argument; reject a value that starts with `--`.
  - `import_source.json` stores a negative `mtime` (`-4662690312`); it is stable, so
    comparisons still work.
  - `python_env_setup.log` is only written when setup ends, so it cannot be followed live.
  - The LoRA strength field has no Ctrl+A (see "Numeric fields still edit by hand").
  - Ctrl+Right stops at the end of the word, not at the start of the next one as Windows
    controls do.
  - At the restored window size the Seed field is partly hidden behind Generate (see
    "Responsive layout for small windows").
  - Partly applied LoRAs: `goblin_v0.1a` on anything-v5 misses 104 `proj_in` / `proj_out`
    base weights; `JesscaTG_Style_IL` on juggernautXL patches 0 text-encoder weights.
  - The import dialog reported "0:06 elapsed" after a 9-minute import. No cause found in the
    code (9:06 would be correct); ask for a screenshot next pass.
  - The app once took more than 3 s to exit after a long GUI session.

- Non-blocking import file picker with a typed-path fallback.
  The picker blocks the render loop, and without zenity (Linux) there is no way to enter a path.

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
