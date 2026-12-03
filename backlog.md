# Technical Debt Backlog

## High Priority

- Split cached model state from per-run mutable state in the SD pipeline.
  Today `ModelManager` returns a shared `GenerationContext` that is mutated during each run
  (guidance, embeddings, time ids, latent shape, `run_opts`). This blocks safe concurrent
  generation and makes future background work fragile. Introduce an immutable `LoadedModel`
  for sessions/config/tokenizer-facing assets and a fresh `RunContext` per generation.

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

- Pixel hires fix on SD1.5 gives a blocky / staircase mosaic.
  (QA pass 4, Dec 2026) anything-v5, x2, pixel mode, seed 3: strong mosaic across the
  background (latent mode is very blurred instead). Not the same-seed img2img defect fixed by
  `kImg2ImgSeedOffset`: the hires pass already draws from `seed + kHiresSeedOffset`.
  Located, not explained (logs `qa-report-4/img/A6_sd15_*.log`, read 2026-12-03): the defect
  is in the latent the VAE encoder returns for the upscaled 1024x1024 image, not in the
  hires denoise. Latent mode and pixel mode run the same UNet pass at 128x128 with the same
  noise seed and only pixel mode is a mosaic; the re-encoded latent spans -20.6 .. 14.5
  where the base latent it came from spans -4.6 .. 5.8, and stays that wide to the last
  step. Even at 512 the encoder returns -11.7 .. 7.2 for an image of this app.
  Ruled out: a size baked in by the 64x64 export trace. In `vae_encoder.onnx` every
  attention reshape takes its shape from the input at run time, as in the decoder.
  Remaining candidate: fp16 precision. The SD 1.5 encoder was fp16 (the decoder had been
  moved to fp32) and normalises over groups of about 4 million values at 1024.
  Tried, NOT verified: the export now writes the SD 1.5 encoder in fp32
  (`export_onnx_models.py`, 2026-12-03). To check: re-import anything-v5, rerun A6 (x2,
  pixel mode, seed 3). The `Encoded latent - min ... max ...` log line should be near the
  base latent's range and the mosaic gone; if it still reads about -20 .. 14, revert the
  change. A pixel-hires run with `--hires-strength` near 0 would show the encode -> decode
  round trip on its own. The fp32 encoder takes twice the VRAM at 1024, which may make the
  slow pixel pass slower (see the SD 1.5 hires speed item).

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

- SDXL VAE decode spills 5.5 GB into shared GPU memory at 1024.
  (QA pass 5, D1) With the LLM already unloaded: 162 MB before, 5,541 MB during the 7.6 s
  decode, dedicated peak 11,958 of 12,282 MiB. Step time is not affected. No baseline from
  earlier passes. Related: the VRAM-aware SDXL hires item.

- The exporter goes online for a config that is already cached.
  (QA pass 4, E0) `import_model.py` asks huggingface.co for the SD 1.5 config even when it is
  in the local cache, and fails with `CERTIFICATE_VERIFY_FAILED` behind an HTTPS-intercepting
  antivirus (Avast). `HF_HUB_OFFLINE=1` works around it. Try the local cache first, or fall
  back to it when the request fails. Since QA pass 5 the failure at least says so in one
  short line that names `HF_HUB_OFFLINE=1`.

- SD 1.5 hires pass 2 is several times slower than SDXL at the same size.
  (QA pass 4, A6/A7) 1.9-7.1 s/step at 1024 on anything-v5, against 0.36 s/step for SDXL at
  1024. Not explained; the QA guess (the static 64x64 UNet export run at 128x128) is
  unconfirmed.
  The same pass takes 1.9 s/step in latent mode and 7 s/step in pixel mode (same UNet,
  same size), so the pixel route's VAE encode at 1024 probably leaves the UNet short of
  VRAM. For the 1.9 s itself, a likely reason, not measured: the SD 1.5 UNet has
  self-attention at full latent resolution (16384 tokens at 128x128), SDXL has none there.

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

- Prompt enhancement always runs in "strong" mode.
  (`ImageGeneratorController`, `kEnhanceStrength` = 1.0) It no longer follows the img2img
  strength slider. A moderate default (0.5), or a setting, is still open: that wording has
  never been run through the real LLM.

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
  Same for Enhance replacing the text it rewrote instead of adding to it (the prompt grew
  to about 900 characters after four Enhance cycles): covered by the domain tests, not
  tried with the real LLM.
  Same for a full checkpoint that carries LoRA keys (`perfectdeliberate_v5SD15`, refused
  as a LoRA in QA pass 4): the inspector now accepts it, but the export of that file has
  never been run. Import `shared_vm/safetensorts/perfectdeliberate_v5SD15.safetensors`.
  Same for the selected model being kept across restarts (`lastModelId` in `config.json`):
  pick another model, restart, and check the Generate screen comes back on it.
  Same for the pinned import packages: no venv has been built from the pinned file. The
  next import re-runs `pip install -r`; on the machine the pins were read from it should
  change nothing. Wheels for Python 3.10 / 3.11 are unchecked.
  Same for the Model card note naming a registered model whose folder is missing: never
  looked at in the app.
  Same for the LoRA matching fixes (`lora_te1_` keys, UNet keys in the original block
  naming, each key matched only against its own component): covered by the domain tests,
  never run on a model. `JesscaTG_Style_IL` on juggernautXL should log UNet and text
  encoder patches instead of 0. The `proj_in` / `proj_out` base weights of SD 1.5 need a
  re-import of the model; then `goblin_v0.1a` should patch all 192 UNet layers.
  Same for the LoRA injectors releasing their weights after a load: compiled, never run.
  Check the `base weights and merged tensors released` log lines and that RAM drops back
  after an SDXL load with a LoRA (about 12 GB used to stay).
  Same for `python_env_setup.log` being written line by line: open it while a setup runs.
  Same for the Windows command-line quoting (`windowsCommandLine`): the rule is covered by
  the domain tests, but the Windows half of `Subprocess.cpp` that calls it has not been
  compiled or run since. Any import exercises it.
  Same for the new noise generator (`SdNoise.hpp`): the generator is covered by the
  domain tests, no image has been made with it. Every seed gives a new image, so the
  goldens must be re-captured on the GPU box before they are compared again.
  Same for Enhance freeing the image model before the LLM reloads: compiled, never run.
  After an SDXL generation an Enhance should take about 1 s once the LLM is loaded, the
  log should show `ModelManager: releasing 1 cached model(s) on request`, and the next
  Generate should reload the model (about 19 s). Check whether the SDXL step time still
  settles 15 % higher after an Enhance -> Generate cycle (372 -> 425 ms in QA pass 5).
  Same for the fp32 SD 1.5 VAE encoder (see the pixel-hires mosaic item): the export
  change has never been run. Re-import anything-v5 and rerun QA case A6.

- Small findings of QA pass 4, none investigated.
  - `import_source.json` stores a negative `mtime` (`-4662690312`); it is stable, so
    comparisons still work.
  - The LoRA strength field has no Ctrl+A (see "Numeric fields still edit by hand").
  - At the restored window size the Seed field is partly hidden behind Generate (see
    "Responsive layout for small windows").
  - LoRAs with 3x3 convolution layers (LoCon) are not supported: their base weights are
    not exported and the resnet block names are not translated.
  - Not a defect: an SD 1.5 LoRA patches 66 of its 72 text-encoder layers. The text
    encoder is exported with clip-skip 2 (`export_onnx_models.py`, penultimate hidden
    state), so encoder layer 11 is not in `text_encoder.onnx` and its 6 LoRA layers have
    nothing to patch (checked on anything-v5 with `goblin_v0.1a`). They could not change
    the output.
  - The import dialog reported "0:06 elapsed" after a 9-minute import. No cause found in the
    code (9:06 would be correct); ask for a screenshot next pass.
  - The app once took more than 3 s to exit after a long GUI session.

- Non-blocking import file picker with a typed-path fallback.
  The picker blocks the render loop, and without zenity (Linux) there is no way to enter a path.

- Non-ASCII paths in `Subprocess` on Windows.
  (plausible) The ANSI APIs probably fail on non-ASCII paths (accented user name or model
  file name). Move to the wide-char APIs; needs Windows to test.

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
