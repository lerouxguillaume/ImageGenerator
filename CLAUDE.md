# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

**ImageGenerator** — C++20 / SFML application with embedded Stable Diffusion inference (ONNX Runtime). Python is used only by the model import pipeline, never at runtime.

This file is a **retrieval router** only. All implementation details live in `docs/`.

---

# Working rules (mandatory)

**1. Nothing happens without explicit approval.** The loop is:

1. The user asks something.
2. Claude investigates read-only (reading files, grep, `git log` / `git diff`) and proposes a solution.
3. The user approves or not.
4. Only after a yes does Claude act.

Anything that runs, changes or sends something needs that yes: file edits, builds, running the binary, debug / repro runs, scripts, subagents, commits, pushes, deploys / rsync to the share, deletions. Approval covers the proposal it was given for, not the following step. A QA report is answered with findings and proposed next steps, not with an investigation that runs things.

**2. One heavy process at a time.** Parallel debug runs have already saturated the RAM and crashed the machine. Builds, the app binary, sanitizer builds, Python model / export / reference scripts and subagents are never run in parallel or left in the background while another one starts. Before starting one: check the previous one has exited and that memory is available (`free -h`). Afterwards: kill leftovers (the app, Xephyr, Python).

---

# Build commands

```bash
# Configure (required after adding/removing .cpp files — project uses GLOB_RECURSE)
cmake -B build -DCMAKE_BUILD_TYPE=Release

# Build (incremental)
cmake --build build

# CPU + CUDA (Linux)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=ON \
      -DONNXRUNTIME_ROOT=~/libs/onnxruntime/onnxruntime-linux-x64-gpu_cuda13-1.32.0
cmake --build build

# Run
./build/image_generator
```

Tests: `ctest --test-dir build --output-on-failure` runs `domain_tests` (headless domain logic: tokenizer, prompt DSL, scheduler, safetensors parsing, registry, import id / resume plan, the Python environment's two states and the pip commands between them, config/preset load-save, `model.json` parsing, ONNX external-data index, LoRA key matching, the LoRA folder scan, output-path / gallery rules, generation data in the PNG and the history of an image, the detectors' catalog / decoders / skeleton layout, the image size rules, the live preview's frame and slot, the detailer's regions / areas / masks, the canvas of an extended image, the regions of a prompt per region, the contact sheet's layout, the recolour rule, the Train screen's rules (which folder opens, the datasets opened last, the grid, the caption's token line), the job built from the Generate screen — see docs/00_overview/build_system.md). Everything else (UI, the SD pipeline itself) is verified by running the binary / the golden harness.

The binary expects `models/vocab.json` and `models/merges.txt` in the working directory (CMake copies them post-build). Logs go to `Image_generator.log` (truncated at each launch; a second instance started while the first is alive logs to `Image_generator.<pid>.log` instead of clobbering it).

---

# Retrieval rules

- `docs/` is the source of truth — always follow links
- CLAUDE.md is an index only — never treat it as documentation
- Prefer `docs/` over CLAUDE.md for any implementation detail
- Priority order: lowest-numbered folder wins (00 > 10 > 20 > 30 > 90)
- If no doc covers a topic, treat behavior as unknown

---

# Subsystem index

## Overview & architecture
→ docs/00_overview/system_overview.md  
→ docs/00_overview/architecture_summary.md  
→ docs/00_overview/feature_guide.md (what the app can do and how, in the window and from the command line, for someone without the source; copied to the app folder as `FEATURES.md` at each deploy)  
→ docs/00_overview/gpu_memory.md (GPU memory detection: the reading, the meter in the top bar, the `fits` / `fitsBeside` checks; one caller, the hires mode "Upscaler")

## Build system
→ docs/00_overview/build_system.md

## Generation service — `GenerationService`
→ `src/controllers/GenerationService.hpp` (typed job structs)

Key facts:
- `GenerationJob` carries prompt, negative prompt, output path, params, model dir, and the `loraCompatible` capability flag (VAE-encoder availability is derived inside the pipeline from `model.json`, not passed on the job)
- `GenerationJob` (`src/controllers/GenerationJob.hpp`) is built by the headless `jobbuilder::build()` (`src/controllers/GenerationJobBuilder.{hpp,cpp}`) from a `jobbuilder::Request` that `launchGeneration` gathers: the seed, size, mask, LoRA and hires-mode rules live there and are tested in `domain_tests` — do not re-derive them in the controller
- `GenerationService::run()` handles single/multi-image generation; it returns `void`
- `GenerationService` uses `job.loraCompatible` to clear any LoRA entries defensively — it does not silently fall back
- `GenerationProgress` holds three nullable atomic pointers: `step` (denoising step counter), `currentImage` (1-based image index), and `stage` (`atomic<GenerationStage>*`), plus `preview` (`preview::Slot*`, the image forming at each step) — all owned by `ResultPanel`
- `GenerationCallbacks` carry typed `onResult` / `onError` functors; the service catches all exceptions internally and routes them through `onError` — exceptions never reach the caller thread
- `ImageGeneratorController::startGenerationTask` is a minimal thread spawner — it owns the `jthread` lifecycle and sets `generationDone`; it has no exception handling or business logic
- `cachedModelType_` is updated in `update()` on model change; `launchGeneration` and `launchEnhancement` use it — `inferModelType()` is only called from `update()`
- `GenerationStage` enum is in `src/enum/enums.hpp`; generation: `LoadingModel → EncodingText → (EncodingImage) → Denoising → DecodingImage → Done`
- `GenerationResult` returns raw output paths
- Each PNG generated in the app records its own generation data as text chunks (`src/gallery/ImageMetadata`); the Info column and the Reuse button of `ResultPanel` read it back through `src/gallery/RecordSummary` — docs/10_pipeline/generation_data.md
- The gallery is a flat, newest-first scan of `config.outputDir` (`.png`/`.jpg`); generated images are written directly there as `img_<timestamp>.png` (a batch writes `img_<timestamp>_1.png … _N.png`). The naming, scan, selection and delete-guard rules live in the headless `src/gallery/OutputGallery.{hpp,cpp}` — use them, do not re-derive paths

## SD Pipeline — `sd/SdPipeline.cpp → runPipeline()` (txt2img + img2img)
→ docs/10_pipeline/pipeline_orchestration.md  
→ docs/10_pipeline/scheduler.md (samplers and noise schedules: DPM++ 2M / Euler / Euler a, Karras / Normal, where the choice is kept)  
→ docs/10_pipeline/cfg_guidance.md  
→ docs/10_pipeline/sdxl_specifics.md  
→ docs/10_pipeline/dtype_handling.md  
→ docs/10_pipeline/cancellation.md  
→ docs/10_pipeline/gpu_fallback.md  
→ docs/10_pipeline/generation_data.md (what each PNG records about its own generation)
→ docs/10_pipeline/live_preview.md (live preview: the image forming at each step, made from the latent without the VAE; the slot between the generation thread and `ResultPanel`)
→ docs/10_pipeline/image_size.md (image size: what a model can run, the rule and the limits, the named sizes, the size of an Edit, the SIZE card, what was measured on 12 GB)
→ docs/10_pipeline/inpainting.md (mask rules, what happens at each step and at the end, `--mask`; extending an image, the headless `src/outpaint/` rule, `--extend`)
→ docs/10_pipeline/regional_prompt.md (a prompt per region: one UNet run per region at each step, mixed per latent cell; the headless `src/region/` rules and layouts, `--region`, the REGIONS card, what was seen on SD 1.5 and SDXL)
→ docs/10_pipeline/controlnet.md (ControlNet: the inputs added to the UNet at load, the ControlNet's session, the run at each step, the headless flags, the CONTROLNET card, SDXL and its memory rule)
→ docs/10_pipeline/detection.md (detectors: the folder and `detector.json`, the headless `src/detect/` rules, running a pose or a depth detector on the CPU, the skeleton drawing, `--headless-detect`, the harness's `detect` mode)
→ docs/10_pipeline/upscaler.md (image upscaler: files, description, tiling rules, running the model, the Upscale button, the hires mode "Upscaler" and its question, `--headless-upscale`)
→ docs/10_pipeline/contact_sheet.md (contact sheet: several images side by side in one; the headless `src/sheet/` layout rules, the batch switch, marking images in the gallery, `--headless-sheet`)
→ docs/10_pipeline/recolour.md (recolour: a painted area given a new colour with its lighting kept; the headless `src/recolour/` rule, the Recolour row of the Edit card, `--headless-recolour`)
→ docs/10_pipeline/detailer.md (detailer: the faces of a finished image redrawn at the model's size and laid back; the headless `src/detail/` rules, a pipeline run on an image in memory, `--headless-detail`)

## Model system — `SdLoader.cpp`, `ModelManager`
→ docs/20_models/model_loading.md  
→ docs/20_models/model_cache.md  
→ docs/20_models/adding_new_model.md

## LoRA system — `LoraInjector`
→ docs/30_lora/lora_overview.md  
→ docs/30_lora/lora_key_format.md  
→ docs/30_lora/lora_matching.md  
→ docs/30_lora/lora_caching.md  
→ docs/30_lora/lora_debugging.md
→ docs/30_lora/lora_training.md (training a LoRA: `scripts/train_lora.py`, run by hand, SDXL only; its rules in `scripts/lora_train_rules.py`)

## ONNX / external weights
→ docs/40_onnx/external_data.md  
→ docs/40_onnx/onnx_indexing.md  
→ docs/40_onnx/onnx_parsing.md

## Export pipeline
→ docs/50_export/export_overview.md  
→ docs/50_export/export_validation.md  
→ docs/50_export/sdxl_fp16_fixes.md

## Import pipeline — `src/import/` (`SafetensorsInspector`, `ModelImporter`, `PythonEnvManager`, `ImportedModelRegistry`)
→ docs/55_import/import_pipeline.md

Key facts:
- Entry point: Menu → "Import Model" button → `ImportModelModal`
- The same dialog imports a ControlNet file: it goes to `<config.controlnetDir>/<id>/` through a `.staging` folder and is never added to the registry (docs/55_import/import_pipeline.md, "A ControlNet file")
- Python is required to import, not to run — managed venv is set up automatically on first use
- The venv has two states, light (default) and cuda (CUDA torch + `onnxruntime-gpu`, same versions): the rules and the pip commands are the headless `src/import/PythonEnvPlan.{hpp,cpp}`, the switch is `--headless-python-env light|cuda` (docs/55_import/import_pipeline.md, "The two states") — do not write pip commands elsewhere
- Venv lives in `localDataDir()`, not next to the binary, to avoid shared-drive failures on Windows (`%LOCALAPPDATA%\ImageGenerator\python_env\`)
- Full setup log at `<localDataDir>/python_env_setup.log` — check this when import fails
- Imported models land in `models/imported/<id>/` with an extended `model.json` (`capabilities` block)
- Registry at `models/imported/registry.json` — updated after each successful import
- Never read `ModelImporter::getOutputDir()` / `getModelId()` before `State::Done`
- **Model discovery is registry-only** — `ImageGeneratorController` reads `ImportedModelRegistry` to populate the model list; there is no filesystem scan of a model base directory
- The registry is watched by mtime in `ImageGeneratorController::update()` — newly imported models appear automatically when the user navigates to the generator screen
- `ImportedModel` carries `ModelCapabilities` (`vaeEncoderAvailable`, `loraCompatible`) populated from `model.json` at registry load time; defaults to `true` for models without a capabilities block
- `SettingsPanel` holds a single `std::vector<ModelEntry> models` (id, displayName, path, `ModelType`, `ModelCapabilities`), populated by the controller from `ImportedModelRegistry` in one loop. Access the selection via `currentModel()` (nullptr when empty); the derived helpers `currentModelVaeEncoderAvailable()` / `currentModelLoraCompatible()` / `currentModelHiresCapable()` / `currentModelPixelHiresCapable()` / `currentModelType()` are one bounds check + field access over it (`hiresCapable` and `pixelHiresCapable` both default false when the model.json key is absent, unlike the other two capability flags; `pixelHiresCapable` = dynamic-shape VAE encoder → the Pixel hires upscale mode is offered, else the mode is forced to Latent). The LoRA button is hidden and the strength slider is replaced with a note when the selected model lacks the capability

## LLM prompt enhancement — `OrtLlmEnhancer` (optional)
→ docs/60_llm/llm_overview.md  
→ docs/60_llm/prompt_transform.md  
→ docs/60_llm/json_parsing.md

## UI system — SFML, `MultiLineTextArea` (resizable window, token chips, compiled preview)
→ docs/70_ui/ui_architecture.md  
→ docs/70_ui/multiline_textarea.md

UI theme facts:
- `Theme` (`src/ui/Theme.h`) is the sole UI styling source for colors, metrics, and typography — read via `Theme::instance().colors()` / `.metrics()` / `.typography()`. The old `constants.hpp` compatibility layer has been removed.
- prefer reading current UI behavior from `docs/70_ui/ui_architecture.md` before inferring from older helper usage

Train screen facts:
- `TrainView` + `TrainController`, a third screen reached from the menu, with five pages: a dataset (any folder but the output folder), adding images from the output folder, the caption of an image, the training (settings, checks, run, stop), the sheet of the epochs — docs/70_ui/ui_architecture.md, "Train screen"
- what the checks before a training read from the computer is `train::gatherCheckInput` (`src/train/TrainSetup`), shared with `--headless-train`, run off the UI thread; the card is read after `ImageGeneratorController::giveBackModels`
- the sheet of the epochs (a fifth page: one image per file of a run, same prompt and seed) is the headless `src/train/EpochSheet.{hpp,cpp}` (`epochFiles`, `sheetParams`, `sheetJob`, `EpochSheetRunner`, `keptEpoch`, `keepEpoch`, `triggerWordOf`, `withTriggerWord`); what it takes from the Generate screen is `ImageGeneratorController::sheetBasis` — docs/30_lora/lora_training.md, "The sheet of the epochs"
- its rules are the headless `src/train/TrainScreen.{hpp,cpp}` (`openRefusal`, `withRecent`, `gridLayout`, `gridCellAt`, `countsLine`, `tokensLine`) and what it writes into a dataset goes through `src/train/TrainDataset` (`addImage`, `planIncoming` / `addIncoming` for files given from outside, `writeCaption`, `setLeftOut`; nothing deletes an image) — do not re-derive them in the view or the controller

## Preset system — `PresetManager` (DSL-backed)
→ docs/80_presets/preset_overview.md

## Prompt DSL — `src/prompt/` (parse / compile / merge / JSON)
→ docs/85_prompt/prompt_dsl.md

## Debugging
→ docs/90_debug/common_failures.md  
→ docs/90_debug/performance.md  
→ docs/90_debug/golden_harness.md

---

# Critical invariants

- Never hard-code fp16 dtype — use `ctx.unetExpectsFp32` / `ctx.vaeExpectsFp32` / `ctx.vaeEncoderExpectsFp32`
- Never hard-code `0.18215f` as the VAE scaling factor — use `ctx.vaeScalingFactor` (SDXL default is `0.13025`)
- Never pass `ctx.run_opts` to VAE `Run()` — use `Ort::RunOptions{nullptr}`, or the VAE's own run options carrying only the shared pool's give-back (last decode of an image, encode before a hires second pass; `SdVae.hpp`)
- Never call `encodeImage()` without checking `ctx.vaeEncoderAvailable` first — session is null when `vae_encoder.onnx` is absent
- Never reset `ctx.run_opts` manually in `runPipeline()` — `ModelManager::get()` owns this
- Never call `cpu_unet` with `ctx.session_opts` — must use `ctx.cpu_session_opts`
- Never call `AddExternalInitializers` on shared opts — `Clone()` first
- Never use `operator[]` on `ModelManager` cache — use `emplace + std::move`
- Never create local `LoraInjector` — use references from `s_injectors`
- Never destroy `LoraOverrides` before `Ort::Session` constructor returns
- Never mask the padding for the CLIP text encoders — a legacy `attention_mask` input is fed all ones, and new exports have no such input (docs/10_pipeline/pipeline_orchestration.md)
- Never pad the SDXL second text encoder (OpenCLIP-G) with the end-of-text token — its padding is id 0; CLIP-L keeps end-of-text
- Never store a raw prompt string as internal state — use `Prompt` DSL
- Never replace LLM-enhanced text directly — always merge via `PromptMerge::merge()`
- Never scan a model base directory for `unet.onnx` — use `ImportedModelRegistry::list()` for all model discovery
- Model display name comes from `SettingsPanel::ModelEntry::displayName` — enforced by construction; never re-derive it from `path.filename()`
- Persisted model references (presets `modelId`, `AppConfig::modelConfigs` keys) use the stable model id (`ModelEntry::id`), never the display name
