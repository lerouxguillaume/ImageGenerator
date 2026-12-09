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

Tests: `ctest --test-dir build --output-on-failure` runs `domain_tests` (the headless rules of every subsystem; the list is in docs/00_overview/build_system.md). Everything else (UI, the SD pipeline itself) is verified by running the binary / the golden harness.

The binary expects `models/vocab.json` and `models/merges.txt` in the working directory (CMake copies them post-build). Logs go to `Image_generator.log` (truncated at each launch; a second instance started while the first is alive logs to `Image_generator.<pid>.log` instead of clobbering it).

---

# Retrieval rules

- `docs/` is the source of truth — always follow links
- CLAUDE.md is an index only — never treat it as documentation
- Prefer `docs/` over CLAUDE.md for any implementation detail
- Priority order: lowest-numbered folder wins (00 > 10 > 20 > 30 > 90)
- If no doc covers a topic, read the code: the docs hold the decisions, the measurements and the traps, not what each class contains

---

# Subsystem index

## Overview & architecture
→ docs/00_overview/system_overview.md  
→ docs/00_overview/architecture_summary.md  
→ docs/00_overview/feature_guide.md (what the app can do, for someone without the source; deployed as `FEATURES.md`)  
→ docs/00_overview/gpu_memory.md (GPU memory detection, the meter, the `fits` checks)  

## Build system
→ docs/00_overview/build_system.md

## Generation service — `GenerationService`
→ docs/10_pipeline/generation_service.md (the job, its builder, progress, callbacks, the gallery's files)

## SD Pipeline — `sd/SdPipeline.cpp → runPipeline()` (txt2img + img2img)
→ docs/10_pipeline/pipeline_orchestration.md  
→ docs/10_pipeline/scheduler.md (samplers and noise schedules)  
→ docs/10_pipeline/cfg_guidance.md  
→ docs/10_pipeline/sdxl_specifics.md  
→ docs/10_pipeline/dtype_handling.md  
→ docs/10_pipeline/cancellation.md  
→ docs/10_pipeline/gpu_fallback.md  
→ docs/10_pipeline/generation_data.md (what each PNG records about its own generation)  
→ docs/10_pipeline/live_preview.md (the image forming at each step)  
→ docs/10_pipeline/image_size.md (size rules and limits, the SIZE card, what was measured on 12 GB)  
→ docs/10_pipeline/inpainting.md (masks, `--mask`; extending an image, `src/outpaint/`, `--extend`)  
→ docs/10_pipeline/regional_prompt.md (a prompt per region, `src/region/`, `--region`, the REGIONS card)  
→ docs/10_pipeline/controlnet.md (ControlNet: load, the run at each step, flags, the CONTROLNET card, SDXL memory rule)  
→ docs/10_pipeline/detection.md (pose / depth detectors, `src/detect/`, `--headless-detect`)  
→ docs/10_pipeline/upscaler.md (image upscaler, tiling, the hires mode "Upscaler", `--headless-upscale`)  
→ docs/10_pipeline/contact_sheet.md (several images side by side, `src/sheet/`, `--headless-sheet`)  
→ docs/10_pipeline/recolour.md (a painted area recoloured, `src/recolour/`, `--headless-recolour`)  
→ docs/10_pipeline/detailer.md (faces redrawn at the model's size, `src/detail/`, `--headless-detail`)  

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
→ docs/30_lora/lora_training.md (training a LoRA: `scripts/train_lora.py`, `--headless-train`, the sheet of the epochs; SDXL only)  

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

## LLM prompt enhancement — `OrtLlmEnhancer` (optional)
→ docs/60_llm/llm_overview.md  
→ docs/60_llm/prompt_transform.md  
→ docs/60_llm/json_parsing.md

## UI system — SFML, `MultiLineTextArea` (resizable window, token chips, compiled preview)
→ docs/70_ui/ui_architecture.md  
→ docs/70_ui/multiline_textarea.md  
→ docs/70_ui/ui_architecture.md, "Train screen" (`TrainView` + `TrainController`, five pages); the training itself: docs/30_lora/lora_training.md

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

Rules that live in one headless place; use them, do not re-derive them in a view or a controller:
- a generation job: `jobbuilder::build()` (`src/controllers/GenerationJobBuilder`)
- output and gallery paths: `src/gallery/OutputGallery`
- pip commands and the two states of the Python packages: `src/import/PythonEnvPlan`
- the Train screen: `src/train/TrainScreen`, `TrainDataset` (nothing deletes an image), `TrainSetup` (`gatherCheckInput`), `EpochSheet`
- UI colours, metrics and typography: `Theme::instance()` (`src/ui/Theme.h`)
- a new command-line flag goes in `kKnownFlags` (`HeadlessArgs.hpp`) with its number of values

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
- Never read `ModelImporter::getOutputDir()` / `getModelId()` before `State::Done`
- Never scan a model base directory for `unet.onnx` — use `ImportedModelRegistry::list()` for all model discovery
- Model display name comes from `SettingsPanel::ModelEntry::displayName` — enforced by construction; never re-derive it from `path.filename()`
- Persisted model references (presets `modelId`, `AppConfig::modelConfigs` keys) use the stable model id (`ModelEntry::id`), never the display name
