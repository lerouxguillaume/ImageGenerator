# Generation service — `GenerationService`

Typed job structs: `src/controllers/GenerationService.hpp`.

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
