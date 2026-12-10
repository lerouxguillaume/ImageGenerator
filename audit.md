# Codebase audit: what is still open

An audit of `main` at `6b919ae`, made on 2026-12-05 by reading the code (nothing was
run, so every performance point is a candidate to measure, not a measured gain). This
file holds only what is still open. A fixed item is removed in the commit that fixes
it; the whole audit, with the fixed items, their commits, the lists of what is solid
and the effort tables, is this file at `e3b5a5d`.

The line numbers of the audit are left out: the files have changed since. "Seen again"
means the point was looked at in the code on 2026-12-10; the others are as the audit
found them and are to be read again before any work.

## Single responsibility

The weak area is the layer between the UI and the headless modules. Three files hold
most of it, and they have grown since the audit: `ImageGeneratorController.cpp` 2,241
lines (1,845 then), `SettingsPanel.cpp` 2,199 (1,575), `ResultPanel.cpp` 966 (806).

- **S1. `ImageGeneratorController` does eight jobs** (high value, medium effort). Step 3
  is done (`jobbuilder::build()`, headless, in `domain_tests`). Left, each a commit that
  changes no behaviour:
  1. `JobRunner`: owns the generation thread, the progress reset and the error
     callbacks; `launchGeneration`, `launchUpscale` and `launchDetail` repeat the same
     three blocks (output folder check, progress reset, `onError`).
  2. `EnhancerSession`: the LLM's fields and code regions as one state machine
     (`Unloaded, Loading, Ready, Parked, Enhancing`) in place of the flags
     `llmParked_`, `enhanceAfterLoad_`, `llmLoadFuture.valid()`, `llm.enhancing`.
  4. The catalogs (LoRA, upscaler, ControlNet, detector scans: one rescan, one result
     struct) and the model list, out of the controller; also the thumbnail loading, the
     CONTROLNET card's state and preview, the mask state.
- **S4. `SettingsPanel::render()` draws every card in one function** (870 lines at the
  audit), with about 45 hit rectangles as members that `handleClick()` reads back. Each
  card as its own small widget (`render(rect) -> height`, `handleEvent`) with its own
  rectangles lets a card be added without touching the others. `ResultPanel::render()`
  splits the same way: image, progress overlay, action bar, gallery, info column.
- **S5. The panels are data, widget and message bus at once** (do with S4). Almost all
  their state is public fields, and they talk to the controller through `...Requested`
  booleans that it polls and resets. A plain `SettingsState` struct owned by the
  controller, plus a list of `UiAction` returned by `handleEvent`, would separate the
  three roles. `ResultPanel` holds the atomics of the running job; they belong to the
  `JobRunner` of S1.
- **S6. Layering slips**, two left: `presets/PresetApply.cpp` includes the widget
  `SettingsPanel.hpp` (goes with S5); `sd/SdUtils.hpp` mixes fp16 conversion, the RNG
  and the latent-to-image conversion.
- **S7. `loadModels()` has two parallel branches** (`SdLoader.cpp`): "no LoRA" and
  "LoRA" each load every session, and the LoRA path already falls back to a plain load,
  so the first is a special case of the second. The choice of execution provider is
  spread over `#ifdef` blocks in five places; an `ExecutionPlan` value computed once
  would leave one. `ctx.dmlFailed` means "the GPU UNet failed" on any provider: the
  name misleads (seen again: still there).
- **S8. `ModelManager` is a hash map of one element** (seen again: still an
  `unordered_map`). The cache holds one model by design; an `std::optional` of key and
  instance does the same in a third of the code. Keep the key normalisation.
- **R9. Error text shared with the worker thread without a lock** (low, correct today):
  the generation thread writes the error title and message, the panel reads them only
  after `generationFailed` is true. Right only while every writer keeps that order. A
  small `JobStatus` with a mutex would make it safe by construction (with S1).

## Performance

Each step of a run is dominated by the UNet call, so nothing in the C++ around it
matters much. What is left is in the UI thread.

- **P2. Strings built on every frame**: the join of `positiveText()` to compare it with
  the last one, and the keys of `updateControlNetCard()`. A few hundred bytes a frame;
  a revision counter means changing the text widgets. Left as they are on 2026-12-06.
- **P4. Thumbnails are made from the full file at every start** (matters as the gallery
  grows): every image of the output folder is decoded at full size at each launch, and
  the folder is scanned again after every run. Options, cheapest first: load only the
  thumbnails near the visible part of the strip; a thumbnail cache on disk keyed by
  path and file time. (The resize itself is `cv::resize` with `INTER_AREA` since
  `eec0b41`. Whether the gallery strip still decodes every image was not read again;
  the dataset grid of the Train screen decodes only the rows in view.)
- **P5. The window redraws at 60 fps when nothing moves** (seen again:
  `setFramerateLimit(60)`), text wrapping included. A simple rule: redraw on an event,
  on a progress change, or at 10 fps otherwise.
- **P8. Small things in the run** (low): `encodePrompts()` built a `ClipTokenizer` on
  every run and the controller kept a second one (not read again); the denoising loop
  allocates five latent-sized vectors per step and flushes each log line twice.
- The two GPU candidates of the audit are in `roadmap.md`, "GPU memory: sessions that
  give back what they took": the ControlNet's corrections kept on the card (its
  point 11), and guidance as one UNet run of batch 2 (not recommended there: it needs
  a re-import).

## Import and parsers

- **I7. The Python packages are pinned at the top level only** (low): the packages the
  pins pull in (numpy, protobuf, tokenizers, huggingface_hub...) are not pinned, so two
  environments built a month apart can differ. Fix: a full lock (`pip freeze` of the
  validated environment, used as a constraints file), with hashes if the supply chain
  matters; it needs a re-validation of the exports.
- **F1. A LoRA file is read whole into memory** (the list half is fixed: it leaves out
  checkpoints, VAEs, ControlNets and files over 2 GB). Left: a filter on the tensor
  name in `loadSafetensors()`, so that only LoRA keys are read (it also removes the
  three full reads of the same file per model load: text encoder, UNet, second text
  encoder); and the headless `--lora` flag, which has no size check. Both need a golden
  run with a LoRA.

## Small things

- `runPipeline()` takes ten positional arguments, four of them raw pointers; `RunHooks`
  exists and `runPipelineOnImage()` takes it.
- `using namespace Helpers;` at file scope in eight UI files (seen again: eight).
- Rounding in `latentToImage()`: the float to 8-bit conversion truncates (seen again),
  so an image is darker by half a level on average. Not free: every golden changes. A
  decision, not an accident.
- `presets.json` has no version field (`config.json` has one): the file is an array, a
  version means making it an object, and an older build would then read no preset. To
  decide.

## What will hurt first as the app grows

1. **A feature more on the Generate screen**: each one so far added fields to both
   panels, a block to `update()`, a branch to `handleEvent()` and a near-copy of a
   `launch...()`. S1 and S4 are what keep the next one from adding 300 lines to the
   same files.
2. **A large output folder**: a full scan and decode (P4), a texture per image kept for
   the session, a flat list. Fine at hundreds, slow at thousands.
3. **A third model family**: `ModelType` is a two-value enum tested with
   `== ModelType::SDXL ? ... : ...` in many places. A small `ModelFamily` description
   (sizes, text encoders, memory estimate, id) looked up by type would turn most of
   those tests into data.
4. **More kinds of job**: generation, upscale and detail each have their own job
   struct, service method and launch function, and share one progress struct whose
   fields mean different things per job. A common `Job` interface fits the `JobRunner`
   of S1.
