# Architecture Summary

Image generator is structured around a strict separation of:

- UI layer (SFML)
- Control layer (controllers)
- Prompt DSL layer (parse / compile / merge)
- Inference layer (ONNX runtime pipeline)
- Preset layer (file-backed configuration persistence)

---

# Component structure

Views:
- `MenuView` — top-level launcher with `Generate Images` and `Import Model`
- `ImageGeneratorView` — the single generate/edit composition root; txt2img by default, img2img when an input image is attached
- `ImageGeneratorView` remains thin and delegates `render()` to shared panels

Panels (own state + rendering + event handling):
- `MenuBar` — top bar: Back, title, Presets dropdown, Settings
- `SettingsPanel` — left panel: prompts/preview, model + LoRA selectors, sliders; shows the input-image/strength controls when an image is attached
- `ResultPanel` — right panel: image display, Generate/Cancel, progress, gallery actions (incl. **Edit** = attach the shown image as img2img input)
- `LlmBar` — bottom bar: LLM toggle, instruction, Enhance (shown when a prompt enhancer is loaded)
- `SettingsModal` — settings overlay modal

Controller (`ImageGeneratorController`):
- A single instance drives the one generate/edit screen
- Thin coordinator: routes events to panels, acts on their action flags
- Owns async operations: model registry read / LoRA scan, LLM load, folder browse, generation thread
- Updates DSL display state (token chips, compiled preview) every frame
- Accesses panels directly via `view.panelName.*`

Import system:
- `MenuController` owns `ModelImporter`, `ImportedModelRegistry`, and `ImportModelModal`
- `ModelImporter` runs the full import flow on a background thread (inspect → venv setup → subprocess → validate → register)
- `ImportModelModal` is an overlay modal; controller calls `renderOverlay()` each frame after `menuScreen.render()`
- Venv is placed in `localDataDir()` (platform-appropriate local path) to avoid shared-drive limitations

UI theme system:
- `Theme` centralizes `UiColors`, `UiMetrics`, and `UiTypography` and is the sole styling source
- all rendering helpers and views consume theme tokens directly via `Theme::instance()`
- the old `src/enum/constants.hpp` compatibility layer has been removed

---

# Prompt DSL architecture

```
raw text (UI)
    ↓ PromptParser::parse()
Prompt DSL { subject, styles, positive[], negative[] }
    ↓ PromptMerge::merge()  ← optional LLM patch
merged Prompt DSL
    ↓ PromptCompiler::compile(dsl, ModelType)
prompt string → inference pipeline
```

The DSL is re-parsed from text areas on every relevant operation (generation, preset save,
LLM enhancement, per-frame display update). It is not stored as persistent UI state.

---

# Generation service architecture

`GenerationService` sits between the controller and the pipeline. It owns:
- `sd::runPipeline()` invocation
- The final `Done` stage transition after the pipeline returns
- Error handling — exceptions are caught internally and routed through typed callbacks

**Progress** is reported via `GenerationProgress` — three nullable atomic pointers:

| Field | Type | Owner |
|---|---|---|
| `step` | `atomic<int>*` | denoising step counter (1…numSteps) |
| `currentImage` | `atomic<int>*` | 1-based image index |
| `stage` | `atomic<GenerationStage>*` | typed pipeline phase (see `src/enum/enums.hpp`) |

**Typed result/error events** are delivered via callbacks passed alongside progress:

| Struct | Callback | Fired when |
|---|---|---|
| `GenerationCallbacks` | `onResult(GenerationResult)` | generation completed successfully |
| `GenerationCallbacks` | `onError(std::string)` | exception caught during generation |

`GenerationService::run()` returns `void`. The controller registers `onError` to write to `ResultPanel` atomics; `onResult` is optional (gallery refresh is driven by `generationDone` polled in `update()`).

Generation stage sequence: `LoadingModel → EncodingText → (EncodingImage) → Denoising → DecodingImage → Done`

**Controller thread boundary**: `ImageGeneratorController::startGenerationTask` is a minimal thread spawner — it owns the `jthread` lifecycle and sets `generationDone` after the task returns. Exception handling and result routing are entirely the service's responsibility.

---

# SD pipeline architecture

The pipeline is a linear graph:

CLIP → UNet (CFG loop) → Scheduler → VAE → Image

Each component is:
- stateless per call
- driven by `GenerationContext` (the loaded model), `Conditioning` (the run) and `PassGeometry` (the pass)
- cached via ModelManager

---

# Model system architecture

Two-layer model system:

1. SdLoader
  - Resolves model.json
  - Builds ModelInstance

2. ModelManager
  - Caches ModelInstances by ModelCacheKey
  - Prevents redundant session creation

---

# LoRA architecture

LoRA injection occurs at model load time:

- ONNX external initializer patching
- weight merging via safetensors
- suffix-based tensor matching

No runtime graph mutation occurs.

---

# Execution isolation model

Each generation run:
- clones session options
- resets run_opts
- isolates cancellation state

---

# Platform module (`src/platform/`)

What asks the OS for something outside the pipeline is in one place:

- `ExecutablePath.{hpp,cpp}`: `platform::executableDir()`, the folder of the running
  executable, asked once (the working directory when the OS cannot say). `main`, the two
  controllers and `sd::resourceDir()` (a one-line wrapper kept for the pipeline code) go
  through it. Do not compute it anywhere else. `platform::appPath(configured)` gives a
  file or folder of the app as an absolute path (as typed when absolute, else from the
  executable's folder; `absoluteFrom` is the rule, in `domain_tests` through
  `gallery::absoluteOutputDir`). `config.json`, `presets.json`, the output folder and
  the LoRA, upscaler, ControlNet, detector and LLM folders of the settings are opened
  through it, never by their relative name: on Windows an open file dialog moves the
  working directory of the whole process until it closes, and the app goes on running
  meanwhile (QA pass 16: an image that ended with the dialog open was not written).
  What the user typed stays as typed in `config.json` and in the settings window.
- `FileDrop.{hpp,cpp}`: files dropped on the window from the Explorer (Windows only; SFML has no such event): `OleInitialize` + `RegisterDragDrop` on the window's handle with an `IDropTarget` that takes `CF_HDROP` only; all on the UI thread. `enableFileDrop`, `setFileDropWanted`, `filesHeldOver`, `takeDroppedFiles`; nothing on Linux.
- `FileDialogs.{hpp,cpp}`: `pickFiles(title, filter, startDir)` is `pickFile` with several files selectable (Windows: `IFileOpenDialog` with `FOS_ALLOWMULTISELECT`; Linux: `zenity --multiple`, one path a line, read by `chosenPaths`).
- `FileDialogs.{hpp,cpp}`: `pickFolder(startPath)` and `pickFile(title, filter,
  startDir)`. Windows: the system dialogs, wide strings; the folder chooser is the
  Explorer's own dialog in its folder mode (`IFileOpenDialog` with `FOS_PICKFOLDERS`:
  the same window as the file chooser), and the old tree of folders
  (`SHBrowseForFolderW`) only when that dialog cannot be made. Linux: `zenity`, started
  through `Subprocess` with an argument vector, never a shell line (a folder name with a
  quote is one argument like any other). Both calls block until the chooser is closed.
  The folder chooser of a settings field starts on `platform::dialogStartFolder` of the
  field (`ExecutablePath`, in `domain_tests`): the folder as the app reads it, absolute,
  with the system's separators, or the nearest existing folder above it. The two file
  choosers start the same way, each on a folder of its own: the import dialog on the
  folder of the file in its field, of its last pick, or of the last pick of the session
  before (`importDir` in `config.json`, written when a file is chosen), the control image on the folder
  of the card's image, of its last pick, or the output folder (with no start folder
  Windows opens the one any chooser of the app used last).
  On Windows the choosers are dialogs of the app's window (`setDialogOwner`, called
  once by `App`): they stay above it and it takes no click until they are closed, while
  it goes on drawing. Without an owner a click on the app left the chooser behind it.
- `ZenityCommand.{hpp,cpp}`: the headless part of the Linux chooser, in `domain_tests`:
  the argument vector, and the answer picked out of what `zenity` wrote (`Subprocess`
  gives stdout and stderr mixed, and GTK writes warnings: the answer is the last line
  that names something that exists).

From the window a chooser is never called on the UI thread: it is run through
`DialogTask` (`src/controllers/DialogTask.hpp`), a detached thread with a result that is
polled each frame. One dialog at a time per task (a click with the dialog open is
dropped), and closing the app does not wait for an open dialog (on Windows the window
cannot be closed while one is open: it is the dialog's owner). The three users: the
folder buttons of the settings window, "Choose image" on the CONTROLNET card, Browse in
the import dialog.

---

# Key design decisions

The system prioritizes:
- determinism over flexibility
- caching over recomputation
- static graphs over dynamic graph editing
- DSL as source of truth for prompts, not raw strings
