# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

**ImageGenerator** — C++20 application with embedded Stable Diffusion inference (ONNX Runtime). Python is used only by the model import pipeline, never at runtime.

**The window is Qt** (Qt 6.12, Qt Quick: `src/window`, the `window` library). Qt stays in `src/window`: no other target has its include paths, `main.cpp` includes no Qt header, and a command makes no Qt object. How its code is built (a page decides layout only, every action a command, one small object per concern) is `docs/ui.md`, "Patterns". The window of before was SFML (`src/ui`, `src/views`, `src/controllers`, `src/app.*`) and left with the merge of the `qt` branch; to read how it did something: `git show b024ba0:src/controllers/ImageGeneratorController.cpp`.

**The `engine` branch** (on `main` since 2026-12-18) moves the generation from ONNX Runtime in C++ to PyTorch in a Python process of its own, the engine, behind `sd::Pipeline`'s interface (`roadmap_engine.md`: why, the shape, the steps). Since its step 1 the import makes the engine's folders (`engine/convert/checkpoint.py`, `"format": 2` in `model.json`) and the app lists only those. The engine is the Python package `engine/` (started as `python -m engine`; how it talks with the app is `engine/protocol.md`; its tests are `tests/engine/`, in `ctest` as `engine_tests`, `engine_ruff`, `engine_pyright`: `docs/build_system.md`). The app's end of it is `src/engine` (`engine::Client`, which starts the process, makes one request at a time and deals with a crash, a hang or a cancel not answered; the message types are `EngineMessages.hpp`, never written by hand elsewhere), tested against a fake engine (`domain.engine`). Since step 2's point C `sd::Pipeline::run` routes by the model's format: a folder of the engine's to `sd::runThroughEngine` (`src/sd/engine/EngineRun`; the job and what is refused as not built yet are `src/engine/EngineJob`, `engine::whyNotYet`), which makes an image from a prompt only; an ONNX folder of an earlier import given with `--model-dir` to the ONNX runtime described below (the golden harness, the runtime tests). The engine's model and the cache's are never on the card together: both are behind the pipeline's `releaseModels` and `noModelLoaded`.

This file holds the working rules, the build commands and the invariants.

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

Every build is made with GCC 16: on Linux the one in `~/libs/gcc-16.2.0/` (`scripts/build_gcc.sh`), which the presets name; `cmake -B build` alone takes the system's GCC 13 and the configure refuses it. For Windows, `bash scripts/build-windows.sh --cuda --genai` with the box's MinGW 16.2 (`docs/build_system.md`, "The compilers").

```bash
# Configure (a new .cpp goes in its target's list in CMakeLists.txt; the configure refuses one in no list)
cmake --preset cpu

# Build (incremental)
cmake --build --preset cpu

# CUDA (Linux), in build-cuda/
cmake --preset cuda
cmake --build --preset cuda

# Run
./build/image_generator
```

Tests: `ctest --preset cpu` runs `domain_tests` (the headless rules of every subsystem), one entry per area; `./build/domain_tests models` runs them in one process and prints the count of all the checks. It also runs `runtime_tests` (CPU build only): the real loader, model cache and pipeline on a toy model of a few kB (`tests/runtime/`), which checks the path of a run and not its image. Everything else (UI, the images of the real models) is verified by running the binary / the golden harness.

The binary expects `models/vocab.json` and `models/merges.txt` in the working directory (CMake copies them post-build). Logs go to `logs/<start>_<kind>_<pid>.log` beside the binary, one file per run, never written over (`window`, or the command's name; a command opens it at its first log line, so `help`, `--version` and a refused command line make no file, and prints its path last); past 20 MB a run goes on in `<run>.tail.log`; each start removes the runs past the 30 newest, 14 days or 200 MB (`src/log/LogRetention`), never one in use.

---

# Docs

**The code is the source of truth for what the code does.** Read it, and its comments, before anything else. Five docs are kept, for what the code cannot say:

- `docs/feature_guide.md`: what the app can do, in the window and from the command line, for someone without the source. Copied to the app folder as `FEATURES.md` at each deploy; the QA agent on Windows works from it.
- `docs/build_system.md`: the builds (Linux, CUDA, the Windows cross-build), the libraries and their versions, the tests.
- `docs/golden_harness.md`: running the golden harness, what makes a golden stale.
- `docs/ui.md`: the window (its patterns, the behaviours that were decided, the traps).
- `docs/import.md`: the import's rules and their reasons, the Python packages (the computer's: light or CUDA).

**Writing.** After a change, update `feature_guide.md` when something the user sees or types changed, and one of the four others only when a decision or a trap it holds changed. Do not describe new fields, functions or files in a doc: a reason goes in a comment beside the code. `qa.md`, `backlog.md`, `roadmap.md` and `ideas.md` are working files and are kept up as before.

**The docs of before.** Until 2026-12-09 `docs/` had 50 files, one or more per subsystem (pipeline, models, LoRA, ONNX, export, LLM, presets, prompt DSL, debugging). They were removed because nobody read them; a comment or a note that names a `docs/...` file that is not there means that version. To read one when a "why" is missing from the code:

```bash
git ls-tree -r --name-only a282991 docs/          # the list
git show a282991:docs/10_pipeline/controlnet.md   # one file
```

---

# Critical invariants

Rules that live in one headless place; use them, do not re-derive them in a view or a controller:
- a generation job: `jobbuilder::build()` (`src/job/GenerationJobBuilder`)
- output and gallery paths: `src/gallery/OutputGallery`
- the gallery's thumbnails on disk (where, when stale, which go): `src/gallery/ThumbCache`; made by `gallery::ensureThumb` (`src/gallery/ThumbFile`)
- the favourites of an output folder (their file there, which a broken one never loses): `src/gallery/Favourites`; the window reads and changes them through `window::FavouriteImages`
- deleting an image (to the output folder's trash, with a line in the record of deletions), Undo and emptying: `src/gallery/Trash` (`gallery::deleteImage`); nothing else removes an image file; what it holds (`gallery::inTrash`) is read by `window::TrashImages`, whose first read of a folder removes what is older than `gallery::kTrashKept`
- pip commands and which Python packages a computer gets (never a choice: `pyenv::stateOf`, `pyenv::wantedFor`): `src/import/PythonEnvPlan`
- what an import leaves (`.staging`, `<id>.old`): touched only with the model store's import lock taken (`model_store::importLock`, `src/import/ModelStore`), which an import holds for its whole run; whether another instance runs is the claim `main()` takes first (`Logger::isPrimaryInstance`), never the log's opening
- the Train screen: `src/train/TrainScreen` (which folder opens, the datasets opened last, where a new one goes, what an image of the grid says), `Captioning` (the caption being written: which image, when leaving it writes), `TrainStep` (the training's fields, why Start is not offered, the rows of the checks, the words of a run and of a removal), `PickStep` (which training Pick the best is on, why its sheet cannot be made, why a file cannot be put in the LoRA list), `TrainDataset` (nothing deletes an image), `TrainSetup` (`gatherCheckInput`), `EpochSheet` (the sheet of a training's files; made by `makeEpochSheet` as a job of the waiting line, `EpochSheetJob`), `TrainHistory` (a training's record, the list, what a removal removes); the window's open dataset and its images are `window::DatasetImages`, which the Library's "Add to a dataset" goes through too; a training from the window is `window::TrainPage`'s, and while it runs every job is refused through `JobQueue::setCardHolder`; Pick the best is `window::PickPage`'s
- the guide of Create (on, the ControlNet of each family, the image and how it is read, when its preview is asked for): `controlnet::CardState` (`src/controlnet/ControlCardState`); it changes only through it, the pages read it through `window::Guide`, and a run takes it by `jobbuilder::guideOf`
- the boxes of Regions (drawn, moved, sized, their texts, the layouts, why a run waits for one): `region::Boxes` (`src/region/RegionBoxes`); they change only through it, the pages reach it through `window::RegionBoxes`
- an Edit's source and what belongs to it (how much may change, the mask, what its area starts from, its soft edge and its colour for Recolour, the brush, the sides to extend): `edit::Session` (`src/edit/EditSession`); the window's is held by `create::Toolbox`, which alone changes its source, reached through `window::ImageTools`, and a run takes it by `jobbuilder::startFrom`
- the tools beside the image of Create and which one is in hand, what Generate is called with it and why it waits: `create::kTools`, `create::Toolbox` (`src/create/Tools`)
- the LoRA list of the window (the ticks, the strengths as typed and as numbers, which rows the selected model's family shows, what a run takes): `lora_catalog::Picks` (`src/lora/LoraPicks`); a tick or a strength changes only through it; the pages read it through `window::LoraChoice`, and a command names a LoRA by its file name
- the lists read from folders (LoRAs, upscalers, ControlNets, detectors), when each is read again, and the watch of the model list's file: `catalogs::Watcher` (`src/catalogs/CatalogWatcher`); the window acts on what `look()` says was read again (`window::DiskWatch`) and scans no folder itself
- the window's settings (`config.json`): `settings::Store` (`src/config/SettingsStore`); a screen reads `get()` and changes them through `change()`, nothing else calls `AppConfig::save`; the folders of the Settings page, and whether one typed can be taken: `settings::kFolders`, `settings::whyNotFolder` (`src/config/SettingsFolders`), read through `window::SettingsPage`
- the Models page (each card's text, why a thing cannot be used from there, which model may be forgotten: only one whose folder is missing, `ImportedModelRegistry::forget`, nothing on disk touched): `models_page` (`src/models/ModelsPage`), read through `window::ModelsPage`; a use goes through the owner of that choice (`window::ModelChoice`, `LoraChoice`, `UpscaleChoice`); its Import view (the steps, what a file is, why one is refused, the end): `import_view` (`src/import/ImportView`), read through `window::ImportPage`, which runs `ModelImporter` as the `import` command does
- a model family's own figures (id, name, sizes, hires ceilings, VAE factor, memory, preview) and the parse of a family id, which refuses an unknown one: `src/family/ModelFamily.hpp` (`modelfamily::of`, `modelfamily::fromId`); never compare an arch or type string with `"sdxl"`
- a colour, a size, a text size or a time of the window: a token of `src/window/tokens.json`, read in a page as `Theme.<name>` (`Theme.qml` is written from it at the configure, `cmake/GenerateTheme.cmake`); none is written in a `.qml` file, which `scripts/check_qml_tokens.sh` (`ctest`, `qml_tokens`) refuses; an icon is a path of `src/window/icons.json`, drawn by `Icon { path: Icons.<name> }`; a new component is added to the page of them all (`Components.qml`, `window --debug-components`)
- an action of the window (Generate, Cancel, a change of screen, a panel opened or closed): a command of the table `src/command/CommandTable.hpp`, run through `window::Commands`, which the window gives what each does (`WindowMain.cpp`); a button carries its command (`command: "create.generate"`) and a page calls no object's action itself; who is shown what before a run is `command::planOf`; `scripts/check_qml_commands.sh` (`ctest`, `qml_commands`) refuses a command a page names that the table does not have
- the size, the steps, the guidance, the seed, "Sharpen during the run", the count of images and their sheet of Create (the size kept by its name across the families, steps, guidance and that tick per model until the app closes), and the file Create shows once a run is over (`create::shownAfter`): `create::RunChoices` (`src/create/RunChoices`); the pages read it through `window::RunSettings`
- an image opened in Create: `gallery::planReuse` (what is installed of it) and `create::openedOf` (`src/create/FromImage`); what Create has no control for (a sampler, a size without a name, a rescale, a pass of other figures) is `create::Given`, held by `create::RunChoices` and shown with a cross each: nothing of an image counts in a run without being seen
- the images made since the app was opened and which one Create shows (the view follows a run unless another image is picked, what is shown after a delete, what Undo brings back): `create::ImageStrip` (`src/create/ImageStrip`), changed only through `window::ShownImage::change`
- the Library's list of the output folder (when it is read again, what changed between two reads): `library::ImageList` (`src/library/ImageList`); the pages read it through `window::LibraryImages`, and a thumbnail by `window::LibraryThumbs`, which makes those in sight only
- the search and the filters of the Library (what an image is found by, what the menus list, why the open image stays in the list): `library::Filter`, `library::Index`, `library::shownOf` (`src/library/Filter`); `window::LibraryImages` holds the one filter: `images()` is what is shown, `all()` the whole folder
- the images ticked in the Library (a range, what a search lets go of, why no sheet can be made): `library::Selection` (`src/library/Selection`); they change only through `window::LibraryImages`
- two to four images compared (their settings line by line, what differs lit): `library::compare` (`src/library/Compare`); the pages read it through `window::CompareImages`, which is open only while those are what is selected
- the zoom of an image in its pane (the place under the mouse kept, several images moved together): `zoom::Zoom` (`src/zoom/ImageZoom`); a page computes none of it
- which image of the Library is looked at, and whether it is open (what is looked at after a delete, one the list does not have yet): `library::View` (`src/library/View`); the pages read it, with its data and history, through `window::LibraryView`. An image is deleted, on any screen, by one function of `giveCommands` (`WindowMain.cpp`), which tells all who show it; several at once are one deletion; its Undo is `frame.undodelete`, and the deletions it can take back are `create::ImageStrip`'s (`goneLast`)
- the requests that wait behind the job that runs, a generation, an upscale, faces to fix, an image to sharpen, an area to recolour, a sheet or the sheet of a training's files (their order, one removed, all removed; each whole from its press; what each kind is called): `jobs::WaitingLine` (`src/job/WaitingLine`), started one at a time by `window::JobQueue`
- the image engine in the window (started with it, its line in Activity, the notice when it is not started again): the words are `engine::statusOf` (`src/engine/EngineStatus.hpp`), the start and the retry `window::EngineWatch`; what installs or changes the Python packages runs inside `sd::Pipeline::withEngineStopped` (the importer's and the switch's guards), never beside a running engine
- how many times Upscale enlarges with the upscaler in use: `upscale::Factor` (`src/upscale/UpscaleFactor`); which one is in use is `upscale::select` of the settings' `upscalerId`; whether the faces of an image can be fixed, and why not: `detail::requestFromRecord`, its `whyNot()`
- Sharpen detail: whether an image can be sharpened, why not, and its request: `sharpen::requestFromRecord`; the pass "Sharpen during the run" gives: `sharpen::duringRun` (`src/job/SharpenJobBuilder`); the size the app chooses: `imagesize::sharpenPass` (`src/size/RunPlan`)
- one more image with the settings of another (Vary), and why an image cannot be: `vary::requestFromRecord` (`src/job/VaryJobBuilder`); the locked seed (typed, or the shown image's) is held by `create::RunChoices`
- how far a generation is, its share and its time left: `jobs::RunProgress` (`src/job/RunProgress`), told by `window::JobQueue` at each change of the worker's values; a page computes none of it
- the prompt being written (one text or blocks, what a switch does to the fields, a LoRA's word in it): `prompt_blocks::Form` (`src/prompt/PromptBlocks`); the pages read it through `window::PromptDraft`, which holds the texts as typed
- a value set with a slider and the field beside it (a drag goes to a step, a typed value may not, what is not a number changes nothing): `slider::Value` (`src/slider/SliderValue`); a page's `Slider` reads it through `window::SliderValue`
- a colour chosen with the picker (where its handles are, the hue kept through a grey, the ready colours): `colour::Pick` (`src/colour/ColourPick`); the colour itself is its owner's (`edit::Session`); a page's `ColourPicker` reads it through `window::ColourPick`
- what a command takes from the app's settings (a flag wins over the settings, the settings over the built-in value; `--no-config` for the harness) and how it names a thing of a list (by name, or by a path with another flag): `src/headless/CommandSettings.hpp`
- a new command-line flag goes in the table of its command (`src/headless/CommandLine.hpp`) with its number of values and its help line; one that is only for the harness or an investigation is named `--debug-...`

- Never hard-code fp16 dtype, and never build an input tensor by hand — feed a session through `sd::OrtFeed`, which reads each input's float type from the model (`sd::InputDtypes`, kept with each session: `ctx.unet.inputs`, `ctx.vaeDecoder.inputs`, the VAE encoder's and the ControlNet's own)
- Never hard-code `0.18215f` as the VAE scaling factor — use `ctx.vaeScalingFactor` (SDXL default is `0.13025`)
- Never pass `ctx.stoppable.options()` (the run options a stop ends: the UNet's and the ControlNet's) to VAE `Run()` — use `Ort::RunOptions{nullptr}`, or the VAE's own run options carrying only the shared pool's give-back (last decode of an image, encode before a hires second pass; `SdVae.hpp`)
- The VAE encoder is `ctx.vaeEncoder`, absent when the model has no `vae_encoder.onnx` — test `ctx.hasVaeEncoder()` before `ctx.requireVaeEncoder()`, which `encodeImage()` takes
- `ctx.stoppable` is reset by `ModelManager::get()` only (its `reset()` is private to it); a run calls `stop()` and nothing else
- Never load `ctx.unet.cpuCopy` with `ctx.session_opts` — must use `ctx.cpu_session_opts`
- Never call `AddExternalInitializers` on shared opts — `Clone()` first
- `ModelManager` holds one model (one `std::optional` slot): never make it hold two; a different key evicts the resident model before the load
- A `LoraInjector` is made by `injectorFor()` only, in the model cache's injectors (`ModelManager`, handed to the loader); never work around its key to make a local one
- The process has one `sd::Pipeline`, made in `main()` and handed down: never make a second one outside a test, never put the model cache, the noise source or a debug path back in a static
- Never destroy `LoraOverrides` before `Ort::Session` constructor returns
- Never mask the padding for the CLIP text encoders — a legacy `attention_mask` input is fed all ones, and new exports have no such input
- Never pad the SDXL second text encoder (OpenCLIP-G) with the end-of-text token — its padding is id 0; CLIP-L keeps end-of-text
- Never store a raw prompt string as internal state — use `Prompt` DSL
- Never replace LLM-enhanced text directly — always merge via `PromptMerge::merge()`
- Never read `ModelImporter::getOutputDir()` / `getModelId()` before `State::Done`
- Never scan a model base directory for `unet.onnx` — use `ImportedModelRegistry::list()` for all model discovery
- Model display name comes from `models::Entry::displayName`, set only by `models::entryOf()` from the registry; never re-derive it from `path.filename()`
- Persisted model references (`AppConfig::modelConfigs` keys, `lastModelId`) use the stable model id (`models::Entry::id`), never the display name
- The selected model changes only through `models::Selection` (`src/models/ModelSelection`), whose answer says whether the model's defaults apply
