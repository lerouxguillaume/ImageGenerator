# Codebase audit

An audit of `main` at `5e65b64` (2026-12-10), made by reading the code: nothing was
built, run or linted. Every performance point is a candidate to measure, not a measured
gain. A check that needs a tool to run is proposed, not run. The previous audit is this
file at `bd8002a` (it audited `6b919ae`); its open items are checked again below and the
closed ones are listed at the end.

Done since: R12, the libraries cut along the port's line (`fe22eac`..`ead635a`): its
items are removed below. The paths in this file are those of `5e65b64`; since R12 the
`sd` files are in `sd/core/` (headless) or `sd/ort/` (ONNX Runtime, OpenCV), the job, its
builder, `DialogTask` and `GenerationService` in `src/job/`, the tokenizer in `prompt/`,
the sampler and scheduler in `sampling/`, `JsonFileIO` and `Subprocess` in `platform/`,
`TextEditBuffer` in `src/text/`, `PresetApply` in `controllers/` (gone since item 10). The headless library
kept the name `domain`. Then R10, one job runner (`3efbe66`..`f7ad22e`): `JobStatus`,
`jobs::runJob`, the stop in the model load, `jobs::Runner` (`src/job/JobRunner`) and
`jobs::Task` (`src/job/Task`); and R11, one front door for a generation
(`124bd3c`..`c0fd324`): `prompt::compileForRun` (`src/prompt/PromptForRun`) called by
`jobbuilder::build()`, the command line's `generate` parsed into a `jobbuilder::Request`
(`src/headless/GenerateFlags`) and a domain test that it gives the window's job. Their
items are removed below (R9, C1, C2, H1, H2, "Before the port" 1, 2, 4, 5, 6); the
numbers of the other "Before the port" items are kept. What is left of them is checks:
the Windows QA (`qa.md`), and the golden `verify` after R11 step 4. Then R14, one load
path and an execution plan (`7ab0460`..): `sd::planExecution`
(`src/sd/core/ExecutionPlan`) decides where each session runs, `loadModels` loads a
list of components in one loop, `applyLoras` returns a `PatchedOptions`; R14, G1, G4
and L2 are removed below. What is left of it: the Windows QA (`qa.md`), and DirectML
built and run (G3). Then X1, H3 and I2, fixed: the names of a record are looked for
only inside their folder (`headless::inFolder`), `--then-upscale` finds its upscaler in
`parseGenerate`, and the import script's `ERROR:` line is one line (`error_line`). Then "Before the port" 3, the model list: `models::Selection`
(`src/models/ModelSelection`), every change of the selection through it. Then 7, the end
of an import: the importer registers the model before `Done`, and
`model_store::repairAtStart()` (`src/import/ModelStore`) puts right what earlier imports
left and rebuilds a lost list, at the window's start and before the commands that read
the list; and the `import` command (`src/headless/HeadlessImport`), the first of item 8.
Then 9, Reuse applied: the plain values of a record are `sd::applyRecordedSettings`
(`src/sd/core/RecordParams.hpp`), which Reuse, `--from-image` and Detail share, with
the one parse of a hires mode (`sd::hiresModeFromId`); what Reuse decides was already
`gallery::planReuse`. What is left in `reuseImageSettings` is the writing of those
decisions into the SFML panel (the LoRA ticks, the ControlNet and regions cards, the
seed field): it goes with the port, into the Qt screen's own state, not into a model
of the SFML panel now. Then 10, a preset applied: `presets::planApply`
(`src/presets/PresetPlan`) decides every value the panel takes, the size on the family
of the model it selects, the ControlNet card (installed, its image there, its detector)
and the notes, now also for a model or a detector not installed;
`controllers/PresetApply.cpp` is gone and the window only writes the plan. Then 11, the
size and hires rules: `imagesize::runSize`, `askedOf`, `canExtend` and `hiresRun`
(`src/size/RunPlan`) are the one statement of the size a run has and of its hires pass
(on or off and why, the mode, the scale, the pass size, the slider's end); the panel,
`jobbuilder::build`, `applyRequestedSize` and `planHires` call them, and
`kSdxlMaxHiresScale` moved to `imagesize`. Then 12, Classic and Blocks:
`prompt_blocks::Form` (`src/prompt/PromptBlocks`) holds the form and the text the
blocks were last joined into, and says what a switch, a prompt loaded or the model's
default prompt writes in the fields; the panel keeps the fields and the focus, and its
`blocksMode()` is read-only. Then 13, the LLM's life: `llm::EnhancerSession`
(`src/llm/EnhancerSession`) owns the load, the folder asked for during a load, the
parking before a run, the reload by an Enhance (the image model given back first), the
Enhance that waits for it and the one that runs, with the stop when it is closed; the
window gives it the loader and the image model's release, builds the request and applies
the answer. Its window checks are Windows only (the Linux builds have no LLM).
Then four small ones (2026-12-11): Q3 (`MenuPresenter` deleted), S8 (`ModelManager`
holds one optional slot; xxHash and `third_party/` are gone), C3
(`platform::writeFileAtomic`, used by the image files, the import's fingerprint, the
Python environment's wanted state and the training's image list) and X2 (steps, CFG,
negative CFG, CFG rescale, hires steps and strength bounded in `jobbuilder::build()`,
said in `Built::changed`; the hires scale was already bounded by `hiresRun`).
Then R13, a `ModelFamily` description (`src/family/ModelFamily.hpp`): one table per
family (id, name, sizes and named sizes, hires ceilings, default VAE factor, memory
estimate, preview matrix, trainable) read by `imagesize`, `hiresRun`, `loadModelConfig`,
the preview, the upscaler question and the Train checks, and one parse,
`modelfamily::fromId`, which refuses an unknown id: such a registry entry is not in
`models::Selection`'s list (the menu shows it greyed) and the Train checks block it.
The record summary's two conversions decided nothing (`PromptCompiler::compile` does
not use its family) and are gone. Not put in the table: the text encoders and the
pipeline's branches of `src/sd`, which are behaviour. "SD 1.5" is the one spelling.
Then 14, the small rules of the controller: `edit::startStrength` (`src/edit/EditStart.hpp`),
`lora_catalog::findByName` (Try it, Detail and `planReuse`; `addLoras` looks in the
folder, not in a list, and stays), `upscale::hiresFitQuestion`
(`src/upscale/HiresUpscalerFit`: whether the question is asked, its words, its log line
and its answers as `upscale::HiresRoute`) and `prompt::cardCounts`
(`src/prompt/PromptCardCounts`: the compiled prompt and the token counts of the PROMPT
and REGIONS cards). One visible change, asked for: the compiled line under the positive
field is shown for every family (it was SD 1.5 only).
Then 15, the mask belongs to its source: `edit::Session` (`src/edit/EditSession`) owns
the Edit's source, its size, the mask, the brush switch and the sides to extend; a new
source and the three ways out (the close button, the source deleted, a model that
cannot edit) reset the rest where they happen, and the brush's and the extension's
starting strengths are its rules. The settings panel holds it, the result panel paints
its mask, a run takes the source and the extension through `SettingsPanel::runParams()`;
the controller's `maskSourcePath_` and its comparison each frame are gone.
Then 16, the CONTROLNET card's state: `controlnet::CardState`
(`src/controlnet/ControlCardState`) owns the switch, the ControlNet of each family, the
image and how it is read, the family's list, what is saved (`controlnet::SavedCard`,
which `AppConfig` keeps) and what the preview was last asked for
(`previewStep`: its key, the wait for a detector and for the end of a run). The settings
panel holds it and draws it; the controller gives it what is installed, saves it and
runs the preview's thread. One visible change, asked for: a preset or Reuse selects its
ControlNet for its own family only (the id was written for both, and the other family
fell back on its first ControlNet).
Then 17, Detail's request: `detail::requestFromRecord` (`src/job/DetailJobBuilder`)
builds it from an image's generation data (the prompts, the settings, the model by id,
the LoRAs by file name, the first pose detector) and says why Detail is not offered or
cannot start; the window's button note, its launch and the `detail` command call it,
and `sd::DetailRequest` is a headless header (`sd/core/DetailRequest.hpp`). The command
applies its flags over it and still finds the image's LoRAs with `addLoras`, as
`generate --from-image` does (a name inside the LoRA folder only, audit X1), and its
detector with `--detector`. A model that takes no LoRA leaves the image's out before
the job, in the command too (a `warning:` line), and they are then not looked for.
Then 18, Delete: `gallery::deleteImage` (`src/gallery/Trash`) moves an image of the
output folder to its `trash` folder and adds a line, with the image's generation data,
to `trash/deletions.jsonl`; `gallery::restoreLastDeleted` is Undo and
`gallery::emptyTrash` removes what was deleted more than 30 days ago, at the first read
of a folder. The window's Delete calls it and shows "Undo" beside the image's buttons;
leaving the Edit and selecting the neighbour stay with the caller. No command yet (item
8).
Then 19, the thumbnails: a cache on disk, its rules in `src/gallery/ThumbCache` (one
folder per output folder under the app's data folder, a thumbnail valid while it has
its image's date, those of images that are gone removed at a folder's first read) and
its maker `gallery::ensureThumb` (`src/gallery/ThumbFile`, runtime, OpenCV: 256 px, a
small PNG). Measured on a copy of the real output folder (236 images, 245 megapixels,
this box, files in the page cache): 1.6 s before, 1.9 s the first time, 0.11 s after.
Then 21, the settings: `settings::Store` (`src/config/SettingsStore`) holds the window's
`AppConfig` and is the one place that writes it (`change`, `setFolders`, a revision);
the controllers read through a `const AppConfig&`. With it C4 (a failed write is kept
as `saveError()` and said once in the banner) and the settings half of C5 (the file is
read again before a change when it was edited outside the app, by hand or by a second
window; the same field changed in two windows is still the last writer's).
Then 20, the catalogs: `catalogs::Watcher` (`src/catalogs/CatalogWatcher`) holds the
LoRAs, the upscalers, the ControlNets and the detectors and says which it read again,
each for its own reason (its folder is another one, its stamp moved, `readAgain()`),
with the watch of the model list's file; the controller's three flags, its stamps and
its copies of the lists are gone. The upscalers have their stamp (`upscale::stamp`).
Then the LoRA ticks (not an item of the list below; seen while doing 20):
`lora_catalog::Picks` (`src/lora/LoraPicks`) owns the list, the ticks and the
strengths (as typed and as numbers), says which rows the selected model's family
shows and what a run takes, and is how an image reused and "Try it" tick; the six
parallel lists of `SettingsPanel`, its `loraShown` and `jobbuilder::tickedLoras` are
gone. The panel keeps the text fields. A strength is still not bounded.

Then item 8, three of its four commands (`7116809`, `bfd624c` and the next commit):
`list WHAT` (`src/headless/ListOutput`, `HeadlessList`), `delete --in` / `--undo`
(`HeadlessDelete`, through `gallery::deleteImage`) and `generate --preset NAME`
(`presets::planApply` on the model of the run). Enhance has no command yet.

Then X3 and X4 (2026-12-11): the training's checks read the header of the model's
original file (`train::readCheckpointFile`, `src/train/TrainSetup`) and refuse one
that is not a safetensors checkpoint or is of another family than the model; every
process the app starts has `PYTHONUTF8=1` (`Subprocess::start`). X4's Windows check
is in `qa.md`.
Then G2: the runtime's failures are named in one headless place
(`sd::classifyOrtFailure`, `src/sd/core/OrtFailure`), with their words for the user
and a domain test of the known wordings. By the message, not by the error code: the
runtime has no code for a full card. The code is logged with each failure, and
`docs/build_system.md` says what to do at a runtime upgrade. Not done: the cancel in
`runUnet` is still known by its message, not by the run's own stop (the context does
not hold it).
Then R15: `GoldenRun.cpp` is split. `CommandLineMain` is the dispatch, the version
text and the Ctrl+C watch (`Interrupt.hpp` is what a command sees of it);
`HeadlessGenerate` (generate, sequence), `HeadlessDetail`, `HeadlessDetect` (detect,
canny), `HeadlessImageTools` (upscale, sheet, recolour, info) and `HeadlessSystem`
(gpu-info, python-env) are the commands, beside the four that had their file. Grouped,
not one file per command: the small ones are 20 to 35 lines each.
Then the stale doc pointers: D1 (`docs/ui.md` says its card docs are the docs of
before), D2 (the test files in `docs/build_system.md`), D3 (`.clang-tidy` and
`resources/app.manifest` name `docs/build_system.md`) and B4 (the doc names SFML, the
JSON library and the DirectML build's ONNX Runtime).
Then I6: one reader of the scripts' `PROGRESS:` / `VERIFY:` / `ERROR:` tags
(`script_protocol::parse`, `src/platform/ScriptProtocol.hpp`), used by the import, the
training (`train::parseOutputLine`) and the two readers of the Python setup's
`ERROR:` lines; the import's steps are `import_plan::scriptStepOf`.
Then Q2's LoRA point: `jobbuilder::build()` is the one place that leaves the LoRAs
out for a model that takes none; `GenerationService::run` runs the job as built and
`GenerationJob::loraCompatible` is gone. The window logs what the builder changed.
Then B1's first step: `-Werror` on `domain` and `domain_tests` (option
`WARNINGS_AS_ERRORS`, off for the cross-build and the sanitizer build).
Then T5: each domain test has a temporary folder of its own, `domain_tests` takes an
area name, and `ctest` has one entry per area (17). No test turned out to depend on
another: every area passes alone and their checks add up to the whole run's.
Then F1 and L1: a LoRA is merged one target tensor at a time (`computeMerge`, two
passes: which layer changes which tensor, then each tensor read, changed and narrowed);
the base weights are read by name from the companion file (`sd::SafetensorsFile`) and
never held whole, and a component reads only its own keys of a LoRA file
(`sd::loraKeyComponent`). Golden `verify` exact on both models with their LoRA. On
Linux the peak of the app's memory with an SDXL LoRA barely moves (9.1 GB against
9.47 GB): it is the building of the UNet session, with the merged tensors beside the
model's data, not the merge. Whether the 19.4 GB of private bytes on Windows goes
down is `qa.md`'s check.
Then T3: what the Create screen holds at a click on Generate is `jobbuilder::Screen`,
and `jobbuilder::requestOf` (`src/job/ScreenRequest`) makes the builder's `Request`
from it (the model's boosters, the regions' texts compiled, a mask only when painted,
a seed locked only when there is one, the hires upscaler: `hiresUpscalerOf`).
`launchGeneration` reads its controls into a `Screen`; `testSameJobBothWays` runs
`requestOf` against the command line's job. Not run by a test: the reads of the SFML
controls themselves, which go with the port.
Then Q9, the log: milliseconds in the time of a line, the build (the text of
`--version`) as the second line of each log, and the name of the job after the level
on the lines a worker thread writes (`Logger::ThreadTag`: `job N` from `jobs::Runner`,
the name each `jobs::Task` is given, the work queues, the LLM's calls). Left as they
are, on purpose: the flush of each line (the last one before a crash is in the file),
no debug level (nothing would use one), the strings built before the call (P8 has the
per-step lines).

Then T4, the pipeline's globals: the process has one `sd::Pipeline` (`SdPipeline.hpp`),
made in `main()` and handed to the window's controllers and to the commands that
generate, upscale or import; it owns the model cache, the mutex of a run and the
"an inference call failed" flag, and `ModelManager` owns the LoRA injectors of its
model's files. The noise source is a local of the run, passed to the passes that draw;
the two debug dumps are `GenerationParams::debug`; the detectors folder a run reads is
the one `jobbuilder::build()` gives it (the app's `detectors` when the settings name
none). T4 and Q4's four lines are removed below. It gave no test: the globals were not
what kept the pipeline untested. Then T7, step 1: `runtime_tests` (`tests/runtime/`,
`docs/build_system.md`, "Tests") links the runtime and runs the real loader, model cache
and pipeline on a toy SD 1.5 model of a few kB, on the CPU, in seconds; then step 2: an
Edit, inpainting, the hires pass, a LoRA merge, a NaN from the UNet. T7 below keeps what
it does not run yet.

How to read an item: what is wrong, where (file and function), why it matters, what to
do, then **value** / **effort** / **survives the Qt port**. "Read" means the code was
read; "not read" means it was not, and the point is to be checked before any work. The
Python scripts were swept by one read-only subagent (asked: who calls each script, the
duplication between the exporters, error handling, pins and network access, the tests,
the items of `scripts/AUDIT.md`); its main bug claim (I2) was read again here.

The main question of this audit is whether a piece of code survives the port to Qt
(`roadmap_ui.md`). Kept: `domain`, `jobbuilder`, `src/sd`, `src/lora`, `src/import`,
`src/train`, `src/gallery`, `src/headless`, the scripts. Rewritten: `src/ui`,
`src/views`, the window part of `src/controllers`, `app.cpp`.

---

## Before the Qt port

### The rules that live only in window code

Each one below is a rule, a piece of state or a decision that the Qt window would have
to write again if it stays where it is. Moving it into a headless module, with a domain
test, before the step that needs it makes the port smaller and lets the port be checked
against the test. In the order of `roadmap_ui.md`.

**For step 0 (the spike runs one generation through `jobbuilder::build()`, with progress
and Cancel)**. The launch, the prompt's compile and what a job reports are done (R10,
R11), and the model list (3, `models::Selection`); steps 1 and 2 need nothing more from
here.

**For step 3 (the command layer: one queue, Cancel always works, named actions)**

8. **Actions that have no command** (H4): Enhance is the one left (its model is
   `llm::EnhancerSession`, the merge `PromptMerge::merge`; the Linux builds have no
   LLM, so its first run is on Windows). Done: `list` (models, LoRAs, ControlNets,
   upscalers, detectors, presets), `delete` and `delete --undo`, `generate --preset`;
   Reuse is `generate --from-image`, import the `import` command.

Step 4 (Create) needs nothing more: its small rules (14) are done.

Step 5 (Create's tools) needs nothing more: the CONTROLNET card (16) and Detail's
request (17) are done.

Step 6 (Library) needs nothing more: Delete (18) and the thumbnails (19) are done.

Step 7 (Models, Import, Settings) needs nothing more: the catalogs (20) and the
settings (21) are done.

Step 8 (Train) needs nothing moved: its rules are in `src/train`, the controller is glue.

### How the new window code should be built

Advice for the port, so that it does not repeat the faults of the current window.

- **No controller of everything.** `ImageGeneratorController` holds eight jobs today. In
  Qt, one small C++ object per concern exposed to QML (the prompt, the model choice, the
  job queue, the gallery, the ControlNet card...), each a thin adapter over a headless
  module of the list above.
- **Panels are views, not stores.** Today a panel is data, widget and message bus at
  once (`SettingsPanel` has about 60 public fields and is written by the controller).
  QML binds to properties of the C++ objects; no widget owns domain state.
- **No `...Requested` flags polled each frame.** Every button calls a named command of
  step 3 (`roadmap_ui.md`); the command layer is the only door, which is what lets the
  assistant press the same control and what makes each action testable without a
  window.
- **No rule in a view.** A QML file decides layout and nothing else; a value it shows
  is computed in C++ (the run size, the token count, whether Detail is offered and why
  not).
- **Redraw on change.** Qt Quick does it; the 60 fps loop (old P5) and the strings
  rebuilt each frame (old P2) go with SFML.
- **Threads talk through queued signals**, not through atomics read by the UI thread and
  strings written by the worker.
- **One notice model.** An error is a value (title, message, action), raised by the job
  or the command, shown by the shell (step 2); no screen draws its own red line.
- **The design system is data.** `Theme::instance()` becomes a QML singleton of tokens
  generated from one source; no colour or size literal in a component.

---

## Refactors for the long term

Each with its current shape, target, steps, what checks it, what it breaks and what it
makes possible. R10 (one job runner), R11 (one front door for a generation), R13 (a
`ModelFamily` description), R14 (one load path and an execution plan) and R15 (the
split of `GoldenRun.cpp`) are done and removed; old S1, S5 and R9 were folded
into R10.

**R16. The export scripts around one component table** (independent; medium; medium;
yes)
- Now (subagent's sweep): `export_sd15` (~175 lines) and `export_sdxl` (~250) repeat
  the text encoder and VAE specs, the loading steps (`check_dependencies`,
  `check_model_file`, `prepare_libraries_for_export`, `load_single_file_pipeline`),
  the trace size; `model.json` is written in three places; the `__main__` blocks repeat.
  `SD15ExportPolicy.should_fix_resize_fp16` returns True and `export_sd15` passes False:
  that policy answer is dead.
- Target: a per-family table of components (name, wrapper, axes, policy), one
  `load_for_export`, one `run_cli(fn)` that prints the protocol lines, one writer of
  `model.json`.
- Checked by: `tests/scripts`, then an import of each family compared file by file with
  the export before. Breaks nothing visible if the files are the same.

**R17. An error policy carried by types** (independent; medium; medium; yes). See
"Practice and tooling".

---

## Correctness and threading

Solid: one pipeline at a time is enforced twice (`jobs::Runner` refuses a job while one
is not collected, and `pipelineMutex()` is held for the whole `runPipelineImpl`); a stop
reaches the model load and the LoRA merge (`sd::LoadStopped`); the model cache is
never freed during a run (`releaseLoadedModels`, `withLoadedModelsReleased` take the
same mutex); the live preview slot has its own mutex; JSON settings are written through
a temporary file and a rename with a `.bak` (`JsonFileIO::atomicWrite`); damaged
settings, presets and registry are kept as `.corrupt` and read leniently; the PNG writer
writes through a temporary file (`gallery::writeImageFile`); a failed save is an error,
never a success (`saveImage`).

- **C5. Nothing keeps two processes off the card or the settings** (read): the window
  and a command (`generate`, `train start`) can run at once on the GPU; two windows
  each hold their settings (since 21 a change in one is kept by the other, except the
  same field, where the last writer wins). The log already
  detects a second instance (`Logger::isPrimaryInstance`). The agent and QA run commands
  beside the window. Do: decide (a named lock on the card, or a warning when another
  instance holds the log). Low / small / yes.

## The CLAUDE.md invariants

Grepped one by one on `5e65b64`. No breach found:

- fp16: no `Float16` tensor is made without a type read from the session
  (`ctx.unetExpectsFp32`, `vaeExpectsFp32`, `vaeEncoderExpectsFp32`, `OrtFeed`).
- `0.18215f` only as a default in `SdModelConfig.hpp` and `SdTypes.hpp`; the run uses
  `ctx.vaeScalingFactor`.
- The VAE runs with its own options (`SdVae.cpp`); `ctx.run_opts` goes to the UNet
  (`SdUNet.cpp`) and the ControlNet (`SdControlNet.cpp`, deliberately: a cancel stops
  it).
- `encodeImage` is called after `vaeEncoderAvailable` (`runPipelineImpl` checks twice,
  `SdHires.cpp` runs only on a plan made with it, `Detailer.cpp` checks the config).
- `run_opts` is reset only in `ModelManager::get`; `SdPipeline.cpp` calls only
  `SetTerminate()`.
- `cpu_unet` is loaded with `cpu_session_opts`.
- `AddExternalInitializers` only on clones (`LoraInjector::applyLoras` clones the
  options it is given; since R14).
- The cache uses `emplace` + `std::move`; the cache's map of injectors uses
  `operator[]`, which the invariant does not cover (the injectors, not the model).
- No local `LoraInjector`.
- `LoraOverrides` lives until the session is built: it comes in a `PatchedOptions`
  with the options that point into it (since R14).
- No attention mask (the legacy input is fed ones), the second encoder pads with 0.
- `getOutputDir()` / `getModelId()` read only after `State::Done`
  (`MenuController::handleModalActions`).
- Model discovery through `ImportedModelRegistry` (the one `"unet.onnx"` is the loader's
  file).
- Display names from `ModelEntry::displayName`.
- Persisted ids: the window stores `ModelEntry::id`. The command line's `--model-dir`
  stores the folder's name as id and name (`parseGenerate`, by design); `modelFolderOf`
  then finds an imported model by `imported/<id>`, which holds only while an import's
  folder is named by its id: an unwritten invariant, worth a line in `docs/import.md`.

Which ones the structure could enforce instead of a sentence:

- **fp16**: `OrtFeed` takes a `bool fp32` from the caller. Built from the session and
  the input name (`OrtFeed(session, memory)` reading each input's element type), no
  caller can pass the wrong flag, and the three `...ExpectsFp32` fields go.
- **VAE scale**: a `Latent` type that carries whether it is scaled, with `scale(cfg)` /
  `unscale(cfg)` the only ways across, removes the constant as a class of bug.
- **`run_opts`**: make it private to a `UnetRunner` (UNet and ControlNet) that the VAE
  code cannot reach; the cache returns a context whose `run_opts` is already reset.
- **`encodeImage` without an encoder**: `std::optional<VaeEncoder>` in the context, so
  the call needs the encoder object; `encodeImage` becomes its method.
- **`cpu_unet` options**, **`Clone()` first**, **`LoraOverrides` lifetime**: done by
  R14 (the plan gives `cpu_unet` the CPU's options, `applyLoras` clones, `PatchedOptions`).
- **Cache `operator[]`**: done by S8 (one `std::optional` slot, no `operator[]`).
- **Local `LoraInjector`**: a private constructor with `ModelManager` (the injectors' owner since T4) as friend.
- **Raw prompt string as state**: the panel's text fields are the state today; in Qt the
  prompt object holds a `Prompt`, and strings exist only at the edges.
- **Display name from the path**: done: `models::Entry` is built only by
  `models::entryOf()` from the registry.

## The ONNX / GPU layer

Solid: one CUDA pool shared by the sessions of a model with its give-back; the text
encoders released on SDXL and reloaded with their LoRAs; the model dropped after an
out-of-memory error (QA pass 17); `allow_spinning` off only on the card's sessions;
telemetry off before the runtime starts.

- **G3. DirectML is compiled by nobody** (`roadmap.md` says it must be built and run
  before a release). From reading: the DML branch of `loadModels` declares the provider's
  entry point by hand; `cpu_unet` and its checks are the only CPU fallback; a Linux
  configure never compiles `USE_DML`. Do: a configure of the Windows DirectML build as
  part of each Windows build (compile only), until the roadmap's run. Medium / small /
  yes.
- **G5. The cancel and the out-of-memory paths are not covered by a test** (golden
  `cancel-restore` covers the hires cancel only): an out-of-memory run followed by a
  plain run is in `qa.md` (pass 25) and nowhere else.

What the Qt port changes here: nothing directly; but Qt Quick renders through the GPU
(OpenGL / D3D11 / Vulkan), and on a 12 GB card that is SDXL's margin. To measure in
the spike: the card's memory with the window open, before and during an SDXL run.

## Model families

- R13 is done: a family's figures and the parse of its id are `src/family/ModelFamily.hpp`.
  What a third family still touches, from reading: the table (a third row, and
  `modelfamily::of`), every `ModelType` ternary of `src/sd` (the pipeline's branches,
  left where they are), the registry's `rebuildFromFolders`, `lora_catalog::Family`,
  `controlnet::forModel`, the two-family rules of `imagesize::fitFamily`
  (`otherFamily`) and of the CONTROLNET card (the two slots of `controlnet::CardState`), Reuse's family rules. FLUX.2 klein also needs another
  pipeline (`roadmap.md`): a `Pipeline` interface chosen by the family, with SD's as one
  implementation, so `runPipelineImpl` is not branched.

## LoRA

Solid: the safetensors loader validates offsets, shapes and sizes before allocating
(`loadSafetensors`); the list refuses checkpoints, VAEs, ControlNets and files over 2 GB
(`lora_catalog::refusal`, also for `--lora-file`); weights are released after each load.

- Formats (LoHa, LoKr), training: in `roadmap.md`, nothing to add.

## Import and the Python side

Solid: the subprocess command lines are quoted for Windows (`Subprocess.cpp`, backslash
rules); the whole process tree is killed on cancel; the two states of the environment
and the pip commands are one headless plan with tests; the venv is on local disk.

- **I1. The first import goes online** (backlog, Medium; now read):
  `export_env.load_single_file_pipeline` tries `from_single_file(...,
  local_files_only=True)` and on any failure calls it again online; no config folder is
  shipped, the C++ side does not set `HF_HUB_OFFLINE`. The backlog's idea (ship the
  configs) is the fix: pass `config=` to `from_single_file` with a folder in
  `scripts/`. Medium / medium / yes.
- **I7. The Python packages are pinned at the top level only** (old, still there):
  `requirements_import.txt` pins ten packages, no hashes; numpy, huggingface_hub,
  tokenizers, protobuf, Pillow are not pinned; `pyenv::pipCommands` uses no constraints
  file, and `pip install --upgrade pip` is unpinned too. Fix as before: a constraints
  file from the validated environment, and pip pinned. Low / small (plus a re-validation)
  / yes.
- **I5. The exporters are not covered by a test of their routing**: `export_trace`
  (the dynamo retry), `export_policy`, `export_component_to_dir` and its resume,
  `write_model_json`, `controlnet_family` and `skip_connection_count` (pure, easy).
  Low / small / yes.

## Headless and the command line

Solid: every flag is in a table with its values and help (`CommandLine.hpp`), unknown
flags are refused before anything loads, paths are made absolute from the folder the
command was typed in, a refusal leaves the log as it was, Ctrl+C stops the stoppable
commands as Cancel does. `CommandSettings.hpp` is followed by every command that takes a
setting (generate, upscale, detail, detect, sequence, the train commands); the others
need none.

- **H4. What the agent can call today without the window**: `generate` (with img2img,
  inpainting, outpainting, regions, ControlNet, hires, `--from-image`), `upscale`,
  `detail`, `recolour`, `sheet`, `info`, `detect`, `canny`, `gpu-info`, `python-env`,
  `train start / list / delete`, `sequence`, `import`, `list` (what is installed, with
  `--json`), `delete` (to the trash, `--undo`), `generate --preset`. Missing for the
  agent's tools of `roadmap.md`: Enhance; anything of the window's state (what is
  selected, the prompt on screen).
- **H5. The flags are read one by one in each runner** (`argValue` calls in
  `parseGenerate`, `runDetail`...): the table says which flags exist, not what they set,
  so the help and the parsing can drift. Since R11 `generate`'s flags fill a
  `jobbuilder::Request` (`parseGenerate`); the table could carry a setter per
  flag into the `Request`. Low / medium / yes.

## Tests

What `domain_tests` covers (one program, 17 areas, about 11,900 checks): the tokenizer,
the prompt (parse, compile, merge, blocks, chunks), the samplers and schedules, the
inpainting masks, regions, the job builder, LoRA parsing and matching, the gallery
(scan, naming, selection, records, the A1111 text, the history), the platform helpers,
the import (plan, registry, the environment's states with stand-in Pythons, the
subprocess), the LLM answer and its merge, the settings and presets, ControlNet specs,
detectors' decoding, the ONNX wire parser, the Train screen's rules. Strong where the
rules were moved out; empty where they were not.

- **T1. Not covered**: the job flow end to end (`GenerationService` on a toy model: T7).
  `ModelManager`, the loader and a plain run are, since T7's step 1. The rules of
  "Before the port" each came with their domain test, which the Qt screen is checked
  against.
- **T2. What the golden harness does not cover** (`docs/golden_harness.md` and the
  combos): ControlNet, regions, detectors, the upscaler and the Upscaler hires mode,
  inpainting and outpainting, Recolour, Detail, the samplers other than the default and
  LCM, Latent hires, a batch with a contact sheet, the Windows build's bytes ("not
  checked"). Not run since 1.32.0: ControlNet, regions, detectors, upscaler. Do: a
  combo per feature on SD 1.5 (short), in a `verify-all` mode. Medium / medium / yes.
- **T7. What the runtime tests do not run yet** (`tests/runtime/`, a toy SD 1.5 model on
  ONNX Runtime's CPU provider; done: the model cache, a run end to end, a stop, the
  refusals, `sd::Pipeline`, an Edit, inpainting, the hires pass, a LoRA merge, a NaN
  from the UNet): SDXL (a second text encoder, the pooled text, the time ids),
  ControlNet, regions, Detail, outpainting, a LoRA on a text encoder and a LoCon, two
  LoRAs at once, the fp16 paths, the job flow through `GenerationService`.
  Low / medium / yes.
- **T6. The Python side** (I5, and the training loop, which only a real training
  checks).

## Performance

The UNet dominates a run; only these matter.

- P4 (thumbnails decoded from the full file at every start) is done as a disk cache
  (Before the port 19). Left: a texture is kept per image for the session, and every
  thumbnail is loaded, not only those in view; both are the window's.
- **P8. Small things in the run** (old; not read again): five latent-sized vectors per
  step, each log line flushed. To read before any work. Low.
- **P9. The start reads the registry, the four catalogs and the gallery on the UI
  thread** (`update()` on the first frame; each logs its time). Not measured here; with
  the port, the catalogs of Before the port 20 can scan on a worker. Low / small / yes.
- Model load time: the loader reads the UNet graph (a few MB) and edits it in memory at
  each load; the weights load is ONNX Runtime's. Nothing to propose without a
  measurement.
- Memory peaks: the UNet session built with a LoRA (the merged tensors, 4.5 GB on SDXL,
  beside the model's data as ONNX Runtime reads it). Qt's GPU rendering beside SDXL
  (G section).

## Build and dependencies

Solid: presets for the Linux builds, the ONNX Runtime root checked at configure, the
library looked for again at each configure, the domain library forbidden SFML / OpenCV /
ONNX Runtime by its missing include paths, sanitizers on the tests, a lint profile the
code passes.

- **B1. Warnings**: `-Werror` is on for `domain` and the tests (done). Left: no
  `-Wshadow`, `-Wconversion`, `-Wold-style-cast`, `-Wnon-virtual-dtor`; `-Wshadow`
  next, after a count of what it finds. Low / small / yes.
- **B3. The Windows cross-build with Qt** (`roadmap_ui.md`: "the main risk"):
  `scripts/build-windows.sh` downloads SFML's zip and copies every DLL of three folders
  (`_WIN_DLL_DIRS` glob in `CMakeLists.txt`). With Qt: the MinGW Qt for Windows plus host
  tools of the same version (`QT_HOST_PATH`), and `windeployqt` does not run on Linux, so
  the QML modules and plugins to copy must be listed by hand or by `qt_generate_deploy_
  qml_app_script` (CMake ≥ 3.24; this project asks 3.14, the presets 3.21). Plan it in
  the spike. High / medium / yes.
- **B5. Compile time**: `ImageGeneratorController.hpp` includes `SFML/Graphics.hpp` and
  about 25 project headers; every file that includes it rebuilds on any of them. Dropped
  with the port; for the Qt code, keep the objects' headers free of other objects'.

## Inputs from outside

Solid: PNG text chunks are bounded (4 MB) and CRC-checked; the safetensors header is
validated before any allocation; JSON files are read leniently and kept when broken;
`decimal()` refuses non-finite numbers in the A1111 text; the LLM's answer goes through
`llm::applyEnhancement` and `PromptMerge`, never straight into a field; command-line
paths are made absolute. A `.ckpt` (a pickle, whose loading can run code) never reaches
Python through the import: `ModelImporter::runThread` refuses any file whose
safetensors header does not parse (`SafetensorsInspector::inspect`) before the script
starts, and the dialog offers `*.safetensors`. On Windows, paths with accents reach the
narrow-text calls (`CreateProcessA`, OpenCV, SFML) as UTF-8 because
`resources/app.manifest` makes UTF-8 the process code page; ONNX Runtime gets wide
paths (`path::c_str()`), the file dialogs and the drop use the wide APIs.

## Docs and tracking files

- **D4. `roadmap.md` written for SFML**: "Caption: ... the text is drawn with SFML";
  "Animated output: an animated viewer in `ResultPanel`"; "A built-in agent", 5: "No
  HTTP library is linked today", where `roadmap_ui.md` proposes Qt Network. Each to say
  "depends on the toolkit (`roadmap_ui.md`)".
- **D5. `backlog.md`, Low**: the three lost rows when maximized and "text fields place
  their text between pixels" are SFML window faults: to mark as closed by step 9 of the
  port unless seen in the Qt window.
- **D6. `docs/ui.md` as a whole** describes the SFML patterns (action flags, hit
  rectangles, clipped views); at step 9 it is rewritten; until then, a line saying so.
- **D9. `docs/golden_harness.md`**: "Not run with 1.32.0: a ControlNet, the regions, the
  detectors, the upscaler" is still true (T2).

## Code quality

**Q1. God files and classes** (files over about 800 lines):

| File | Lines | Split proposed | Port |
|---|---|---|---|
| `controllers/ImageGeneratorController.cpp` | 1,709 | its rules are out (Before the port); what is left is glue | rewritten |
| `ui/widgets/SettingsPanel.cpp` | 2,136 | old S4 / S5: dropped with the port | rewritten |
| `controllers/TrainController.cpp` | 1,404 | glue; nothing to move | rewritten |
| `sd/ort/SdPipeline.cpp` | 1,105 | the record building (`buildRecord`) and the saving out of the run; `runPipelineImpl` (330 lines) cut into setup / per-image / end | kept |
| `ui/widgets/ResultPanel.cpp` | 987 | dropped with the port | rewritten |
| `views/TrainView.cpp` | 812 | dropped with the port | rewritten |
| `tests/domain/import_tests.cpp`, `train_tests.cpp`, `gallery_tests.cpp`, `headless_tests.cpp`, `config_tests.cpp`, `job_tests.cpp` | 1,864, 1,635, 1,363, 1,200, 1,070, 926 | one file per module tested | kept |

Classes with too many jobs: `ImageGeneratorController` (the glue of eight concerns,
each now a headless module it calls), `SettingsPanel` (widget, message bus and what is
left of the state), `GenerationContext` (`SdTypes.hpp`: sessions, options,
names, flags, kept text, the cancel handle, all public).

**Q2. Duplication** (each with the one shape that replaces it):

- Python: R16.

**Q4. Singletons and globals**, and whether each is justified:

- `Theme::instance()`: justified for the SFML window; becomes the QML token singleton.
- `sd::clipTokenizer()`: justified (immutable, read once).
- `platform::executableDir()`, `Logger`: justified.
- `g_stop`, `g_interrupts` (`CommandLineMain.cpp`): justified by the signal handler.
- The NVML static, the file drop target: justified.

**Q5. Error handling: four ways at once.**

- Exceptions: `std::runtime_error` for the pipeline, `std::invalid_argument` as the
  command line's "bad command line", `NonFiniteOutputError` subclasses.
- `std::optional` for "absent or broken" (records, the A1111 text).
- `bool` returns (`writeText`, `setWantedState`, `upscaleFile`'s "stopped").
- Strings: `lora_catalog::refusal` returns "" for success.
- Errors logged and dropped: `PresetManager`'s saves (not read); `warmupSession` (deliberate); the registry add (logged as error, deliberate);
  the Python swallowed exceptions the subagent listed (`ort_probe.import_ort`,
  `_graph_has_dynamic_spatial`, `load_single_file_pipeline`'s first attempt).

  See "Practice and tooling" for the policy.

**Q6. Types and interfaces**:

- `runPipeline` takes ten positional arguments, four raw pointers (old small thing,
  still); `RunHooks` exists and `runPipelineOnImage` takes it: `runPipeline(Job, RunHooks)`.
- Bool parameters: `applyModelDefaults(view, bool)`, `encodeImage(..., /*sample=*/false)`,
  `loadUnetSession(..., bool optsAreOwn)`.
- Stringly typed values in the record: the family `"sdxl"`; the hires mode and the
  sampler ids are converted once (`hiresModeFromId`, `samplerFromId`), fine.
- Out-parameters in `fitSizeToModel` and `applyModelSettings(..., GenerationParams& p,
  std::vector<std::string>& notes)`.
- Public fields that need an invariant: `GenerationContext` (a session and its name
  strings must agree).
- `OrtFeed`: names and float32 data must outlive the feed, by comment.

**Q7. Modern C++ where it removes a bug class**:

- `std::span<const float>` for the feeds and the latent views (no copies, no lifetime
  by comment).
- An `expected`-like result for user-facing failures (R17).
- `enum class` for the hires mode in the record (the strings above).
- `[[nodiscard]]` on the `bool` results that mean "it was not done" (`setWantedState`,
  `writeText`, `upscaleFile`, `embedRecord`).
- Designated initializers for `ImageJob`, `RunHooks`, `ModelChoice` (positional
  aggregate initialization today in `runPipelineImpl` and `runPipeline`).

  Used well already: `jthread` and `stop_token` throughout, `std::filesystem`,
  `std::variant` for the control image spec, `std::from_chars`.

**Q8. Concurrency design.** Today: `jthread` + `stop_token` for the generation,
`std::async` futures for the LLM, a `WorkQueue` for thumbnails and checks, a
`DialogTask` for system dialogs. Since R10 the Generate screen's job is `jobs::Runner`'s and the four
long tasks share `jobs::Task`; left: the LLM's `std::async`, the `WorkQueue`, the
`DialogTask`, and the runner and the tasks being two shapes (one queue across the
screens is the port's Activity panel, `ideas.md`).

**Q10. Naming and consistency**:

- `Theme.h` among `.hpp`.
- `managers/` holds only the logger; `enum/` one header.
- `ModelType::SD15` vs `"sd15"` vs "SD 1.5".
- Comments are mostly reasons, with the QA pass that found them, which is what the
  project wants.

**Q11. Python** (subagent's sweep):

- Type hints on most modules (`verify_model` annotates
  `ort.InferenceSession` without importing `ort`).
- Global state: `_hard_failures` lists, environment set at import, monkey-patches in
  `export_env`.
- `export_common.free()` deletes only its own local name, so it frees nothing but its
  `gc.collect()`.
- `train_lora`'s argparse errors exit 2 without an `ERROR:` line.
- R16 for the duplication.

---

## Practice and tooling

**The error policy (R17).** One rule per layer, written in `docs/build_system.md`:

- `domain` returns `Result<T>` (a small `expected` of value or `Failure{kind, userText,
  detail}`) for anything a user can cause (a file, a setting, a record), and throws only
  for a broken invariant.
- `runtime` throws, and the job runner turns every exception into a `Failure` with a
  user text; `sd::classifyOrtFailure` is part of it.
- The command line prints `userText`, logs `detail`.
- Nothing is caught and only logged unless the line carries the reason
  (`// NOLINT(bugprone-empty-catch): ...` already does this for empty catches).
- Cost: medium, file by file, starting with the job outcome
  (`JobOutcome`, which already carries a title and a message).
- State: steps 1 to 5 are written; CPU build without warnings and `ctest` passed.
  1 and 2: `failure::Failure`, `Error` and `Result<T>`
  (`src/failure/Failure.hpp`); `failure::of` at the four edges (`jobs::runJob`,
  `jobs::Runner`, `jobs::Task`, the commands' `headless::reportFailure`); `JobOutcome`
  keeps the failure's kind and detail; the pipeline's ONNX Runtime failure is a
  `failure::Error`. With them X5, decided as an error: a LoRA file that is not there is
  refused before the load (`requireLoraFiles`), one that cannot be read as a LoRA by
  the injector. 3: a bad command line is a `headless::BadCommandLine`
  (`src/headless/BadCommandLine.hpp`), no longer `std::invalid_argument`; the size and
  box checks of `detect/ImageFit`, `DepthFit`, `PoseDrawing` and `detail/DetailPlan`
  throw `std::logic_error`. 4: these return a `Result`, with the same words as before:
  `region::check`, `detect::decodeYolox`, `decodeSimcc`, `personFromCocoWholeBody`,
  `detect::describe`, `sd::loadControlNetInfo`, `sd::loadModelConfig`,
  `sd::resolveBundle`, `sd::parseExternalIndex`, `sha256::ofFile`,
  `gallery::writeImageFile`, `import_plan::writeFingerprint`. The code that runs
  models calls them with `.orThrow()`; the catalogs and the `detail` command read the
  result where they caught an exception.
- Left as throws, on purpose: `import_plan::installStaged` / `swapStaged`
  (`ModelLeftAside` and a filesystem error, which their one caller tells apart and
  words; a result of three states would be its own type), "no free model id" (not the
  user's doing), `ClipTokenizer`'s constructor (the app's own two files),
  `detect::poseModels` / `depthModel` (a detector of the other task: not traced
  whether a preset or a record can bring one there).
- Not looked at, and it is the largest: `sd::SafetensorsFile` (`SdSafetensors.hpp`),
  whose constructor and `read` throw for a file of the user's (a LoRA, a companion
  file, a checkpoint). A result there means a factory in place of the constructor.
- 5, the catch sweep (95 sites read): the reason is on the line of the three empty
  catches that had it beside, ten catches that return a fallback say why, a failed load
  of the LLM is logged as an error. Three now tell the user: a preset that could not be
  written (`PresetManager::takeSaveFailure`, the banner "Preset not saved"), the Train
  screen when the model list cannot be read, and a LoRA that would have been left out
  in part or whole: the model's companion weights file missing or unreadable when a
  LoRA has tensors for that component, and a base weight that cannot be read from it,
  are errors. The LoRA layers skipped one by one (a key the model does not have, a
  shape that differs) stay log lines.
- Open, seen in the sweep: "Generation data not written" (`SdPipeline.cpp`,
  `Upscaler.cpp`, `Detailer.cpp`, `RecolourFile.cpp`): the image is saved without its
  record and only the log says so. Telling the user needs a note that travels from
  inside a run that succeeded to the banner and the terminal; there is none today.
  Low / small-medium / yes.
- **To revisit, to complete R17** (what the five steps left, each a choice and not an
  oversight):
  - `sd::SafetensorsFile`: its constructor and `read` throw for a file of the user's;
    a result means a factory in place of the constructor, and every user of the class
    follows. The largest thrower left in the headless code.
  - `import_plan::installStaged` / `swapStaged`: a result of three states (done, not
    done and unchanged, the old model left aside) in place of `ModelLeftAside` and a
    filesystem error.
  - `detect::poseModels` / `depthModel`: trace whether a preset or a record can bring a
    detector of the other task there, then a result or a `std::logic_error`.
  - The code that runs models still throws `std::runtime_error` with one text for the
    banner and the log (about 119 throws in `src/sd` and its neighbours): only the ONNX
    Runtime failures and the LoRA errors are a `failure::Error` with a kind and a
    detail. To do file by file where the user's words and the machine's differ.
  - The ONNX Runtime user texts are the pipeline's: an out-of-memory error in an
    upscale or in a detail's own models is shown with the runtime's words. They need
    their own advice (the texts of a generation speak of hires and the image count).
  - "Generation data not written" (above), which needs a note from inside a run that
    succeeded.
  - "Preset not saved" is written to the banner at once: saved during a generation,
    the job's outcome replaces it. The settings' note waits for a free banner; the same
    here.
  - The structs that carry their own `error` or `reason` text (`Trash`, `TrainDataset`,
    `SafetensorsInspector`, `SdOnnxPatcher`, the enhancer, `LoraCatalog`,
    `DetectorCatalog::Rejected`, `ControlPreviewWorker`): left, because no caller needs
    the kind. To convert only when one does.
  - `ClipTokenizer`'s constructor (the app's own files) and "no free model id": throws,
    and meant to stay so.
- Checked at `b0c4948`: CUDA build without warnings, golden verify exact 6/6 on SD 1.5
  and SDXL with their LoRA. Left of R17 besides: a Windows check in `qa.md` for the new
  errors (a LoRA file gone, a model without its companion file, a preset not saved).

**Ownership rules.** No raw `new` / `delete` was found in `src/` (not grepped
exhaustively; the code uses values, `unique_ptr`, `shared_ptr`). Rules to keep:

- A lifetime that only a comment enforces becomes a type, as `PatchedOptions` did
  (R14): `OrtFeed` owning its data.
- A pointer handed to another thread is to an object the runner owns, as
  `GenerationProgress`'s pointers into the runner's `JobStatus` are since R10.
- `shared_ptr<void>` backing (`LoraOverrides`) stays private to the injector.

**Tooling to adopt**, for one developer without CI:

| Tool | Catches here | Cost | Fits |
|---|---|---|---|
| clang-tidy, more checks: `misc-include-cleaner`, `readability-function-size` (a limit, e.g. 150 lines), `modernize-use-nodiscard`, `cppcoreguidelines-pro-type-member-init`, `concurrency-*` | dead includes (compile time), new god functions, ignored results | a first pass to make the code pass, then nothing | yes, in `scripts/lint.sh` |
| ThreadSanitizer on `domain_tests` (`WorkQueue`, `jobs::Runner`, `jobs::Task`) | races in the runner and the tasks | a build folder, a minute | yes, as `asan` is |
| ASan + UBSan on the app on Linux CPU, one generation | memory errors in the pipeline and the loader | a build without the sanitizer-hostile ONNX Runtime parts is not possible; ASan with ORT works but is slow | once, by hand, after R14 |
| clang-format check (`git diff` through `clang-format --dry-run`) | style drift | seconds | yes, as a pre-commit hook |
| Pre-commit hook: format check + `ctest` of `domain` (seconds) | the commit of a broken rule | seconds per commit | yes; lint stays by hand |
| Coverage (`--coverage` on `domain_tests`, `gcovr`) | which rules have no test (T1) | a build folder, once per port step | yes, by hand |
| include-what-you-use | headers included for nothing | noisy; clang-tidy's include-cleaner does most of it | no |
| ruff + mypy on `scripts/` | the `ort` annotation, unused names, `free()`-like slips | seconds | yes, in the pre-commit hook |

---

## Old items closed or dropped

- S1. Point 1 closed by R10 (one runner); point 4 is "Before the port" 20; point 2 was
  "Before the port" 13, done (`llm::EnhancerSession`).
- S4. `SettingsPanel::render()` in one function: dropped with the port (advice: "Panels
  are views").
- S5. Panels as data, widget and bus: dropped with the port (advice); the atomics part
  closed by R10.
- S6. `PresetApply.cpp` includes the widget: moved to `controllers/` by R12, then
  gone with "Before the port" 10 (`presets::planApply`). `SdUtils.hpp` mixing fp16, RNG and image
  conversion: not split by R12 (moved whole to `sd/ort/`); the RNG is Q4, the fp16 and
  image conversion are open.
- S7. Kept as R14, done. S8 kept, done. R9 closed by R10.
- P2. Strings built each frame: dropped with the port.
- P5. 60 fps when nothing moves: dropped with the port (Qt Quick redraws on change).
- The two GPU candidates (ControlNet corrections on the card, guidance as one run): in
  `roadmap.md`, as before.
- Small things: `runPipeline`'s ten arguments is Q6; the rounding in `latentToImage`
  (still truncates, read) stays a decision, under "Decisions to look at again";
  `presets.json` without a version (still an array, read) stays a decision, same place.
- "What will hurt first" 1 to 4: rewritten below.
- I4 / D7 / D8. The four scripts nothing called (`validate_dynamic_sdxl.py`,
  `export_vae_encoder.py`, `patch_unet_resize.py`, `export_llm_onnx.py`) and
  `scripts/AUDIT.md`, whose open items were only about them: removed on 2026-12-10 at
  your word.

## For other files (not written there; yours to decide)

- `backlog.md`, Medium, LoRA memory: the merge no longer holds the base weights (F1,
  L1, done); the item's last sentence and its figures are to be updated after the
  Windows measure of `qa.md`.
- `backlog.md`, Low: D5's two SFML items marked "closed by the port's step 9 unless seen
  again".
- `roadmap_ui.md`, step 0: add to the spike's pass list the card memory with the Qt
  window open beside an SDXL run (G section), and the deployment of the QML modules from
  Linux (B3).
- `roadmap_ui.md`, step 3: the command layer's one prerequisite left, the `enhance`
  command ("Before the port" 8).
- `roadmap.md`, "A built-in agent": the list of H4 (what the agent can call today and
  what is missing).
- `roadmap.md`: D4's three SFML assumptions.

## What will hurt first as the app grows

1. **The port itself, if a rule is written again in a QML object.** The rules are out
   of the window code, each with its domain test ("Before the port"); the port stays
   small only while every Qt object calls them and adds none of its own.
2. **The agent on a command line that is not the window.** The agent calls commands;
   they build the window's job, stop during a load, list, import and delete, but they
   lack Enhance (H4) and the window's state; those are its blockers as much as the tool
   layer of `roadmap.md`.
3. **A third family.** The figures are one table and an unknown family is refused
   (R13, done); FLUX.2 klein still adds a second pipeline on top.
4. **A large output folder.** A full scan at start and a texture per image (the decode
   is cached since 19); and with the trash, the record of deletions and the thumbnail
   cache, three things to keep in step with the folder.
5. **The Windows cross-build with Qt** (B3): the step where a working tree can stop
   building for days; the spike should prove it before anything else is ported.

## Decisions to look at again

- **The command line ignores the model's LoRA capability on purpose** (`addLoras`'s
  comment). With the agent driving commands, the same job should give the same image
  from the window and from a command; the exception is better as a named flag of the
  request than as a difference of path.
- **The rounding in `latentToImage`** (truncation, every golden changes if fixed): the
  Qt port's spike checks byte identity with the golden; if the goldens are re-captured
  for another reason (a runtime upgrade), that is the time to round.
- **`presets.json` without a version**: the Qt Create screen turns presets into
  "recipes" (`roadmap_ui.md`), a change of meaning; that change is the time to make the
  file an object with a version.
