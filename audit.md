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
`TextEditBuffer` in `src/text/`, `PresetApply` in `controllers/`. The headless library
kept the name `domain`. Then R10, its four steps: `JobStatus` (which closes R9),
`jobs::runJob`, the stop in the model load (C1, C2), `jobs::Runner` and `jobs::Task`;
checked on Linux (goldens, a window run); what is left is the Windows QA.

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
and Cancel)**

1. **The launch around the job**: done by R10 step 3b. The folder check is
   `gallery::outputDirProblem`, the window's part of a start is one `beginJob()`, the
   thread is `jobs::Runner`'s; each `launch...()` keeps its job and its file name (the
   file name could still move into the job, with the window's part).
2. **The prompt the text encoder gets** (`ImageGeneratorController::compilePositive`):
   the model's quality boosters injected in the `Prompt`, then `PromptCompiler::compile`,
   or `prompt_chunks::compileBlocks` with `BREAK` between blocks when a prompt in blocks
   needs several chunks. Done for the window and `EpochSheet` by R11 step 1
   (`prompt::compileForRun`, called by `jobbuilder::build()`), and for the command line
   by step 2.
3. **The model list** (`ImageGeneratorController::update`, the `modelsDirty` block, and
   `modelTypeFromArch`): reading the registry, the entries, the missing models, keeping
   the selection by id, coming back on `config.lastModelId`, "defaults applied only when
   the selection really changes". `docs/ui.md` decided these behaviours; they are code
   of the controller. A headless `models::Selection` (list, selected id, whether the
   defaults apply) with tests.

**For steps 1 and 2 (design system, shell with Activity and notices)**

4. **What a job reports**: done by R10 steps 1 to 3b. `JobStatus` holds the stage,
   step / total, image n of m, and the outcome (done, stopped, failed, nothing, with the
   banner's title and message) behind a mutex; `jobs::Runner` owns it, and a job's
   success is read from its outcome.

**For step 3 (the command layer: one queue, Cancel always works, named actions)**

5. **One way to build a job** (H1): the command line builds `GenerationParams` by hand
   in `headless::parseGenerate` and never calls `jobbuilder::build()`; the window does.
   The command layer needs one `jobbuilder::Request` filled by the window, the command
   line and the agent alike (R11).
6. **Cancel during a load** (C1, `backlog.md`): the stop reaches ONNX Runtime only once
   `runPipelineImpl` has loaded the model and encoded the texts. "Cancel always works"
   is not true today.
7. **The end of an import** (`MenuController::handleModalActions`: the registration of a
   finished import in the registry; `MenuController`'s constructor: the rebuild of a
   lost registry from the model folders, and the replace guard): window code. There is
   no `import` command, so the agent cannot import a model, and a command run after a
   lost registry does not get the rebuild. Move both into `src/import` (the importer
   registers on `Done`, the registry opens repaired); the decided order ("register
   before any dialog action", `docs/import.md`) stays a rule of that code.
8. **Actions that have no command** (H4): list the models, LoRAs, ControlNets,
   upscalers; delete an image; Reuse; apply a preset; Enhance; import. Each needs its
   rule out of the window first (items 3, 7, 9, 10, 13).

**For step 4 (Create)**

9. **Reuse applied** (`ImageGeneratorController::reuseImageSettings`): `planReuse` is
   headless, but its application is not: the record's values written into
   `generationParams` by hand (the hires mode from the strings `"latent"` /
   `"upscaler"`, the sampler with its fallback, the seed locked, the LoRA ticks of one
   family, the ControlNet card, `activePresetId` cleared). `sd::applyRecord` does a
   near copy for Detail and `--from-image`. One `gallery::applyReuse(plan, record) ->
   ScreenSettings`.
10. **A preset applied** (`ImageGeneratorController::handleEvent`, the
    `selectedPresetId` branch, and `controllers/PresetApply.cpp`, which includes the widget
    `SettingsPanel.hpp`): the ControlNet kept only when installed and its image there,
    the note, the model index synced. A headless `presets::planApply`.
11. **The size and hires rules of the panel** (`SettingsPanel::runSize`,
    `hiresScaleMax`, `typedSize`, `effectiveHiresMode`, `extendAvailable`): which size a
    run will have is computed here for the card, again in `jobbuilder::build` and again
    in the pipeline (`applyRequestedSize`). Move into `jobbuilder` / `imagesize`; the
    card shows what the job builder says.
12. **Classic and Blocks** (`SettingsPanel::setBlocksMode`, `setPrompt`,
    `blocksJoinedAtSwitch_`): "Classic → Blocks gives the blocks back when the text has
    not changed since, else the whole text goes to Character" is widget code. A small
    `prompt_blocks::Form` state with tests.
13. **The LLM's life** (`ImageGeneratorController`: `startLlmLoad`, `parkLlm`,
    `llmNextDir_`, `llmParked_`, `enhanceAfterLoad_`, the collection in `update()`): old
    S1 point 2, now also needed by Enhance as a command. A headless `EnhancerSession`
    (`Unloaded, Loading, Ready, Parked, Enhancing`) whose transitions are tested.
14. **Small rules of the controller**: Edit sets the strength to 0.5 when it is 0 or 1
    (`handleEvent`, `improveRequested`); `tryLora` (the model selected, the LoRA ticked
    at 1, the trigger word put in); the question "the hires upscaler may not fit" (its
    decision is `gpu::fitsBeside`, its text and its three answers are in
    `launchGeneration`); the token counts of the PROMPT and REGIONS cards (end of
    `update()`).

**For step 5 (Create's tools)**

15. **The mask belongs to its source** (`update()`, `maskSourcePath_`): a new Edit
    source resets the mask, the brush and the extension. A headless `EditSession`.
16. **The CONTROLNET card's state** (`controlWantedId_[2]`, `controlListKey_`,
    `controlPreviewKey_`, `updateControlNetCard`, `putOnControlCard`): one ControlNet
    per family, restored at start, the preview's key. A `controlnet::CardState`.
17. **Detail's request** (`launchDetail`): the record read, the model found by id, each
    LoRA looked for by file name in the list; `headless::runDetail` builds the same
    request its own way. One `detail::requestFromRecord`.

**For step 6 (Library)**

18. **Delete** (`handleEvent`, `deleteRequested`): only a direct child of the output
    folder, leave Edit when its source is deleted, the neighbour selected. With the trash
    and the record of deletions of `roadmap_ui.md`, one `gallery::deleteImage` that
    moves to the trash and appends to the record; the window and the agent call it.
19. **Thumbnails** (P4): a disk cache keyed by path and file time is headless and
    survives; the decode on a worker pool is window code.

**For step 7 (Models, Import, Settings)**

20. **The catalogs and their watch** (`update()`: the LoRA folder stamp and the
    carry-over of ticks and strengths, the upscalers, the ControlNets, the detectors,
    each rescanned on its own flag once per second): one `catalogs::Watcher` that says
    what changed.
21. **The settings saved from nine places** (`config.save` in `ImageGeneratorController`
    five times, `TrainController` twice, `MenuController` once, `AppConfig::load`): a
    `SettingsStore` with one save point and a revision.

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
  strings written by the worker (R9).
- **One notice model.** An error is a value (title, message, action), raised by the job
  or the command, shown by the shell (step 2); no screen draws its own red line.
- **The design system is data.** `Theme::instance()` becomes a QML singleton of tokens
  generated from one source; no colour or size literal in a component.

---

## Refactors for the long term

Each with its current shape, target, steps, what checks it, what it breaks and what it
makes possible. Old S1, S5 and R9 are folded into R10.

**R10. One job runner** (before the port, step 0 / 3; high value, large effort; survives:
yes)
- Now: five `launch...()` functions (`ImageGeneratorController`), five `run...()` with
  the same try / catch (`GenerationService`), progress as raw pointers to atomics of a
  widget (`GenerationProgress` into `ResultPanel`), the error text shared without a
  lock (R9). Beside it, three more copies of "a thread, an atomic state, a cancel flag,
  a mutex for the text": `LoraTrainer`, `ModelImporter`, `PythonEnvSwitch`; and the
  epoch sheet's runner, the LLM's `std::async`.
- Target: `jobs::Queue` (headless, in `domain` + the runtime library): one worker, one
  job at a time, each job a value (`Generate`, `Upscale`, `Detail`, `Sheet`, `Recolour`,
  later `Train`, `Import`) with a name, a `JobStatus` behind a mutex, a `stop_token` that
  reaches the load (C1), and a finished / failed / stopped / nothing outcome. The window
  and the command line post jobs; the command line waits on the same queue.
- Steps: (1) done: `JobStatus` (`src/job/JobStatus`, in `domain`) replaces the atomics
  of `ResultPanel`; the controller owns it, the panel reads it, the five resets are one
  `begin()`; `GenerationProgress` is its own headless header, still the pointers the
  `sd` layer takes; (2) done: `jobs::runJob` (`src/job/RunJob.hpp`, in `domain`)
  replaces the five try / catch of `GenerationService`, whose runs return a `JobOutcome`
  (done / stopped / failed / nothing; the callbacks are gone), stored by
  `JobStatus::finish` only for the latest run; (3) done in two commits: 3a, the stop
  reaches the model load (C1, C2); 3b, `jobs::Runner` (`src/job/JobRunner`, in `domain`,
  one job at a time, a queue of several is in `ideas.md`) owns the thread and the
  status, `gallery::outputDirProblem` and one `beginJob()` replace the five copies of the
  launch, and a job's success is its outcome (not the panel's `generating` flag); (4) done: `jobs::Task` (`src/job/Task`,
  in `domain`), held as the last member of `LoraTrainer`, `ModelImporter`,
  `PythonEnvSwitch` and `EpochSheetRunner`, is their thread, cancel flag, process killed
  on Cancel, escaped exception and stop-and-join (the sheet's exception, before a
  terminate, is now a Failed run); each keeps its states, progress and texts; checked by
  `ctest` (with real processes) only, the window part is in `qa.md`. Not done, on
  purpose: these four on `jobs::Runner` (one job across the screens is the port's
  Activity panel), and the LLM's `std::async` (a value that comes back, no Cancel).
  Checked on all four steps at `f7ad22e`: the CUDA build; golden `verify` exact 6/6
  and `cancel-restore` on SD 1.5 and SDXL; through Xephyr on the CPU build, generations
  shown, a Cancel at step 1 back on the image before with no banner, a Cancel during
  the load stopped before the next session (the run ended 1.6 s after its start) and
  one during the LoRA merge in the same second, the next run loading again and
  finishing, the output-folder banner. Owed: the Windows QA (`qa.md`, "A stop during a
  model load" and "A cancel of the long tasks").
- Checked by: domain tests of the queue with stand-in jobs (stop before start, stop
  during, failure, nothing-to-do); the golden `verify` and `cancel-restore`; a QA pass on
  every button that starts a job.
- Breaks: `GenerationService`'s API, `ResultPanel`'s fields, `TrainController`'s sheet
  runner.
- Makes possible: Activity, Cancel always working, the agent's "one job at a time", a
  queue of several jobs (`ideas.md`), the Qt port of Create without copying the launch.

**R11. One front door for a generation** (before step 3; high; medium; yes)
- Now: the window fills `jobbuilder::Request` and calls `build()`; `headless::
  parseGenerate` fills `GenerationParams` itself (H1), compiles the prompt by string
  concatenation (H2) and checks other things; `EpochSheet` builds a third request.
- Target: `jobbuilder::Request` is the only input; `parseGenerate` produces one (with
  the flags that are deliberate exceptions, such as a LoRA on a model whose capability
  says no, as named options of the request), and so do the agent and the sheet.
  `prompt::compileForRun` (Before the port, 2) is called by `build()`.
- Steps: (1) done: `prompt::compileForRun` (`src/prompt/PromptForRun`, in `domain`) is
  the controller's `compilePositive` moved out; `build()` calls it, and `Request` carries
  the typed prompt, the boosters and the tokenizer instead of the compiled strings; the
  window (its run and its token count) and the epoch sheet (no tokenizer, as before) use
  it; nothing changes in what is seen;
  (2) done: the command line uses it: `headless::commandPrompts` (`HeadlessArgs.hpp`)
  reads `--prompt` and `--neg` as the card does and compiles them with the boosters
  (`withBoosters` is gone), for `generate`, `sequence` and `detail`; an image's own
  strings are kept as they are; the golden prompts are unchanged by it (a domain
  test), so no capture was needed; what changes is a prompt with an empty part
  between commas or a weight of more than two decimals; (3) done: `parseGenerate` fills
  a `Request` and `GenerateRun` holds the job `build()` returns (`generate`, `sequence`,
  the cancel-restore mode); the model's type and capabilities come from `model.json`;
  the command line's exceptions are named fields of the `Request` (the image's strings,
  LoRAs as given, no generation data, a mask file, regions as rectangles with their
  base); `Built::changed` says what the rules changed of what was asked, which the
  command line prints as warnings (the window ignores it); `--mask` and `--extend`
  without `--init` are refused; an Edit from the command line has no hires pass and its
  source's size; golden `verify` exact 6/6 on SD 1.5 and SDXL; (4) done:
  `parseGenerate` and the flag readers it shares with `detail` are in
  `src/headless/GenerateFlags` (in `domain`; part of R15), the debug flags are set by
  the runner before each run (a `sequence` gave every run its last line's), and
  `GenerationJob` has a defaulted `==`; `testSameJobBothWays` compares the command
  line's job with a `Request` filled as `launchGeneration` fills it, for a txt2img at a
  rounded size, the boosters, a LoRA, regions of the card, an Edit with a size and
  `--hires`, Pixel hires on a fixed VAE encoder. Its limit: the window's side is filled
  in the test, so the controller's own filling is not checked (it would need that filling
  out of the controller, with "Before the port" 11). Not comparable by design: the mask
  (a file / painted bytes), `--region-base` (the window has none), LoRAs on a model that
  says no.
- Breaks: the golden harness if (2) changes bytes; `headless_tests`.
- Makes possible: "the CLI and the window give the same image" by construction (the
  check of `qa.md`, "Left from QA pass 34", 2, today seen only on "a stone house").

**R13. A `ModelFamily` description** (before the FLUX.2 klein spike; medium; medium;
yes)
- Now: `ModelType` is `{SD15, SDXL}`, tested 66 times in 27 files, and the string
  `"sdxl"` is turned into it in seven places, each making anything else SD 1.5:
  `modelTypeFromArch` (`ImageGeneratorController.cpp`), `TrainSetup.cpp`,
  `RecordSummary.cpp` (twice), `SdModelConfig.cpp`, `ControlNetInfo.cpp`, and
  `TrainController::openTraining` keeps only `"sdxl"`. Sizes, memory estimates
  (`gpu::kSd15ModelMb`, `kSdxlModelMb`), the VAE factor, the text encoders, the
  preview matrix are spread.
- Target: `const ModelFamily& family(ModelType)` with id, names, native and allowed
  sizes, text encoders, VAE factor, memory estimate, LoRA family, preview matrix; one
  `std::optional<ModelType> familyFromId(string)` that refuses an unknown id instead of
  falling back.
- Steps: (1) the parse function, the seven call sites use it (an unknown arch now
  refused with a message); (2) data moved into the table field by field, each a commit.
- Checked by: domain tests per field; golden `verify` on both models.
- Breaks: nothing visible; registry entries with an unknown `arch` become "not usable"
  instead of SD 1.5.
- Makes possible: FLUX.2 klein as a family whose pipeline is another (the roadmap says
  "not a new `ModelType` branch": the description still says which pipeline runs it).

**R14. One load path and an execution plan** (old S7; independent; medium; medium; yes)
- Now: `loadModels()` (`SdLoader.cpp`) has a no-LoRA branch and a LoRA branch that each
  load every session; the provider choice is in `#if` blocks in `loadModels` (twice),
  `auxSessionOptions`, the `#ifndef USE_CUDA` blocks for `cpu_unet` (three), and the
  `Session EP` log. The LoRA path already falls back to a plain load.
- Target: an `ExecutionPlan` computed once (which options per component, whether the
  CPU copy of the UNet exists, whether the pool is shared) and one loop over the
  components; `applyLoras` returns options and their backing store as one value (L2).
- Checked by: golden `verify` with and without `--lora`, `cancel-restore`, a DirectML
  build compiled.
- Breaks: nothing visible. Makes possible: G1 fixed by the plan, DirectML testable, a
  third family's components listed as data.

**R15. `GoldenRun.cpp` split** (independent; medium; small; yes)
- Now: 1,267 lines, every command of the command line, the Ctrl+C watch, the sequence
  timing, the version text. Target: one file per command (`cmd_generate.cpp`,
  `cmd_detail.cpp`, ...), the shared choosers (`modelChoice`, `addLoras`,
  `modelFolderOf`) in one file. With R11 the generate parser shrinks to filling a
  `Request`. Checked by `headless_tests` and the golden harness. Breaks nothing.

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

Solid: one pipeline at a time is enforced twice (`generationThread_.joinable()` in each
launch, and `pipelineMutex()` held for the whole `runPipelineImpl`); the model cache is
never freed during a run (`releaseLoadedModels`, `withLoadedModelsReleased` take the
same mutex); the live preview slot has its own mutex; JSON settings are written through
a temporary file and a rename with a `.bak` (`JsonFileIO::atomicWrite`); damaged
settings, presets and registry are kept as `.corrupt` and read leniently; the PNG writer
writes through a temporary file (`gallery::writeImageFile`); a failed save is an error,
never a success (`saveImage`).

- **C1. A stop is not seen during the model load**: changed by R10 step 3a. The load
  checks the stop before each session and warm-up (`sd::LoadStopped`), the LoRA merge
  between LoRAs, layers and tensors, the pipeline between the steps before the
  denoising. To be seen working: `qa.md`, "A stop during a model load".
- **C2. The stop callback can outlive the model after an out-of-memory error**: closed
  by R10 step 3a (the callback is an `std::optional` reset before the model is freed).
- **R9. Error text shared with the worker without a lock**: closed by R10 step 1. The
  banner's title and text are `JobStatus`'s outcome, behind its mutex; a domain test
  writes it on one thread while another reads it.
- **C3. Files written in place, not through a temporary file** (read): the import's
  fingerprint (`import_plan::writeFingerprint`), the wanted state of the Python
  environment (`PythonEnvManager::setWantedState`), the files of
  `LoraTrainer`'s `writeText` (which files not read). A crash mid-write leaves an empty
  or cut file; for the environment state that is read as "no state". Do: one
  `writeFileAtomic(path, bytes)` beside `JsonFileIO::atomicWrite` and
  `gallery::writeImageFile`, used by all. Low / small / yes.
- **C4. A settings save that fails says nothing** (read): `AppConfig::save` catches and
  logs at INFO ("Config save error"); the nine callers do not know. A full disk or a
  read-only app folder loses every setting silently. Do: return the failure and show it
  once (a notice, step 2). Low / small / yes.
- **C5. Nothing keeps two processes off the card or the settings** (read): the window
  and a command (`generate`, `train start`) can run at once on the GPU; two windows
  write `config.json` last-writer-wins (each holds its own copy). The log already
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
- `AddExternalInitializers` only on clones (`makeLoraSession`, `reloadTextEncoders`).
- The cache uses `emplace` + `std::move`; `s_injectors` uses `operator[]`, which the
  invariant does not cover (the map of injectors, not the cache).
- No local `LoraInjector`.
- `LoraOverrides` lives until the session is built (by the structure of
  `makeLoraSession` and `reloadTextEncoders`, enforced by comment only, L2).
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
- **`cpu_unet` options**, **`Clone()` first**, **`LoraOverrides` lifetime**: the
  execution plan and the `PatchedOptions` value of R14 / L2.
- **Cache `operator[]`**: S8 (a `std::optional<Entry>`) has no `operator[]` at all.
- **Local `LoraInjector`**: a private constructor with `s_injectors`' owner as friend.
- **Raw prompt string as state**: the panel's text fields are the state today; in Qt the
  prompt object holds a `Prompt`, and strings exist only at the edges.
- **Display name from the path**: `ModelEntry` built only by `models::Selection` (Before
  the port, 3).

## The ONNX / GPU layer

Solid: one CUDA pool shared by the sessions of a model with its give-back; the text
encoders released on SDXL and reloaded with their LoRAs; the model dropped after an
out-of-memory error (QA pass 17); `allow_spinning` off only on the card's sessions;
telemetry off before the runtime starts.

- **S7** → R14 (still there, read).
- **S8. `ModelManager` is a hash map of one element** (still there, read): an
  `unordered_map` with an xxHash of a canonical string, for a cache cleared before every
  insert. An `std::optional<std::pair<Key, ModelInstance>>` does the same; keep the key
  normalisation. Low / small / yes.
- **G1. The CPU build loads the UNet twice** (read): `cpu_unet` is loaded under
  `#ifndef USE_CUDA`, which includes the plain CPU build, where `unet` is already on the
  CPU. Two copies of a UNet in memory for nothing (the comment says it is the DirectML
  fallback). Do: `#if defined(USE_DML)` (or the plan of R14). Low (the CPU build is the
  dev box's) / small / yes.
- **G2. Failures recognised by their text** (read): `saysOutOfMemory`,
  `saysCannotStart`, the static-encoder case (`describeOrtFailure`) and "terminate"
  (`runUnet` in `SdUNet.cpp`) search ONNX Runtime's messages. A runtime upgrade that
  rewords them turns an out-of-memory into a raw error, and a cancel into a CPU fallback
  on DirectML. Do: one `classifyOrtFailure(const Ort::Exception&)` using
  `GetOrtErrorCode()` first and the text second, with a domain test of the known
  wordings; checked again at each runtime upgrade (`docs/build_system.md`). Medium /
  small / yes.
- **G3. DirectML is compiled by nobody** (`roadmap.md` says it must be built and run
  before a release). From reading: the DML branch of `loadModels` declares the provider's
  entry point by hand; `cpu_unet` and its checks are the only CPU fallback; a Linux
  configure never compiles `USE_DML`. Do: a configure of the Windows DirectML build as
  part of each Windows build (compile only), until the roadmap's run. Medium / small /
  yes.
- **G4. Injectors of other models are kept on a load without LoRA** (read): the
  `erase_if` over `s_injectors` is in the LoRA branch only. They hold ONNX metadata, not
  weights: small. Goes with R14. Low / small / yes.
- **G5. The cancel and the out-of-memory paths are not covered by a test** (golden
  `cancel-restore` covers the hires cancel only): an out-of-memory run followed by a
  plain run is in `qa.md` (pass 25) and nowhere else.

What the Qt port changes here: nothing directly; but Qt Quick renders through the GPU
(OpenGL / D3D11 / Vulkan), and on a 12 GB card that is SDXL's margin. To measure in
the spike: the card's memory with the window open, before and during an SDXL run.

## Model families

- R13 is the item. What a third family touches, from reading: every `ModelType`
  ternary of `src/sd` (10 files), the registry's `arch` and `rebuildFromFolders`, the
  seven string conversions, `imagesize` (named sizes per family), `gpu` estimates,
  `lora_catalog::Family`, `controlnet::forModel`, the preview matrix, `TrainSetup`, the
  record (`modelType` string), Reuse's family rules. FLUX.2 klein also needs another
  pipeline (`roadmap.md`): a `Pipeline` interface chosen by the family, with SD's as one
  implementation, so `runPipelineImpl` is not branched.

## LoRA

Solid: the safetensors loader validates offsets, shapes and sizes before allocating
(`loadSafetensors`); the list refuses checkpoints, VAEs, ControlNets and files over 2 GB
(`lora_catalog::refusal`, also for `--lora-file`); weights are released after each load.

- **F1. A LoRA file is read whole, upcast to float32, once per component** (old, still
  there, read): `LoraInjector::computeMerge` calls `loadSafetensors(lo.path)` for the
  text encoder, the UNet and the second text encoder: three full reads per SDXL load, each
  doubling an fp16 file in memory. Do: read the header once per load, then only the
  tensors of the component (a filter on the name in `loadSafetensors`). Needs a golden
  run with a LoRA. Medium / small / yes.
- **L1. A candidate for the 19.4 GB of private bytes** (`backlog.md`, not measured):
  `ensureBaseWeights` loads the whole companion file of a component into `baseWeights_`
  as float32, and `computeMerge` builds the merged float32 tensors beside it; both are
  held until the session is built. For the SDXL UNet that is the linear weights twice in
  float32. Merging tensor by tensor (read the base tensor, merge, keep only the merged
  one) would halve the peak. To measure on Windows before and after; the Windows heap's
  keeping of freed blocks is the other candidate. Medium / medium / yes.
- **L2. `LoraOverrides` must outlive the session's construction, by comment** (read):
  `LoraInjector.hpp` and `makeLoraSession`. `applyLoras` returning a `PatchedOptions {
  Ort::SessionOptions; LoraOverrides; }` that the session constructor takes by
  reference makes the order structural. Low / small / yes.
- Formats (LoHa, LoKr), training: in `roadmap.md`, nothing to add.

## Import and the Python side

Solid: the subprocess command lines are quoted for Windows (`Subprocess.cpp`, backslash
rules); the whole process tree is killed on cancel; the two states of the environment
and the pip commands are one headless plan with tests; the venv is on local disk.

- **I2. A multi-line error of an import reaches the dialog as its first line** (the
  subagent found it; read again here): in `import_model.py`'s `__main__`, the
  `RuntimeError` and `FileNotFoundError` / `ImportError` branches print `ERROR:{e}`
  without joining lines, and many messages have several (`export_step`,
  `verify_export`, `check_dependencies`, `check_model_file`). The C++ side
  (`ModelImporter::runThread`, `onLine`) takes the `ERROR:` line; the rest goes to the
  log only. Only the catch-all branch flattens. Do: flatten in one helper used by every
  branch, with a test in `tests/scripts`. Medium / small / yes.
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
- **I3. The end of an import is window code** → Before the port, 7. Medium / small / yes.
- **I5. The exporters are not covered by a test of their routing**: `export_trace`
  (the dynamo retry), `export_policy`, `export_component_to_dir` and its resume,
  `write_model_json`, `controlnet_family` and `skip_connection_count` (pure, easy).
  Low / small / yes.
- **I6. Two parsers of the script protocol** (`ModelImporter::runThread` and
  `train::parseOutputLine`) with different tags. One headless parser of `PROGRESS:` /
  `ERROR:` / `VERIFY:` lines, tested, used by both. Low / small / yes.

## Headless and the command line

Solid: every flag is in a table with its values and help (`CommandLine.hpp`), unknown
flags are refused before anything loads, paths are made absolute from the folder the
command was typed in, a refusal leaves the log as it was, Ctrl+C stops the stoppable
commands as Cancel does. `CommandSettings.hpp` is followed by every command that takes a
setting (generate, upscale, detail, detect, sequence, the train commands); the others
need none.

- **H1. `generate` does not go through `jobbuilder::build()`** (read): `parseGenerate`
  (`GoldenRun.cpp`) fills `GenerationParams` itself. Rules of `build()` it does not
  apply: an Edit asks no size and runs no hires pass (the command can run hires on
  `--init`); the size is not passed through `imagesize::effective` (the pipeline's
  `applyRequestedSize` does its own); Pixel and Upscaler hires are not turned to Latent
  on a model whose encoder has a fixed size; an extension is not refused on a model that
  cannot take it; LoRAs on a model whose capability says no (documented as deliberate in
  `addLoras`). CLAUDE.md names `jobbuilder::build()` the one place of a job's rules.
  Closed by R11 step 3 (the LoRAs stay deliberate, a named field of the `Request`).
- **H2. The prompt is compiled differently** (read): the window parses the typed text
  into a `Prompt`, injects the boosters and compiles it (`compilePositive`), with
  `BREAK` between blocks when needed; `withBoosters` (`GoldenRun.cpp`) appends ", " and
  each booster to the raw text and the pipeline gets that. Whether the two give the same
  tokens for a prompt with weights, odd spacing or blocks was not checked (it needs a
  run). Closed by R11 step 2: one compile for both.
- **H3. `--then-upscale` is checked after the generation** (read): `runGenerate`
  validates the upscaler id only once the image is made, and an unknown id then throws
  `std::invalid_argument`, printed as "bad command line" with exit code 1 after a
  successful generation. The table's promise ("stops the run before anything is
  loaded") is broken for this flag. Do: resolve the upscaler in `parseGenerate`. Low /
  small / yes.
- **H4. What the agent can call today without the window**: `generate` (with img2img,
  inpainting, outpainting, regions, ControlNet, hires, `--from-image`), `upscale`,
  `detail`, `recolour`, `sheet`, `info`, `detect`, `canny`, `gpu-info`, `python-env`,
  `train start / list / delete`, `sequence`. Missing for the agent's tools of
  `roadmap.md`: listing models, LoRAs, ControlNets and upscalers; importing a model;
  deleting an image; applying a preset; Enhance; anything of the window's state (what
  is selected, the prompt on screen). Each needs its rule moved out first (Before the
  port, 3, 7, 10, 13, 18).
- **H5. The flags are read one by one in each runner** (`argValue` calls in
  `parseGenerate`, `runDetail`...): the table says which flags exist, not what they set,
  so the help and the parsing can drift. With R11 the table could carry a setter per
  flag into the `Request`. Low / medium / yes.
- R15 (the split of `GoldenRun.cpp`).

## Tests

What `domain_tests` covers (one program, 17 files, about 3,000 checks): the tokenizer,
the prompt (parse, compile, merge, blocks, chunks), the samplers and schedules, the
inpainting masks, regions, the job builder, LoRA parsing and matching, the gallery
(scan, naming, selection, records, the A1111 text, the history), the platform helpers,
the import (plan, registry, the environment's states with stand-in Pythons, the
subprocess), the LLM answer and its merge, the settings and presets, ControlNet specs,
detectors' decoding, the ONNX wire parser, the Train screen's rules. Strong where the
rules were moved out; empty where they were not.

- **T1. Not covered**: everything listed in "Before the port" (the launch, the model
  list, Reuse applied, presets applied, the size of the card, Classic / Blocks, the
  LLM's states, the mask and ControlNet card states, delete); the pipeline itself
  (golden only); `ModelManager` and the loader; the job flow end to end with a stand-in
  pipeline. Each item of "Before the port" should come with its tests before the port,
  so that the Qt screen is checked against them.
- **T2. What the golden harness does not cover** (`docs/golden_harness.md` and the
  combos): ControlNet, regions, detectors, the upscaler and the Upscaler hires mode,
  inpainting and outpainting, Recolour, Detail, the samplers other than the default and
  LCM, Latent hires, a batch with a contact sheet, the Windows build's bytes ("not
  checked"). Not run since 1.32.0: ControlNet, regions, detectors, upscaler. Do: a
  combo per feature on SD 1.5 (short), in a `verify-all` mode. Medium / medium / yes.
- **T3. A test that the window and the command line build the same job**: done by R11
  step 4 (`testSameJobBothWays`), with the limit said there: the window's `Request` is
  filled in the test.
- **T4. Hard to test because of globals, not because of the code**: the model cache
  and its mutex (`modelManager()`, `pipelineMutex()` in `SdPipeline.cpp`), the noise
  source (`pipelineNoise()`), `s_injectors`, the debug paths (`g_debugLatentPath`),
  the tokenizer, `Logger`, `platform::executableDir()` read deep in the code
  (`resourceDir()` in the pipeline for detectors). A `RunContext` passed to
  `runPipelineImpl` (cache, noise, paths, logger) would let a test run the pipeline with
  stand-ins. Medium / large / yes.
- **T5. The tests depend on their order** (`docs/build_system.md`: "an order kept as it
  was, some share the temporary folder") and are one `ctest` test, so a failure says
  "domain_tests" and the first broken check. Do: a temporary folder per test function;
  then one `ctest` entry per area (the program takes an area name). Low / small / yes.
- **T6. The Python side** (I5, and the training loop, which only a real training
  checks).

## Performance

The UNet dominates a run; only these matter.

- **P4. Thumbnails decoded from the full file at every start** (old, still there, read):
  `refreshGallery` queues every image without a thumbnail, `ui::loadThumbnail` decodes
  the whole file, a texture is kept per image for the session. Survives the port only if
  made headless: a disk cache (path + file time → a small PNG) and a decode limited to
  the visible part. Medium / medium / the cache yes, the strip no.
- **P8. Small things in the run** (old; not read again): five latent-sized vectors per
  step, each log line flushed. To read before any work. Low.
- **P9. The start reads the registry, the four catalogs and the gallery on the UI
  thread** (`update()` on the first frame; each logs its time). Not measured here; with
  the port, the catalogs of Before the port 20 can scan on a worker. Low / small / yes.
- Model load time: the loader reads the UNet graph (a few MB) and edits it in memory at
  each load; the weights load is ONNX Runtime's. Nothing to propose without a
  measurement.
- Memory peaks: L1 (LoRA merge). Qt's GPU rendering beside SDXL (G section).

## Build and dependencies

Solid: presets for the Linux builds, the ONNX Runtime root checked at configure, the
library looked for again at each configure, the domain library forbidden SFML / OpenCV /
ONNX Runtime by its missing include paths, sanitizers on the tests, a lint profile the
code passes.

- **B1. Warnings**: `-Wall -Wextra -Wpedantic`, no `-Werror`, no `-Wshadow`,
  `-Wconversion`, `-Wold-style-cast`, `-Wnon-virtual-dtor`. Do: `-Werror` on `domain`
  and the tests first (they pass `-Wall -Wextra`, not checked), `-Wshadow` next. Low /
  small / yes.
- **B3. The Windows cross-build with Qt** (`roadmap_ui.md`: "the main risk"):
  `scripts/build-windows.sh` downloads SFML's zip and copies every DLL of three folders
  (`_WIN_DLL_DIRS` glob in `CMakeLists.txt`). With Qt: the MinGW Qt for Windows plus host
  tools of the same version (`QT_HOST_PATH`), and `windeployqt` does not run on Linux, so
  the QML modules and plugins to copy must be listed by hand or by `qt_generate_deploy_
  qml_app_script` (CMake ≥ 3.24; this project asks 3.14, the presets 3.21). Plan it in
  the spike. High / medium / yes.
- **B4. Versions**: `docs/build_system.md` agrees with `scripts/build-windows.sh` for ONNX
  Runtime (1.32.0, CUDA 13), OpenCV (4.14.0), GenAI (0.20.0); it does not name SFML
  (2.6.1) nor nlohmann_json (3.12.0 on Windows, the system's on Linux); the DirectML
  build uses ONNX Runtime 1.24.4 (`ONNX_DML_VERSION`), which the doc does not say. Low.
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

- **X1. Names from a PNG are used as paths on the command line** (read): with
  `--from-image` or `detail`, a LoRA name of the record becomes `lorasDir / l.file`
  (`addLoras`), the ControlNet `controlnetsDir / record->control.model`, the model
  `imported / record.modelId` (`modelFolderOf`). A record (the app's own or another
  tool's `<lora:...>` tag) can hold `../` or an absolute path: `std::filesystem`'s `/`
  then leaves the folder, and the command loads a safetensors file or an ONNX model from
  elsewhere. The window matches names against its lists, so it is not affected. Do:
  keep only `path(name).filename()` and refuse a name with a separator, in one helper
  used by the three. Medium / small / yes.
- **X3. Training passes any file to Python as the checkpoint** (read): the window's
  file picker offers "All files" beside `*.safetensors`, `train start --checkpoint`
  takes any path, and `train::gatherCheckInput` (`TrainSetup.cpp`) only checks that the
  file exists. `train_lora.py` then calls `from_single_file`, which loads a `.ckpt`
  with `torch.load`. Ruled out as an open door: torch 2.15 (the pin) unpickles with
  `weights_only=True` by default, which refuses arbitrary objects; what is left is that
  restricted unpickler's own flaws, and a file of another kind failing late inside
  Python with a torch error. Do: refuse a file that is not a safetensors checkpoint of
  the model's family in `gatherCheckInput`, with the import's
  `SafetensorsInspector`, as a finding of the check (no training starts). Low / small /
  yes.
- **X4. On Windows, Python's output comes back in the wrong encoding** (read, not run):
  the app's manifest makes the app's process UTF-8, not the Python it starts. Python
  3.12 writes to a pipe in the system code page (cp1252 on a French Windows), the app
  reads the lines as UTF-8. Ruled out: `export_console.py` sets `errors="replace"`, not
  the encoding; no `PYTHONUTF8` or `PYTHONIOENCODING` is set (grepped `src/` and
  `scripts/`); `import_model.py` reads `verify_model.py`'s output with `text=True`, in the
  same code page, and prints it again. Effect: a status or `ERROR:` line naming a file
  or folder with an accent is shown and logged garbled; the training's `saved:` paths are
  printed garbled by `train start` (the window only counts them). If such a line is ever
  put into an `nlohmann::json` value, `dump()` throws on invalid UTF-8; no such path was
  found, not searched exhaustively. The JSON files the scripts write are safe:
  `json.dump` escapes to ASCII. Do: set `PYTHONUTF8=1` in the environment of every
  Python the app starts (one place: the subprocess launch or `PythonEnvPlan`), which also
  makes `open()` without `encoding=` read UTF-8 (`write_capabilities` reads and writes
  `model.json` without one). A Windows check with a checkpoint whose file name has an
  accent. Low / small / yes.
- **X2. Values of a record are not bounded on the command line** (read): steps, size,
  CFG, hires scale come from the record (`sd::applyRecord`, `recordFromParametersText`)
  and reach the pipeline without the window's rules (H1); a text with `Steps: 100000`
  or a size of 20000 px is run as asked. R11 brings the bounds. Low / small / yes.

## Docs and tracking files

- **D1. `docs/ui.md` names doc files that are gone**: "Cards with a doc of their own"
  (`image_size.md`, `upscaler.md`, `controlnet.md`, `inpainting.md`, `recolour.md`,
  `scheduler.md`, `cfg_guidance.md`) and "**Detail** and **Upscale**: detailer.md,
  upscaler.md". Say they are the docs of before (`a282991`) or drop the line. No comment
  in `src/` names a removed doc (checked); `resources/app.manifest`'s comment names
  `docs/00_overview/build_system.md`.
- **D2. `docs/build_system.md`, Tests**: the list of test files leaves out
  `region_tests`, `job_tests`, `train_tests`; "see The domain library below" points up.
- **D3. `.clang-tidy`** points to `docs/00_overview/build_system.md`.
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
| `controllers/ImageGeneratorController.cpp` | 2,242 | Before the port 1–21 | rewritten |
| `ui/widgets/SettingsPanel.cpp` | 2,206 | old S4 / S5: dropped with the port | rewritten |
| `controllers/TrainController.cpp` | 1,406 | glue; nothing to move | rewritten |
| `headless/GoldenRun.cpp` | 1,267 | R15 | kept |
| `sd/SdPipeline.cpp` | 1,108 | the record building (`buildRecord`), the saving and the failure classification (G2) out of the run; `runPipelineImpl` (330 lines) cut into setup / per-image / end | kept |
| `ui/widgets/ResultPanel.cpp` | 971 | dropped with the port | rewritten |
| `views/TrainView.cpp` | 812 | dropped with the port | rewritten |
| `tests/domain/import_tests.cpp`, `train_tests.cpp` | 1,729, 1,634 | one file per module tested | kept |

Classes with too many jobs: `ImageGeneratorController` (eight: settings, LLM, jobs,
gallery, catalogs, ControlNet card, mask, Reuse / presets), `SettingsPanel` (state,
widget, rules, message bus), `GenerationContext` (`SdTypes.hpp`: sessions, options,
names, flags, kept text, the cancel handle, all public).

**Q2. Duplication** (each with the one shape that replaces it):

- The five `launch...()` and the five `run...()` → R10.
- Seven string-to-`ModelType` conversions → R13.
- A LoRA looked for by file name in four places (`launchDetail`, `tryLora`,
  `addLoras`, `planReuse`) → `lora_catalog::findByName(list, name)`.
- Settings applied from a record twice (`reuseImageSettings`, `sd::applyRecord`) →
  Before the port 9.
- The detail request built twice (`launchDetail`, `runDetail`) → Before the port 17.
- The size of a run computed three times (`SettingsPanel::runSize`, `jobbuilder::build`,
  `applyRequestedSize`) → Before the port 11.
- LoRAs dropped for a model without the capability twice (`jobbuilder::build`,
  `GenerationService::run` and `runDetail`) → once, in the builder.
- The background task pattern four times (`LoraTrainer`, `ModelImporter`,
  `PythonEnvSwitch`, the generation thread) → R10: done (`jobs::Runner`, `jobs::Task`).
- The catalogs scanned and watched each their own way (LoRA stamp, ControlNet folder
  time, registry file time) → Before the port 20.
- Python: R16.

**Q3. Dead code**: `presenters/MenuPresenter.*` (an empty class, a member of
`MenuController` that is never used); `ui/widgets/base/Widget.h` (one user, dropped with
the port). Delete the first. No `#if 0`, no TODO left in `src/`. Low / small.

**Q4. Singletons and globals**, and whether each is justified:

- `Theme::instance()`: justified for the SFML window; becomes the QML token singleton.
- `modelManager()`, `pipelineMutex()`, `s_inferenceFailureSeen` (`SdPipeline.cpp`): one
  model per process is a real constraint, but as statics they hide it → T4's
  `RunContext`.
- `pipelineNoise()`: a global RNG serialised by the pipeline mutex → belongs to the run.
- `s_injectors` (`SdLoader.cpp`): a cache of metadata per model → member of the cache.
- `g_debugLatentPath`, `g_debugCondPath`: debug flags set by the command line, read by
  the pipeline → fields of `GenerationParams` (debug section).
- `sd::clipTokenizer()`: justified (immutable, read once).
- `platform::executableDir()`, `Logger`: justified, but read deep in the pipeline
  (`resourceDir()` for the detectors).
- `g_stop`, `g_interrupts`, `g_launchDir` (`GoldenRun.cpp`): justified by the signal
  handler.
- The NVML static, the file drop target: justified.

**Q5. Error handling: four ways at once.**

- Exceptions: `std::runtime_error` for the pipeline, `std::invalid_argument` as the
  command line's "bad command line", `NonFiniteOutputError` subclasses.
- `std::optional` for "absent or broken" (records, the A1111 text).
- `bool` returns (`writeText`, `setWantedState`, `upscaleFile`'s "stopped").
- Strings: `lora_catalog::refusal` returns "" for success.
- Errors logged and dropped: `AppConfig::save` (C4); `PresetManager`'s saves (not
  read); `warmupSession` (deliberate); the registry add (logged as error, deliberate);
  the Python swallowed exceptions the subagent listed (`ort_probe.import_ort`,
  `_graph_has_dynamic_spatial`, `load_single_file_pipeline`'s first attempt).

  See "Practice and tooling" for the policy.

**Q6. Types and interfaces**:

- `runPipeline` takes ten positional arguments, four raw pointers (old small thing,
  still); `RunHooks` exists and `runPipelineOnImage` takes it: `runPipeline(Job, RunHooks)`.
- Bool parameters: `applyModelDefaults(view, bool)`, `encodeImage(..., /*sample=*/false)`,
  `loadUnetSession(..., bool optsAreOwn)`.
- Stringly typed values in the record: the hires mode `"latent"` / `"upscaler"` (read
  with ternaries in `reuseImageSettings`), the family `"sdxl"`, sampler ids (converted
  with `samplerFromId`, fine).
- Out-parameters in `fitSizeToModel` and `applyModelSettings(..., GenerationParams& p,
  std::vector<std::string>& notes)`.
- Public fields that need an invariant: `GenerationContext` (a session and its name
  strings must agree), `SettingsPanel`'s three parallel vectors `availableLoras`,
  `loraSelected`, `loraScales` (+ `loraScaleFields`, `loraFamilies`, `loraWords`; their
  lengths are checked by hand at each use in the controller) → a vector of one
  `LoraRow` struct.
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
`DialogTask` for system dialogs, and the four task classes of Q2, each with its own
atomics and mutex. Sound piece by piece (no data race found besides R9 and C2); the cost
is the number of shapes. One `jobs::Queue` for heavy work (R10), the `WorkQueue` for
light work, the `DialogTask` until Qt's own dialogs: three shapes instead of seven.

**Q9. Logging**:

- Three levels (info, warn, error), no debug, no milliseconds in the time stamp (timing
  is logged as text by `fmtMs`), no thread or job id, a flush per line, strings built
  even when not needed.
- What a QA report lacks: which job a line belongs to when two threads log (the
  thumbnail workers, the generation, the checks); the build commit at the head of the
  log (`--version` prints it, the window's log is not read here, to check).
- Do: a job id prefix set by the runner (R10); milliseconds; the commit and the build
  kind as the first line.
- Low / small / yes.

**Q10. Naming and consistency**:

- `Theme.h` among `.hpp`.
- `managers/` holds only the logger; `enum/` one header; `presenters/` an empty class.
- `GoldenRun.cpp` holds every command, not the golden run.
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
  user text; `G2`'s classification is part of it.
- The command line prints `userText`, logs `detail`.
- Nothing is caught and only logged unless the line carries the reason
  (`// NOLINT(bugprone-empty-catch): ...` already does this for empty catches).
- Cost: medium, file by file, starting with the settings (C4) and the job outcome (R10).

**Ownership rules.** No raw `new` / `delete` was found in `src/` (not grepped
exhaustively; the code uses values, `unique_ptr`, `shared_ptr`). Rules to keep:

- A lifetime that only a comment enforces becomes a type: `PatchedOptions` (L2),
  `OrtFeed` owning its data, the stop callback scoped to the context (C2).
- A pointer handed to another thread is to an object the runner owns: `GenerationProgress`'s
  raw pointers into a widget go with R10.
- `shared_ptr<void>` backing (`LoraOverrides`) stays private to the injector.

**Tooling to adopt**, for one developer without CI:

| Tool | Catches here | Cost | Fits |
|---|---|---|---|
| clang-tidy, more checks: `misc-include-cleaner`, `readability-function-size` (a limit, e.g. 150 lines), `modernize-use-nodiscard`, `cppcoreguidelines-pro-type-member-init`, `concurrency-*` | dead includes (compile time), new god functions, ignored results | a first pass to make the code pass, then nothing | yes, in `scripts/lint.sh` |
| ThreadSanitizer on `domain_tests` (`WorkQueue`, `jobs::Runner`, `jobs::Task`) | R9-like races in the runner | a build folder, a minute | yes, as `asan` is |
| ASan + UBSan on the app on Linux CPU, one generation | memory errors in the pipeline and the loader (C2-like) | a build without the sanitizer-hostile ONNX Runtime parts is not possible; ASan with ORT works but is slow | once, by hand, after R10 / R14 |
| clang-format check (`git diff` through `clang-format --dry-run`) | style drift | seconds | yes, as a pre-commit hook |
| Pre-commit hook: format check + `ctest` of `domain` (seconds) | the commit of a broken rule | seconds per commit | yes; lint stays by hand |
| `-Werror` on `domain` and the tests | warnings left in | none once clean | yes |
| Coverage (`--coverage` on `domain_tests`, `gcovr`) | which rules have no test (T1) | a build folder, once per port step | yes, by hand |
| include-what-you-use | headers included for nothing | noisy; clang-tidy's include-cleaner does most of it | no |
| ruff + mypy on `scripts/` | the `ort` annotation, unused names, `free()`-like slips | seconds | yes, in the pre-commit hook |

---

## Old items closed or dropped

- S1. Points 1 and 4 are R10 and "Before the port" 20; point 2 is "Before the port" 13.
  Changed, not closed: five `launch...()` now, not three.
- S4. `SettingsPanel::render()` in one function: dropped with the port (advice: "Panels
  are views").
- S5. Panels as data, widget and bus: dropped with the port (advice); the atomics part is
  R10.
- S6. `PresetApply.cpp` includes the widget: moved to `controllers/` by R12, still
  window code: "Before the port" 10. `SdUtils.hpp` mixing fp16, RNG and image
  conversion: not split by R12 (moved whole to `sd/ort/`); the RNG is Q4, the fp16 and
  image conversion are open.
- S7. Kept as R14. S8 kept. R9 kept.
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

- `backlog.md`, Medium: C1 is the cause of the item "A stop waits for a model load"
  (read): the item can name `runPipelineImpl`'s callback placement and the
  `loadModels` without stop checks, and the close during a sheet as the same cause.
- `backlog.md`, Medium, LoRA memory: L1 as the candidate to measure first.
- `backlog.md`: C2 (stop callback after an out-of-memory error), I2 (import errors cut
  to their first line), H3 (`--then-upscale` checked late), X1 (record names as paths)
  as bugs.
- `backlog.md`, Low: D5's two SFML items marked "closed by the port's step 9 unless seen
  again".
- `roadmap_ui.md`, step 0: add to the spike's pass list the card memory with the Qt
  window open beside an SDXL run (G section), and the deployment of the QML modules from
  Linux (B3).
- `roadmap_ui.md`, step 3: the command layer's prerequisites of "Before the port" 5–8.
- `roadmap.md`, "A built-in agent": the list of H4 (what the agent can call today and
  what is missing).
- `roadmap.md`: D4's three SFML assumptions.
- `qa.md`: one Windows check for X4: import a checkpoint whose file name has an accent,
  and look at the dialog's status line and the log.

## What will hurt first as the app grows

1. **The port itself, if the rules move with it instead of before it.** About 20 rules
   live in the controller and the panels ("Before the port"); copied into QML objects
   they would be written a second time without tests, and the two windows of the
   transition would disagree. Moving them first is the cheapest part of the port.
2. **The agent on a command line that is not the window.** The agent calls commands;
   the commands build jobs another way (H1, H2), lack the list, import and delete
   actions (H4), and cannot be cancelled during a load (C1). R10 and R11 are its
   blockers as much as the tool layer of `roadmap.md`.
3. **A third family.** Seven places turn an unknown family into SD 1.5 silently (R13);
   FLUX.2 klein adds a second pipeline on top.
4. **A large output folder.** A full scan and decode at start (P4), a texture per image;
   and with the trash and the record of deletions, a second file to keep in step with
   the folder. The thumbnail cache should come with the Library step.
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
