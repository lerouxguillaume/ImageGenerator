# Codebase audit — 2026-12-05

Audit of `main` at `6b919ae`. Read-only: nothing was built, run or changed, so every
finding below comes from reading the code, and every performance point is a candidate
to measure, not a measured gain.

## Status

Fixed on 2026-12-06 (struck through below, each with its commit): R1, R2, R3, R5, R8, R10, S2, S3, I2, I3, I4, I5,
I6, F2, F3, B5 (the option), three of the "free things", two of the import's smaller points,
and halves of F1 and I7; P1, P3 and the preset copy of P2; then, the same day without a
GPU: R4, R6, R7, I1, F4 and two smaller points of the import; B3, half of S6, four of the
"free things", and step 3 of S1 (the job builder). The import and
parser items were checked by `domain_tests` only; R2, R3, P1, P2 and P3 were also seen
in the window on Linux. The checks still owed are in `qa.md` ("Import: what is left on
disk is put right", "The window no longer waits"). Everything else is as the audit
found it.

## Summary

The core is in good shape. The pipeline (`src/sd/`), the headless rule modules
(`gallery`, `detect`, `detail`, `inpaint`, `size`, `upscale`, `prompt`, `import/ImportPlan`)
and the persistence code are small, single-purpose, tested and carefully commented.
Threading is deliberate (one generation thread, a pipeline mutex, a fixed thumbnail
pool) and file writes of JSON are atomic with a backup.

The weak area is the layer between the UI and those modules. Three files hold most of
the single-responsibility debt:

| File | Lines | Longest function |
|---|---|---|
| `src/controllers/ImageGeneratorController.cpp` | 1845 | `update()` 373, `handleEvent()` ~270, `launchGeneration()` 209 |
| `src/ui/widgets/SettingsPanel.cpp` | 1575 | `render()` 870, `handleClick()` 245 |
| `src/ui/widgets/ResultPanel.cpp` | 806 | `render()` 414 |

The ten things most worth doing, in order:

1. Fix the three UI-thread blocks (R1, R2, R3): small, and each one freezes the window.
2. Write generated images through a temporary file (R4).
3. Split `ImageGeneratorController` along the seams it already has (S1).
4. Put the OS dialogs and the executable path in one platform module (S2, S3); this also removes the shell-quoting bug (R5).
5. Stop the per-frame disk access and copies in `update()` (P1, P2).
6. Decode the selected image off the UI thread, and read its record once (P3).
7. Split `SettingsPanel::render()` per card (S4).
8. Add a CI run of `ctest` and the Python tests (B1).
9. Remove the dead and leftover items (section "Free things").
10. Measure the two GPU candidates (P6, P7) before deciding anything.

Not covered in depth: the Python export scripts (they have their own
`scripts/AUDIT.md` from 2026-07-07), the LLM enhancer, the prompt DSL internals, the
detector decoders, the text widgets, and the content of `tests/domain_tests.cpp`.
The GPU memory behaviour already tracked in `backlog.md` is not repeated here.

---

## 1. Robustness

### ~~R1 — Changing the LLM folder during a load freezes the window (medium, small fix)~~
**Fixed 2026-12-06: `f2c2d40`** (the folder asked for meanwhile is remembered and loaded when the running load ends). Not run: no LLM folder on the Linux box (`qa.md`). Closing the app during a load still waits for that load.
`saveSettings()` calls `startLlmLoad()` without checking that a load is running
(`ImageGeneratorController.cpp:349`). `startLlmLoad()` assigns a new `std::async`
future over `llmLoadFuture` (`:284`); assigning over a future from `std::async` waits
for the old task. So saving a new LLM folder while the first one is still loading
blocks the UI thread for the rest of that load. The Enhance path does check
(`:1453`). Same class of problem at exit: the controller's destructor waits for
`llmLoadFuture` and for `browseFuture`, so closing the app with the folder dialog open
hangs until the dialog is closed.
Fix: a small owner for the LLM (see S1) that queues the newest request instead of
overwriting the future; for the browse, a `jthread` plus a result slot.

### ~~R2 — "Choose image" on the CONTROLNET card blocks the frame loop (medium, small fix)~~
**Fixed 2026-12-06: `f2c2d40`** (`DialogTask`: the three dialogs on their own thread, and the app no longer waits for an open dialog at exit). The dialog functions are still in the two controllers (S2).
`browseForImage()` is called directly from `updateControlNetCard()`
(`ImageGeneratorController.cpp:1095`), on the UI thread, while the folder browse of
the settings window goes through `std::async` (`:1271`). With the dialog open the
window is not redrawn and does not answer; during a generation the progress and the
live preview stop too. The import dialog's `browseForFile()` is called the same way
(`MenuController.cpp:186`).
Fix: the same async path for all three dialogs (S2).

### ~~R3 — Selecting an image decodes it on the UI thread (low to medium)~~
**Fixed 2026-12-06: `f2c2d40`** (no decode of the image already shown; a newly selected image is decoded on a worker while the picture before stays). Still on the UI thread: the decode when nothing is on screen (start, end of a run) and the upload of the texture.
`selectGalleryImage()` loads the full image with `sf::Image::loadFromFile`
(`ImageGeneratorController.cpp:876-882`) on the UI thread. A 4x upscale of an SDXL
image is 4096 px: a visible hitch on each arrow key in the gallery. `refreshGallery()`
ends with `selectGalleryImage()` too, so the shown image is decoded again after every
run, every delete and every model change (`:1569`), even when it did not change.
Fix: skip the reload when path and file time are the same; decode on the thumbnail
pool and swap the texture when ready.

### ~~R4 — A generated image is written straight to its final name (medium, small fix)~~
**Fixed 2026-12-06: `9609cfc`** (`gallery::writeImageFile`: the pipeline, the upscaler and the detailer). Tested in `domain_tests`; no image was generated with it (no GPU that day, `qa.md`).
`saveImage()` opens the output path and writes into it (`SdPipeline.cpp:388-396`).
A full disk or a crash mid-write leaves a truncated `img_*.png` that the gallery then
lists as "No preview". The check after the write throws, but the partial file stays.
`JsonFileIO::atomicWrite` already has the right pattern (temporary file, then rename).
Fix: write to `<name>.tmp`, rename, and remove the temporary file on failure. The
upscaler and the detailer write files the same way and should share the helper.

### ~~R5 — Paths are pasted into a shell command (low, fixed for free by S2)~~
**Fixed 2026-12-06: `53ad2e6`** (zenity through `Subprocess`, an argument vector; tests in `domain_tests`).
The three zenity helpers build a command line with the path between single quotes
(`ImageGeneratorController.cpp:79-80`, `MenuController.cpp:35-38`). A folder name with
a `'` in it breaks the command, and could run something else. The path comes from the
user's own `config.json`, so this is a robustness problem more than a security one.
Fix: start zenity through `Subprocess` (an argument vector, no shell), which the
project already has and tests.

### ~~R6 — img2img without a VAE encoder runs txt2img (low)~~
**Fixed 2026-12-06: `9609cfc`** (an error, before the model is loaded). Not run: it needs a model without a VAE encoder (`qa.md`).
`SdPipeline.cpp:748-749` logs "falling back to txt2img" and goes on, while the comment
at `:79-82` says the opposite rule ("Never fall back to txt2img"). The window prevents
it (the Edit button is disabled, `ImageGeneratorController.cpp:1770`), so this is
reachable from the headless flags only. One rule would be clearer: throw, as the
in-memory branch just above already does.

### ~~R7 — The crash handler takes a lock (low)~~
**Fixed 2026-12-06: `5edbe1d`** (`Logger::crashLine`, plain writes to a descriptor of its own; the line has no timestamp). `onTerminate` still goes through `Logger::error`: it is not a signal handler. Compiled for Linux only; the Windows branch (`_open` / `_write`) has not been compiled.
`onSignal()` calls `Logger::error` (`main.cpp:52-55`), which locks a mutex and writes
through iostreams. A SIGSEGV raised while another thread, or the same one, holds the
log mutex deadlocks instead of exiting. Fix: in the handler, `write()` a fixed string
to the log's file descriptor, then `_Exit`.

### ~~R8 — Allocation between `fork` and `exec` (low)~~
**Fixed 2026-12-06: `34e965d`.**
The child branch of the POSIX `Subprocess::start` copies the argument vector after
`fork()` (`Subprocess.cpp`, child block). In a process with several threads only
async-signal-safe calls are guaranteed there. glibc makes it work in practice. Fix:
build `argv` before the `fork`.

### R9 — Error text shared with the worker thread without a lock (low, by design today)
`onError` / `onNothing` write `rp.generationErrorMsg` and `generationErrorTitle` from
the generation thread (`ImageGeneratorController.cpp:599-603`, `:782-787`); the panel
reads them only after `generationFailed` is true (`ResultPanel.cpp:198-209`). The
atomic store after the write makes this correct, but only as long as every writer
keeps that order and nobody reads the strings elsewhere. A small `JobStatus` object
with a mutex (as `preview::Slot` does for frames) would make it safe by construction.

### ~~R10 — Gallery scan compares extensions as written (low)~~
**Fixed 2026-12-06: `a4b0ed3` (gallery: extension in any case, the name as second key), `657edae` (LoRA scan: extension in any case).**
`gallery::scan` accepts `.png`, `.jpg`, `.jpeg` in lower case only
(`OutputGallery.cpp:13-14`); a `PHOTO.JPG` dropped in the output folder is not shown.
`upscale::scan` already lowers the extension (`UpscalePlan.cpp:65`). The LoRA scan has
the same limit (`ImageGeneratorController.cpp:1640`). The sort has no tie-break for
equal file times (a batch on a share with 2 s timestamps); adding the name as second
key makes the order stable.

### What is solid (keep as is)
- One generation thread, joined before the next starts, plus `pipelineMutex()` around
  every use of the model cache (`SdPipeline.cpp:482-506`).
- Failures before the model load: source image, mask, model folder, control image.
- `JsonFileIO`: atomic write, `.bak`, `.corrupt`, a wrong value costs one field.
- `WorkQueue`: bounded workers, never blocks the owner, tolerates late results.
- `Subprocess`: job object on Windows, process group on POSIX, so an import leaves no
  orphan Python process.
- Member order used on purpose and commented (`App`, `StopOnDestroy`, `ControlPreviewWorker`).

---

## 2. Single responsibility

### S1 — `ImageGeneratorController` does eight jobs (high value, medium effort) — step 3 done
**2026-12-06, `8d2dd55`: step 3 (`GenerationJobBuilder`) is done**, before steps 1 and 2: `jobbuilder::build()`, headless, in `domain_tests` (seed, size, mask, LoRAs, hires mode). The compiled prompts, the output folder check and the upscaler question stay in the controller. Built without a GPU: no generation was run through it (`qa.md`). Steps 1, 2 and 4 are as the audit found them.
In one class, 1845 lines and about 45 member variables:

| Responsibility | Where | Natural owner |
|---|---|---|
| OS folder / file dialogs | `:35-129` | `platform/FileDialogs` (S2) |
| Thumbnail resize and loading | `:179-243`, `:1178-1194` | `gallery/ThumbnailLoader` |
| Model list from the registry | `:1482-1548` | `ModelListSync` |
| LoRA, upscaler, ControlNet, detector scans | `:1634-1706` | `AssetCatalogs` (one rescan, one result struct) |
| LLM load / park / reload / enhance | `:283-305`, `:825-863`, `:1582-1622`, `:1708-1739` | `EnhancerSession` |
| Building a job from the panel | `:402-611` | `GenerationJobBuilder` (headless, testable) |
| Starting and collecting the three kinds of run | `:613-818`, `:1741-1754` | `JobRunner` |
| CONTROLNET card state and preview | `:1038-1151` | `ControlCardPresenter` |
| Mask state, prompt token count, config writes | `:1763-1844` | small presenters |

Suggested order, each step a commit that changes no behaviour:

1. `JobRunner`: owns `generationThread_`, the progress reset and the error callbacks.
   `launchGeneration`, `launchUpscale` and `launchDetail` repeat the same three blocks
   (output folder check `:461-471` / `:625-633` / `:711-716`; progress reset; `onError`
   `:599-603` / `:671-675` / `:775-779`).
2. `EnhancerSession`: the six LLM fields and four code regions become one state
   machine (`Unloaded, Loading, Ready, Parked, Enhancing`) instead of the flags
   `llmParked_`, `enhanceAfterLoad_`, `llmLoadFuture.valid()`, `llm.enhancing`. This
   is where R1 goes away.
3. `GenerationJobBuilder`: a pure function from (panel state, config, catalogs) to
   `GenerationJob`. The seed rule, the hires mode normalisation and the size rule
   become unit-testable in `domain_tests`; today they need the window.
4. The catalogs and the model list.

After that `update()` reads as a list of calls, and `handleEvent()` as a dispatch.

### ~~S2 — OS dialogs live in two controllers (small effort)~~
**Fixed 2026-12-06: `53ad2e6`** (`src/platform/FileDialogs`; the calls block and are run through `DialogTask`, not a future). Compiled for Windows, not run there.
Folder browse, image browse and safetensors browse are three near-copies, each with a
Windows and a zenity branch, in `ImageGeneratorController.cpp:35-129` and
`MenuController.cpp:9-50`. One of them is ANSI with `MAX_PATH`
(`MenuController.cpp:17-31`), the others are wide with 4096. One module
`platform/FileDialogs.{hpp,cpp}` with `pickFolder / pickFile(filter)` returning a
future fixes R2 and R5 and removes `<windows.h>` from both controllers.

### ~~S3 — The executable folder is computed in four places (small effort)~~
**Fixed 2026-12-06: `53ad2e6`** (`platform::executableDir()`, asked once; `sd::resourceDir()` is a wrapper).
`main.cpp:24`, `SdLoader.cpp:44` (`sd::resourceDir`), `MenuController.cpp:54`,
`ImageGeneratorController.cpp:133`. Three use `GetModuleFileNameA` with `MAX_PATH`.
The controller computes it on every frame (P1). One `platform::executableDir()`,
computed once.

### S4 — `SettingsPanel::render()` is 870 lines (medium effort)
The panel is drawn card by card (PROMPT, SAMPLING, SIZE, hires, EDITING SOURCE,
CONTROLNET, seed, LoRA overlay, model list) in one function, with about 45 hit
rectangles as members (`SettingsPanel.hpp`, private section) that `handleClick()`
(245 lines) reads back. Each card as its own small widget (`render(rect) -> height`,
`handleEvent`) with its own rectangles gives files of 100 to 200 lines and lets a new
card be added without touching the others. `ResultPanel::render()` (414 lines) splits
the same way: image, progress overlay, action bar, gallery, info column.

### S5 — The panels are data, widget and message bus at once (medium, do with S4)
`SettingsPanel` and `ResultPanel` expose almost all their state as public fields, and
talk to the controller through `...Requested` booleans (about 15) that the controller
polls and resets. It works, but any code can write any field, and the controller
reaches deep into both (`view.settingsPanel.generationParams.initImagePath`). A plain
`SettingsState` struct owned by the controller and passed to the widget, plus one
`std::vector<UiAction>` (a `std::variant`) returned by `handleEvent`, would separate
the three roles. Also: `ResultPanel` holds the atomics of the running job; they belong
to the `JobRunner` of S1, the panel only needs a read-only view.

### S6 — Layering slips (small) — two of four fixed
**2026-12-06, `d461712`:** `applyRecord()` is `sd::applyRecord` in `sd/RecordParams.hpp`; `LoraEntry` is in `sd/LoraEntry.hpp` and the pipeline headers no longer include `AppConfig.hpp`. Left: `PresetApply.cpp` and the widget (goes with S5), and the rest of `SdUtils.hpp` (the timing part is out, B3).
- The controller includes `headless/HeadlessArgs.hpp` for `applyRecord()`
  (`ImageGeneratorController.cpp:6`, used at `:728`). A function shared by the window
  and the headless runs belongs in `gallery/` or `sd/`, not under `headless/`.
- `LoraEntry` is declared in `config/AppConfig.hpp`, so `sd/ModelManager.hpp` includes
  the app config for a pipeline type. It belongs with `GenerationParams`.
- `presets/PresetApply.cpp` includes `ui/widgets/SettingsPanel.hpp`: the only domain
  folder that depends on a widget. It would go away with the `SettingsState` of S5.
- `sd/SdUtils.hpp` mixes timing, fp16 conversion, the RNG and the latent-to-image
  conversion, and pulls the whole of OpenCV and ONNX Runtime into every file that
  wants `fmtMs` (see B3).

### S7 — `loadModels()` is about 400 lines with two parallel branches (medium)
`SdLoader.cpp`: the "no LoRA" and the "LoRA" branches each load the text encoder, the
UNet, the CPU UNet, the VAE decoder, the VAE encoder and the second text encoder. The
LoRA path already falls back to a plain load when nothing matches, so the first
branch is a special case of the second. The choice of execution provider is spread
over `#ifdef` blocks in five places of the file (options, `unetOpts` / `auxOpts`,
`auxSessionOptions()`, the log lines, the warm-up). A small `ExecutionPlan` value
(which options each session gets, whether to warm up, whether a CPU UNet is wanted)
computed once at the top would leave one `#ifdef` block. `ctx.dmlFailed` now means
"the GPU UNet failed" on any provider; the name misleads.

### S8 — `ModelManager` is a hash map of one element (small)
The cache is bounded to one resident model by design (`ModelManager.hpp`), yet it is an
`unordered_map` with an XXH64 hasher over a built string, and `get()` has code for the
case "more than one entry". A `std::optional<std::pair<ModelCacheKey, ModelInstance>>`
with `operator==` does the same in a third of the code and drops the vendored xxhash
from this file. Keep the key normalisation; it is the valuable part.

---

## 3. Performance and optimisation

Each step of a run is dominated by the UNet call (0.1 to 0.6 s), so nothing in the C++
around it matters much. The gains are in the UI thread and, maybe, in the two GPU
points at the end.

### ~~P1 — Disk access on every frame (small fix, real on a shared folder)~~
**Fixed 2026-12-06: `88aa95a`** (the registry path is resolved once; the two file times and the
`noModelLoaded()` question are asked once per second). A new import or ControlNet
shows up to a second later than before.
`update()` runs 60 times per second and each time:
- resolves `/proc/self/exe` (or `GetModuleFileNameA`) and stats `registry.json` (`:1485`);
- stats the ControlNet folder (`:1684`);
- tries the pipeline mutex (`sd::noModelLoaded()`, `:1760`).

The Windows build is tested from a shared folder, where a stat is a round trip.
Fix: check both times once per second (the GPU monitor already has that cadence),
and cache the registry path.

### P2 — Copies and strings built on every frame (small fix) — preset copy fixed
**2026-12-06, `88aa95a`:** the preset list is given to the menu bar only when it or the active
preset changes (`PresetManager::revision()`). Left as they are: the join of
`positiveText()` and the small strings of `updateControlNetCard()`; they are a few
hundred bytes per frame and a revision counter means changing the text widgets.
- `view.menuBar.setPresets(presetManager.getAllPresets(), ...)` (`:1807`) copies the
  whole preset list, prompts included, into the menu bar each frame
  (`MenuBar.cpp:13-16`). Pass it when it changes (`PresetManager` knows), or keep a
  pointer.
- `sp.positiveText()` joins the blocks into a new string each frame to compare it
  with the last one (`:1819`); a revision counter on the text areas avoids it.
- `updateControlNetCard()` builds `listKey`, a `ControlCard` copy and the preview key
  as strings each frame (`:1067`, `:1083`, `:1137`).

None of these is slow alone; together they are the reason an idle window is not idle.

### ~~P3 — The record of the shown image is read twice (small fix)~~
**Fixed 2026-12-06: `88aa95a`** (`recordOfShown()`: read once per selection, used by the Info
column, the Detail button, Detail and Reuse).
`selectGalleryImage()` reads the PNG text chunks (`:891`) and then calls
`refreshDetailAvailability()`, which reads them again (`:908`). `launchDetail()` and
`reuseImageSettings()` read them a third time. Keep the parsed record next to
`displayedImagePath`.

### P4 — Thumbnails are made from the full file at every start (medium, matters as the gallery grows)
Every image of the output folder is decoded at full size and reduced to 92 px
(`:224-236`) at each launch, and `refreshGallery()` rescans the folder after every
run. With a few hundred 1024 px images this is seconds of four busy cores; with
upscaled images, much more. Options, cheapest first: load only the thumbnails near
the visible part of the strip; keep a thumbnail cache on disk keyed by path and file
time. The resize itself (`resizeImage`, `:179-212`) goes pixel by pixel through
`getPixel` / `setPixel` and takes four samples for a reduction of 10x or more, which
aliases; OpenCV is already linked and `cv::resize(..., INTER_AREA)` is both faster and
cleaner.

### P5 — The window redraws at 60 fps when nothing moves (small to medium)
`App::run()` clears, lays out and draws everything each frame, including text
wrapping in `render()`. On a card that is already full during a run this costs little
VRAM but constant CPU. A simple rule: redraw on an event, on a progress change, or
at 10 fps otherwise.

### P6 — CFG as two UNet runs of batch 1 (to measure; not a free win)
`runUNetCFG()` runs the unconditional and the conditional pass one after the other
(`SdUNet.cpp`). One run of batch 2 is commonly 1.3 to 1.6 times faster per step on a
GPU with room. It needs a dynamic batch axis in the exports and more memory during
the step, and the card is already at its limit on SDXL (`backlog.md`, High). A fair
candidate for SD 1.5 only, to measure before any decision; it changes pixels slightly,
so the goldens would move.

### P7 — ControlNet corrections go GPU → CPU → GPU twice per step (to measure)
`runControlNet()` returns its outputs as CPU tensors that `OrtFeed` then feeds to the
UNet (`SdUNet.cpp`, `OrtFeed.hpp`). For SDXL that is about 13 tensors and tens of MB
per UNet run. `Ort::IoBinding` with outputs bound to the device would keep them on
the card. The gain is copies, not compute: likely a few percent of a step.

### P8 — Small things in the run (low)
- `encodePrompts()` builds a `ClipTokenizer` (parses `vocab.json` and `merges.txt`) on
  every run that encodes text (`SdPipeline.cpp:156`), and the controller keeps a second
  one for the token count. One shared instance.
- ~~`Subprocess::readLine()` reads one byte per system call.~~ (4 KB blocks, 2026-12-06,
  `340e53c`; the Windows branch was not compiled.)
- The denoising loop allocates five latent-sized vectors per step and logs four to
  five lines, each flushed twice (`std::endl` and `flush`). Negligible next to the
  UNet; not worth touching alone.

---

## 4. Build, tests and tooling

### ~~B1 — No automated run of the tests~~
**Done 2026-12-06 without a CI (decided: no git CI): `76ed97f`, `ctest` also runs the Python tests (`import_script_tests`) when the configure finds a Python with `onnx`.**
There is no CI configuration in the repository. `domain_tests` covers the headless
rules well, and `tests/scripts/` has three Python test files that `ctest` does not
know about. A minimal workflow (configure, build `domain_tests`, `ctest`, `python -m
unittest discover tests/scripts`) needs neither a GPU nor a model, and would have
caught a file added to `src/` but forgotten in the explicit `domain_tests` list.

### ~~B2 — `domain_tests` is one 4944-line file with a hand-kept source list~~
**Fixed 2026-12-06: `37c82c9` (the `domain` static library, the list exists once) and `ca8a7a6` (13 test files by area in `tests/domain/`).**
`CMakeLists.txt` lists 50 source files for the test target by hand, and the tests are
one file with its own runner. Two changes that pay off together: a static library
`domain` (everything with no SFML / ONNX Runtime dependency) linked by both the app
and the tests, so the list exists once; and the test file split per area
(`tests/prompt_tests.cpp`, `tests/gallery_tests.cpp`, ...), so a change recompiles one
of them.

### ~~B3 — Compile time~~
**Fixed 2026-12-06: `d461712`** (`sd/SdTiming.hpp`; OpenCV by module everywhere; `SdLoader.cpp` compiles in 5.3 s instead of 7.5 s).
`sd/SdUtils.hpp` includes `<opencv2/opencv.hpp>` (the umbrella header) and
`onnxruntime_cxx_api.h`, and is included across `src/sd/`. Narrow includes
(`opencv2/core.hpp`, `imgproc.hpp`, `imgcodecs.hpp`) and moving `fmtMs` / `Clock` to
their own header cut a rebuild noticeably. The `domain` library of B2 helps the same
way: the test target stops recompiling 50 files the app already compiled.

### ~~B4 — `.clang-tidy` cannot be used as written~~
**Fixed 2026-12-06: `9f9169e` (a profile the code passes, `scripts/lint.sh`, the findings fixed). Not run in a CI: by hand.**
It enables `hicpp-*`, `cppcoreguidelines-*`, `readability-*` and more with
`WarningsAsErrors: '*'`; the build docs say it is "intentionally" not run globally
(`docs/00_overview/build_system.md:126`). A profile nobody can pass protects nothing.
Suggestion: a short list that the code passes today (`bugprone-*`,
`performance-*`, `modernize-use-override`, `misc-unused-*`), run in CI, and grown
from there.

### B5 — Warnings are on, ~~sanitizers are not available as an option~~
**Done 2026-12-06: `ENABLE_SANITIZERS` (`88cb128`), the tests are clean under it. `-Werror` in CI: not done (no CI).**
`-Wall -Wextra -Wpedantic` is set. An `ENABLE_SANITIZERS` option for the `domain_tests`
target (address + undefined) costs five lines and would check the parsers
(safetensors header, ONNX protobuf wire, PNG chunks), which read untrusted files, on
every test run. `-Werror` in CI only.

### ~~B6 — Paths of one machine in `CMakeLists.txt`~~
**Fixed 2026-12-06: `393cdcf` (defaults under `$HOME/libs`, a clear error, `CMakePresets.json` with cpu / cuda / asan; the Windows cross-build keeps its script).**
The default `ONNXRUNTIME_ROOT` and `ORT_GENAI_ROOT` are under `/home/guillaume/libs/`.
Harmless on this machine; a clear `FATAL_ERROR` asking for `-DONNXRUNTIME_ROOT=` is
kinder to any other one. A `CMakePresets.json` (cpu, cuda, windows cross) would also
replace the three command lines of `CLAUDE.md`.

---

## 5. Free things

Each of these is small, local and changes no behaviour (except where noted).

- ~~**Dead config field.**~~ (removed 2026-12-06; a `loras` list in an old `config.json` is read past) `ModelDefaults::loras` is read from and written to
  `config.json` (`AppConfig.cpp:48-62`, `:128-137`) and logged, but nothing uses it.
  Remove it, or wire it to the LoRA list.
- ~~**Leftover debug lines.**~~ (removed 2026-12-06) `latentToImage()` logs "starting pixel loop", "pixel loop
  done, calling cvtColor", "cvtColor done, returning" on every image
  (`SdUtils.hpp`). Five lines per image that say nothing now.
- ~~**No warning level.**~~ (`Logger::warn` added 2026-12-06, the call sites moved to it) `Logger` has `info` and `error`; about a dozen call sites
  write `Logger::info("[WARN] ...")`. A `Logger::warn` makes the log searchable by
  level and costs ten lines.
- ~~**Magic indices.**~~ (2026-12-06, `d461712`: each button carries the asker's answer value) The answer of the choice dialog is handled as `chosen == 0`,
  `== 1` with a comment (`ImageGeneratorController.cpp:1209-1216`). A callback or an
  enum per button removes the coupling to the button order at `:455`.
- **`runPipeline()` takes ten positional arguments**, four of them raw pointers
  (`SdPipeline.cpp:849-858`). `RunHooks` already exists and `runPipelineOnImage()`
  takes it; the public function could take it too.
- ~~**`getSelectedModelDir()` + `currentModel()`.**~~ (2026-12-06, `d461712`) `launchGeneration()` gets the folder
  from one and the entry from the other, with a comment explaining why the pointer is
  not null (`:415`, `:504-505`). Take the entry once.
- **`using namespace Helpers;`** at file scope in eight UI files. Harmless in a `.cpp`,
  but a qualified call or a short alias reads better in files of this size.
- **Rounding in `latentToImage()`.** The float to 8-bit conversion truncates
  (`static_cast<uint8_t>(val)`) where rounding is the usual rule; the image is darker
  by half a level on average. Not free: every golden changes. Noted so that it is a
  decision and not an accident.
- **No version field in `config.json` / `presets.json`.** (2026-12-06, `d461712`: `config.json` has `"version": 1`. `presets.json` does not: the file is an array, a version means making it an object, and an older build, such as the rollback archive, would then read no preset. To decide.) The lenient readers make a
  version unnecessary today. The day a field changes meaning, a `"version": 1` already
  present in old files is what makes a migration possible.
- ~~**`scripts/AUDIT.md`**~~ (2026-12-06, `d461712`: a note at its top says it is not current; neither refreshed nor deleted) is dated 2026-07-07 and describes the scripts before the
  ControlNet and detector work; either refresh it or delete it, so that it does not
  read as current.

---

## 6. Scalability: what will hurt first

In the order they would be felt as the app and its use grow:

1. **Adding a feature to the generate screen.** Each one so far (ControlNet card,
   mask, upscale, detail) added fields to both panels, a block to `update()`, a branch
   to `handleEvent()` and a `launch...()` near-copy. S1 and S4 are what keep the next
   one (GIF, captions in `roadmap.md`) from adding another 300 lines to the same files.
2. **A large output folder.** Full rescan and full-size decode per image (P4), a
   texture per image kept for the whole session, and a flat list. Fine at hundreds,
   slow at thousands.
3. **A third model family.** `ModelType` is a two-value enum tested with
   `== ModelType::SDXL ? ... : ...` in many places (controller, panel, loader, record),
   and `controlWantedId_[2]` is indexed by it. A small `ModelFamily` description
   (sizes, text encoders, memory estimate, id string) looked up by type would turn
   most of those tests into data.
4. **More kinds of job.** Generation, upscale and detail each have their own job
   struct, service method and launch function, and share one progress struct with
   fields that mean different things per job (`stepTotal`, `imageTotal`). A common
   `Job` interface (`run(hooks) -> outcome`) fits the `JobRunner` of S1.
5. **More than one job at a time** is not a goal on a 12 GB card, and the design
   (one thread, one resident model, one mutex) states that clearly. Nothing to do.

---

## Effort and risk at a glance

| Item | Effort | Risk | Checked by |
|---|---|---|---|
| R1, R2, R5 + S2, S3 (dialogs, exe path) | half a day | low | window, Linux and Windows |
| R4 (write through a temporary file) | 1 hour | low | golden harness (same pixels) |
| P1, P2, P3 (per-frame work) | half a day | low | window |
| R3, P4 (image and thumbnail loading) | 1 day | low | window, large folder |
| S1 (controller split, 4 steps) | 2 to 3 days | medium | `domain_tests` for the builder, a QA round |
| S4, S5 (panels) | 3 to 4 days | medium | a QA round on every card |
| S7, S8 (loader, model cache) | 1 day | medium | golden harness, CPU and CUDA, Windows |
| B1, B2, B4, B5 (CI, test layout, lint, sanitizers) | 1 day | low | itself |
| Free things | 2 hours | none (rounding excepted) | `ctest` |
| P6, P7 (GPU candidates) | measure first | changes pixels | golden harness, several sessions |

---

# Second pass — import pipeline and file parsers (2026-12-05)

Same method: read only, nothing run. Files read in full: `ModelImporter.cpp`,
`ImportPlan.{hpp,cpp}`, `ImportedModelRegistry.cpp`, `PythonEnvManager.cpp`,
`Subprocess.cpp`, `SafetensorsInspector.cpp`, `SdSafetensors.hpp`, `ProtoWire.hpp`,
`OnnxParser.cpp`, the PNG text reader of `ImageMetadata.cpp`, the import part of
`MenuController.cpp`. Read in part: `OnnxTextLength.cpp`, `LoraInjector.cpp`,
`LoraParser.cpp`. Not read: `OnnxControlInputs.cpp`, `OnnxIndex.cpp`, the JSON
readers of the detector / ControlNet / upscaler folders, the Python side of the import.

## Summary of the second pass

Both areas are better than the first pass's average. The import rules are a headless
module with a decision table in its header, a model is never written over (staging
folder, then a swap that puts the old one back on failure), and every deletion has
its guards written next to it. The parsers check lengths and offsets against the real
file size before they allocate or copy; I found no out-of-bounds read.

What is left is at the edges: two instances of the app, a crash at the wrong moment,
a registry file that cannot be read, and a large file in the wrong folder.

| # | Finding | Severity |
|---|---|---|
| ~~I1~~ | ~~A second instance deletes the staging folder of an import running in the first~~ | fixed |
| ~~I2~~ | ~~An unreadable `registry.json` is replaced by the next import; the models stay on disk, unregistered~~ | fixed |
| ~~I3~~ | ~~A complete model that is not registered can only come back through a full re-export~~ | fixed |
| F1 | ~~A checkpoint in the LoRA folder is listed~~, and ticking it reads it whole into memory | list half fixed |
| ~~I4~~ | ~~`<id>.old` is kept after an interrupted swap, but nothing ever puts it back or removes it~~ | fixed |
| I5 | Cancel during the export returns before the Python process has ended | low |
| ~~I6~~ | ~~Startup deletes every `*.staging` folder of a folder the user chose~~ | fixed |
| I7 | Indirect Python packages are not pinned | low |
| ~~F2 to F4~~ | ~~Smaller parser points~~ | fixed |

## 7. Import pipeline

### ~~I1 — Two instances of the app and one import (medium)~~
**Fixed 2026-12-06: `add()` reads the file again before it writes; `5edbe1d`: only the instance that holds the log cleans up at start. Two instances started from two working folders both count as first. Not tried with two instances (`qa.md`).**
A second instance is a supported case: the logger gives it its own file. But
`MenuController`'s constructor removes every `<id>.staging` folder at start
(`MenuController.cpp:90-93`), with no check that another instance is exporting into
one. On Linux the files of the running export are unlinked under it; on Windows the
open ones resist and the rest go. Each instance also keeps its own copy of the
registry in memory, loaded once (`:85`), and `add()` saves that copy
(`ImportedModelRegistry.cpp:33-57`): a model imported in instance A disappears from
`registry.json` when instance B registers one.
Fix: `add()` reads the file again before it writes (load, change, save); the cleanup
at start runs only for the instance that holds the log claim (`Logger` already knows
which one is first), or skips a staging folder whose `export.log` changed in the last
minutes.

### ~~I2 — A registry that cannot be read is written over (medium, small fix)~~
**Fixed 2026-12-06: `79898b5` (kept as `registry.json.corrupt`, one error line in the log). Not done: an error the user sees in the window. `1750f5a` also rebuilds the list from the folders at start.**
`ImportedModelRegistry::load()` logs and returns an empty list when the file does not
parse or has no `models` array (`ImportedModelRegistry.cpp:158-162`, `:193-196`). The
app then shows no model, and the next successful import saves a registry with that
one model. `atomicWrite` keeps a `.bak`, so the broken original survives one save,
then it is gone. `AppConfig::load` and `PresetManager::load` both call
`JsonFileIO::preserveCorrupt` in this case; the registry is the one JSON file that
does not, and it is the one whose loss costs the most (see I3).
Fix: the same `preserveCorrupt` call, and an error the user sees, not only a log line.

### ~~I3 — No way back for a complete model that is not registered (medium)~~
**Fixed 2026-12-06: `1750f5a` (`Mode::AlreadyExported`, and the registry rebuilt from the folders when it is unreadable or absent). "Finished" is the `capabilities` block of `model.json`, not the file alone: it is written before the inference check. Not seen in the window (`qa.md`).**
Registration is a separate step, done by the UI thread when it sees `State::Done`
while the dialog is drawn (`MenuController.cpp:142-170`). The export can therefore be
complete on disk and never registered: the app closed or crashed in that frame, a
registry write that failed (`:166-169`, logged only), or the registry lost as in I2.
Discovery is registry-only by design, so such a folder is invisible. Importing the
same file again finds the folder, the matching fingerprint and `model.json`, and
plans a `Reimport`: a full export into a staging folder, many minutes for a model
that is already there and valid.
Fix: one more row in the table of `planImport()`: same fingerprint, `model.json`
present, id not in `registeredIds` → `AlreadyExported`, which registers the folder and
ends. A "rebuild the registry from the folders" action for I2 falls out of the same
function. Both are headless and fit `domain_tests`.

### ~~I4 — `<id>.old` after an interrupted swap (low)~~
**Fixed 2026-12-06: `528e663` (`recoverReplaced()` at start; the dialog says where the model is when it could not be put back, a branch with no test).**
`swapStaged()` renames the model to `<id>.old`, renames the staging folder in, then
deletes `<id>.old` (`ImportPlan.cpp:144-159`). The header says `<id>.old` is left
alone at app start because "it can hold the only copy of a model". That is true if
the process dies between the two renames, but then:
- the next start deletes the staging folder (the new export);
- `<id>` does not exist, so the registry lists the model as missing;
- importing the file again plans `Fresh`, exports from zero and never looks at
  `<id>.old`, which stays on disk for good.

So the only copy is preserved but never used. Also, when the second rename fails and
the rename back fails too (`:151-153`, error code ignored), the status still says
"The model is unchanged".
Fix: at start, before the staging cleanup: `<id>.old` without `<id>` → rename it
back; `<id>.old` next to `<id>` → delete it. In the catch, say so when the old model
could not be put back, and name the folder that holds it.

### ~~I5 — Cancel during the export does not wait for the process (low, small fix)~~
**Fixed 2026-12-06: `34e965d`. Tested on Linux with a stand-in process; a real import cancelled on Windows is owed (`qa.md`).**
In the export loop a cancel does `sub->kill(); endRun(Cancelled); return;`
(`ModelImporter.cpp:385-389`) without `wait()` and without clearing
`activeSubprocess_`. The state says Cancelled while Python may still be writing for a
moment; an import of the same file started at once would plan a `Resume` on a folder
that is still changing. On Linux the child stays a zombie until the next import or
the end of the app, and `kill()` is SIGTERM only (the SIGKILL is in the destructor,
which does not run because the pointer is still held).
`runToCompletion()` (`Subprocess.cpp`, end of file) already does this correctly: kill,
leave the loop, wait, unregister. The export loop is a second copy of it with the
protocol lines added; calling `runToCompletion()` with an `onLine` callback removes
the copy and the problem.

### ~~I6 — Deletion by suffix in a folder the user chose (low, small fix)~~
**Fixed 2026-12-06: `08e1572` (staging cleanup), `528e663` (the same test for `<id>.old`, at start and in `swapStaged()`).**
`removeStagingDirs(config_.controlnetDir)` deletes every directory whose name ends in
`.staging` in the ControlNet folder (`ImportPlan.cpp:161-177`). That folder is a
setting; pointed at a folder shared with another tool, anything named `*.staging`
there goes. `writeFingerprint()` puts `import_source.json` in every staging folder
before the export starts (`ModelImporter.cpp:342`): requiring that file before
deleting costs one line and makes the cleanup touch only what this app made. The same
test fits the `remove_all(<id>.old)` at the start of `swapStaged()`.

### I7 — The Python environment is pinned at the top level only (low) — version bound fixed
**Partly fixed 2026-12-06 (`0c73dd9`): 3.10 to 3.12 on Linux too. Still open: the full lock of the packages.**
`requirements_import.txt` pins twelve packages exactly, for a stated reason: a newer
torch or onnx gave a different image for the same seed. The packages they pull in
(numpy, protobuf, tokenizers, huggingface_hub, sympy, ...) are not pinned, so two
venvs built a month apart can still differ, and nothing checks what was downloaded.
Fix: a full lock (`pip freeze` of the validated venv, used as a constraints file),
with hashes if the supply chain matters. Related: on Linux any Python from 3.10 up is
accepted, on Windows 3.10 to 3.12 (`PythonEnvManager.cpp`, `isSupportedPython`); the
comment in the requirements file says 3.13 lacks wheels, so the upper bound belongs
on both.

### Smaller points
- **Fingerprint = size + time in seconds.** Checkpoints of one family and precision
  very often have the same size to the byte, so the file time is the only thing that
  separates two of them with the same name. Fine for downloads; two files restored
  from one archive with the same time would be taken for one model. The time is
  counted on the filesystem clock, whose zero differs between the Windows and the
  Linux build: a models folder used by both would never match. A hash of the header
  (the first few MB, already read by the inspector) would settle both.
- ~~**Ids and Windows names.**~~ (fixed 2026-12-06, `0c73dd9`: `model_` prefix, 80 characters) `sanitizeId()` keeps letters, digits and `-`. A file
  named `con.safetensors` or `aux.safetensors` gives a folder name Windows refuses,
  and a long stem can push `text_encoder_2.onnx.data` past 260 characters. A prefix
  for reserved names and a cap on the length (with the `_2` rule for collisions)
  covers both.
- ~~**`utcNow()` uses `std::gmtime`**~~ (fixed 2026-12-06, `0c73dd9`) (`ImportedModelRegistry.cpp:18`), which returns a
  shared static buffer. Only the UI thread calls it today. `gmtime_r` / `gmtime_s`,
  as `Logger` does for local time.
- ~~**`ModelImporter` uses `std::thread`**~~ (`std::jthread`, 2026-12-06, `340e53c`) with a join in `reset()` and in the
  destructor. Correct today because every `start()` is preceded by `reset()`
  (`MenuController.cpp:201`); a `std::jthread` would make `start()` safe by itself.

### What is solid (keep as is)
- The decision table of `planImport()` and its tests; "never an empty id"; the
  repeated `model.json` check right before `remove_all` (`ModelImporter.cpp:303-309`).
- Staging for every re-import and every ControlNet, with the swap under
  `withLoadedModelsReleased` so no file of the old model is open.
- The registry keeps entries it cannot resolve and writes them back untouched.
- `PythonEnvManager`: the sentinel carries a hash of the requirements file, a broken
  venv is detected by running its Python, the Store alias is skipped.
- The script's `ERROR:` line, or its last line, is what the dialog shows on failure.

## 8. Parsers of files from outside

### F1 — A large file in the LoRA folder is read whole into memory (medium) — list half fixed
**Partly fixed 2026-12-06: `657edae` (the list leaves out checkpoints, VAEs, ControlNets and files over 2 GB). Still open: the filter on the tensor name in `loadSafetensors()` (and with it the three full reads per model load), and the headless `--lora` flag, which has no size check; both need a golden run with a LoRA.**
Two things combine:
- The LoRA list shows every `.safetensors` of the folder. The inspector knows a
  checkpoint, a ControlNet or a VAE when it sees one, but those get
  `kLoraFamilyUnknown` (`ImageGeneratorController.cpp:1651-1658`), and "unknown" is
  always shown (`SettingsPanel.hpp`, `loraShown`).
- `loadSafetensors()` reads every float tensor of the file and converts it to float32
  (`SdSafetensors.hpp:89-163`), and the injector calls it on the ticked file with no
  size test (`LoraInjector.cpp:173`).

A 6.5 GB SDXL checkpoint dropped there and ticked becomes about 13 GB of float32 on a
19 GiB machine, once per component, before the code finds that it holds no LoRA
layer. This is the kind of load that has frozen the box before.
Fix, in order of value: list only files the inspector calls a LoRA or cannot classify
*and* that are under a size limit (the largest real LoRAs are under 2 GB); give
`loadSafetensors()` a filter on the tensor name so only LoRA keys are read. The second
also removes the three full reads of the same LoRA file per model load (text encoder,
UNet, second text encoder each parse it again).

### ~~F2 — The inspector searches the header as text (low)~~
**Fixed 2026-12-06: the header is parsed and the rules read the tensors. Same label, dtype and tensor count as before on 61 real files.**
`SafetensorsInspector` does not parse the JSON; it looks for substrings
(`SafetensorsInspector.cpp:103-170`). The tests that decide the type use needles with
their quotes (`"model.diffusion_model.input_blocks.0.0.weight"`), which a text inside
`__metadata__` cannot imitate because its quotes are escaped. The ones without quotes
can be fooled by metadata: the architecture test (`conditioner.embedders.1.`), the
LoRA count (`lora_up.weight`, five or more) and the dtype count (`"F16"`). Training
tools write long metadata, sometimes with key lists in it. The effect is a wrong
label, not a crash. Parsing the header with nlohmann (it is already bounded) and
reading keys, shapes and dtypes from the object makes every rule exact; the
`textWidth()` string walk goes away.

### ~~F3 — Two limits for the same header (low)~~
**Fixed 2026-12-06: `32a3295` (one constant, 64 MB, `src/sd/SafetensorsLimits.hpp`).**
The inspector accepts a header up to 256 MB (`SafetensorsInspector.hpp:29`), the
loader up to 100 MB (`SdSafetensors.hpp:96`). Real headers are well under 2 MB; a
JSON parse of 100 MB would take gigabytes. One shared constant of a few tens of MB.

### ~~F4 — Small points in the loaders (low)~~
**Fixed 2026-12-06: `340e53c`** (the five points; the name collision is logged, the last name still wins).
- `loadSafetensors()` reads each tensor into a byte buffer and then copies or
  converts it: for float32 the copy is not needed (read straight into `t.data`).
- A wrong JSON type in a tensor entry (`dtype` not a string) leaves through
  nlohmann's own exception: caught by the callers, but the message does not name the
  file as the other errors do.
- `parseExternalIndex()` does not test the result of its `read` (`OnnxParser.cpp:99`);
  a short read gives a parse error further on, so the outcome is right and only the
  message is vague.
- Initializer names are normalised by turning `.` and `/` into `_`
  (`OnnxParser.cpp:196-198`); two names that differ only by those characters would
  share one entry, the last one winning, with no log line.
- `OnnxParser.cpp` has its own `readVarint` / skip code and `ProtoWire.hpp` has
  another: two readers of the same wire format. The newer header could serve both.

### What is solid (keep as is)
- `loadSafetensors()`: header length against the file size, offsets against the data
  size, the shape against the byte count with an overflow guard, before any
  allocation.
- `readExternalTensor()`: refuses a location with a folder in it or an absolute path,
  and checks offset and length against the real file.
- `ProtoWire`: every field is bounded by its container; the graph edits return
  "not edited" on any malformed input and the loader then opens the file as it is.
- The PNG text reader: chunk by chunk without reading the picture, a cap on the text
  size, the CRC checked before the text is trusted, a file that is not a PNG is
  simply "no data".

## Effort for the second pass

| Item | Effort | Risk | Checked by |
|---|---|---|---|
| ~~I2, I6, F3 (preserve the registry, fingerprint test before delete, one limit)~~ | done | | `domain_tests` |
| ~~I3 + registry rebuild (`AlreadyExported`)~~ | done | | `domain_tests`; the import in the window is owed (`qa.md`) |
| ~~I4 (`.old` put back at start)~~ | done | | `domain_tests` |
| I5 (export loop through `runToCompletion`) | 2 hours | low | an import and a cancel, Linux and Windows |
| I1 (two instances) | half a day | low | two instances by hand |
| F1 (~~LoRA list filter~~, name filter in the loader) | list filter done; the rest 2 hours | low | golden harness with a LoRA |
| ~~F2 (inspector on parsed JSON)~~ | done | | the inspector's tests, 61 real files |
| I7 (full lock of the venv) | 1 hour + a re-validation of the exports | medium | export validation, Windows |
