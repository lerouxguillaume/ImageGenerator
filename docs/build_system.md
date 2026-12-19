# Build System

ImageGenerator uses CMake as its primary build system with optional GPU backends.

## Path variables

- `ONNXRUNTIME_ROOT` — ONNX Runtime root. On Linux the default is
  `$HOME/libs/onnxruntime/onnxruntime-linux-x64-1.32.0` (`...-x64-gpu_cuda13-1.32.0`
  with `USE_CUDA=ON`: since 1.27 the CUDA package carries the CUDA line in its name,
  `gpu_cuda12` or `gpu_cuda13`); give `-DONNXRUNTIME_ROOT=` for another
  place. A folder without `include/` stops the configure with a message that says so.
  The Linux and Windows builds use 1.32.0 (`ONNX_VERSION` in
  `scripts/build-windows.sh`).
- The CUDA line is 13 since 2026-12-08 (`ONNX_CUDA` in `scripts/build-windows.sh`, the
  default root in `CMakeLists.txt`): the machine that runs the app needs the CUDA
  Toolkit 13 and cuDNN 9 for CUDA 13. On the dev box: CUDA 13.5.1 and cuDNN 9.29, where
  both models give the same bytes as the `gpu_cuda12` package gave on CUDA 12.9
  (docs/golden_harness.md). The `gpu_cuda12` package of 1.32.0 needs a CUDA 12
  runtime newer than 12.4 (its documentation says 12.8): on 12.4 its provider does not
  load on Windows (error 127, four `cudaLibrary*` functions missing in
  `cudart64_12.dll`) and the app runs on the CPU (QA pass 24). Seen on Windows in QA
  pass 25 (CUDA 13.5, cuDNN 9.29): all sessions on CUDA, the steps as fast as on
  1.24.4, the models loaded about twice as fast. The cuDNN for CUDA 12 and the one
  for CUDA 13 have the same file names (`cudnn64_9.dll`, …): with only a cuDNN for
  CUDA 12.9 on `PATH` the CUDA 13 provider loaded it without an error and gave
  slightly different images (the same pass), so `PATH` must lead to the cuDNN for
  CUDA 13 only. The LLM library is another matter (`GENAI_VERSION` in
  `scripts/build-windows.sh`, Windows only: the Linux builds have no LLM). It is 0.20.0
  since 2026-12-08; the app's code compiled against it unchanged, and QA pass 26 saw
  Enhance work with it on Windows. Its `onnxruntime-genai-cuda.dll` imports no CUDA library by
  name any more (read from the file), where the 0.12.0 one imported `cudart64_12.dll`;
  that DLL is loaded only for a model whose `genai_config.json` names the CUDA
  provider. The model in use has none (`"provider_options": []`): it runs on the CPU
  and loads nothing of CUDA (QA pass 25, on 0.12.0). A model set up for CUDA
  (`llama32-onnx`) was first run on 0.20.0 in QA pass 35b: it loads and answers, and
  the process crashed at its close until the app called the library's `OgaShutdown()`
  before it ends (`OrtLlmEnhancer::shutdownLibrary`).
- `ORT_GENAI_ROOT` — ONNX Runtime GenAI root (`$HOME/libs/ort-genai` on Linux); only
  consulted when `USE_GENAI=ON`, and checked the same way.
- OpenCV: the system's package on Linux (4.6.0 on the dev box), of which only core,
  imgproc and imgcodecs are linked (asked for whole, its highgui loads Qt 5 beside the
  window's Qt 6); on Windows it is
  compiled from source by `scripts/build-windows.sh` and linked into the exe (core,
  imgproc, imgcodecs; `OPENCV_VERSION`, 4.14.0 since 2026-12-08, 4.10.0 before). Its
  own PNG library went from 1.6.43 to 1.6.57 with that change; QA pass 26 made 22
  images again on Windows and each was the same file as with 4.10.0.
- Qt 6.12.1, fetched by `scripts/fetch_qt.sh` into `~/libs/qt/6.12.1/`: `gcc_64/` (the
  Linux kit, and the host tools the Windows cross-build runs) and `mingw_64/` (the
  Windows kit, built with MinGW GCC 15.1, `msvcrt`). The two are always the same
  version. Base packages only (Base, Declarative, SVG, Tools). Qt is used under the LGPL
  v3, linked as DLLs. **Never use a GPL-only module**, which would make the whole app
  GPL: Qt Canvas Painter, Qt Graphs, Qt Quick 3D (and its Physics), Qt Quick Timeline,
  Qt Lottie Animation, Qt Virtual Keyboard, Qt HTTP Server, Qt Network Authorization,
  Qt Qml Compiler, Qt CoAP, Qt MQTT, Qt GRPC, Qt Wayland Compositor; Qt Charts and Qt
  Data Visualization too (the list is from a page that may be older than 6.12: read it
  again before adding a module). The `window` library
  links Core, Gui, Qml and Quick: of the Linux kit (`QT_KIT` for another place), and
  of the Windows kit in the cross-build, which is configured through Qt's own toolchain
  file loading ours, with the Linux kit as `QT_HOST_PATH`. After that build
  `tools/deploy_qt_windows.py` puts beside the exe what the window runs with (`qml/`,
  `plugins/`, the DLLs these and the exe import, each followed to the end):
  `windeployqt` is a Windows program. On Windows the exe no longer carries the C++
  runtime (`-static-libstdc++` until Qt): Qt's DLLs load `libstdc++-6.dll`, and one
  program must not run two; the three runtime DLLs of the build folder are stripped of
  Ubuntu's debug information (30 MB to 5 for `libstdc++-6.dll`).
- The JSON library (nlohmann/json): the system's package on Linux (3.11.3 on the dev
  box); on Windows the single header the script downloads (`JSON_VERSION`, 3.12.0).

## ONNX Runtime's telemetry: switched off

The official builds of ONNX Runtime send usage data to Microsoft by default since 1.31
(the package's own `Privacy.md`: a telemetry client with its own HTTP code, the address
`mobile.events.data.microsoft.com`, a device identifier kept between runs). The 1.24.4
library for Linux has none of it. `main()` sets `ORT_DISABLE_TELEMETRY=1` as its first
statement (`disableOrtTelemetry` in `src/main.cpp`), before anything of the runtime is
used; that file says the uploader, the events and the identifier are then not created
for the life of the process. On Windows the variable is written both to the process and
to the C runtime's copy. The Windows package is not the same: its `onnxruntime.dll`
(`onnxruntime-win-x64-gpu_cuda12-1.32.0`, and the `gpu_cuda13` one read the same way) has none of that client (no such address, no
name of the variable, no import of a network library; read from the file, 2026-12-08)
and keeps the Windows trace provider the 1.24.4 one already had, which Windows itself
collects or not. Not checked: that no connection is opened (to see once on each system
by watching the process, `qa.md`; QA pass 25 saw none on Windows, headless and in the
window), and what the Python `onnxruntime` of the import environment does (1.25.1,
before that change).

The LLM library has the same kind of client since its 0.15.0, on Windows too: the
0.20.0 `onnxruntime-genai.dll` imports `WINHTTP.dll` and holds the address
`mobile.events.data.microsoft.com/OneCollector/1.0` (read from the file; the 0.12.0
one has neither). Its switch is the same variable, read before the library starts
(the project's pull request 2293: a full opt-out for the life of the process, no
uploader, no event, no identifier kept), so the statement in `main()` covers it. QA
pass 26 watched the app on Windows from its start to its end, the LLM loaded and
writing, a minute idle: no connection, and no file kept.

## ONNX Runtime's failures are read by their words

The runtime has no error code for a full card, so the app knows an out-of-memory
error, a cancel, a static VAE encoder and "the GPU libraries could not start" by words
of the message, in one place (`sd::classifyOrtFailure`, `src/sd/core/OrtFailure`). A
runtime that rewords one turns an out-of-memory error into a raw one and stops giving
the model back after it. At each upgrade of ONNX Runtime: make each failure once on
the card, read its line in the log ("ONNX Runtime failure during inference (kind,
code N): ..."), and put the new wording in the function and in its test
(`testOrtFailure`).

## Errors

One type says a failure the user is told about: `failure::Failure`
(`src/failure/Failure.hpp`), its kind, the user's text and a detail for the log. The
rule of each layer:

- a headless rule returns `failure::Result<T>` for what a user can cause (a file, a
  setting, a record), and throws only for a broken invariant;
- the code that runs models throws; what it can say in the app's words it throws as a
  `failure::Error`, which carries a `Failure` (an ONNX Runtime failure that
  `sd::classifyOrtFailure` names, a file or a setting of the user's that cannot be
  used). A mistake of the calling code is a `std::logic_error`; what a model or a
  library does wrong stays a `std::runtime_error`;
- the edge of a job or of a command turns what was thrown into a `Failure` with
  `failure::of` (`jobs::runJob`, `jobs::Runner`, `jobs::Task`,
  `headless::reportFailure`): the banner and the terminal get the user's text, the log
  the same with the detail;
- a command line that cannot be run as typed is a `headless::BadCommandLine`, thrown
  while the flags are read and said once with the help's hint. It is not
  `std::invalid_argument`, which the standard library and other code throw too;
- an exception is not caught and only logged unless the line says why;
- a run that succeeded and still has something to tell the user (an image saved
  without its generation data) adds it to a `failure::Notes`
  (`src/failure/Notes.hpp`): the job ends as done and the banner shows the notes, a
  command prints them as `note:` lines and exits 0.

The user's text of a full card depends on what was running (`sd::OrtDuring`): a
generation's speaks of the hires scale and the image count, which an upscale and a
detail do not have. The detectors (pose, depth) run on the CPU and have no such text:
their ONNX Runtime failure is shown with the runtime's words.

## Presets

`CMakePresets.json` holds the Linux configurations, so that the folder and the flags
are not typed each time:

```bash
cmake --preset cpu   && cmake --build --preset cpu  && ctest --preset cpu    # build/
cmake --preset cuda  && cmake --build --preset cuda                          # build-cuda/
cmake --preset asan  && cmake --build --preset asan && ctest --preset asan   # build-asan/, domain_tests only
cmake --preset tsan  && cmake --build --preset tsan && ctest --preset tsan   # build-tsan/, domain_tests only
```

Each names `cmake/toolchain-gcc16.cmake`, the compiler of the Linux builds ("The
compilers", below). A folder configured by hand needs it too
(`-DCMAKE_TOOLCHAIN_FILE=cmake/toolchain-gcc16.cmake`): the configure refuses a GCC
older than 16. The Windows cross-build has no preset: `scripts/build-windows.sh`
fetches its libraries and gives their paths.

## The compilers: GCC 16.2 on both sides

Qt 6.12's Windows libraries are built with MinGW GCC 15.1 (read from `Qt6Core.dll` and
`qconfig.pri` of the kit; Qt's package listing says 13.1.0 for most of 6.12.0 and is
wrong). Their DLLs need a C++ runtime at least that new: with Ubuntu 24.04's MinGW 13.2,
`Qt6Core.dll` and the Windows platform plugin import a function the runtime does not
have. A compiler newer than Qt's is the direction that works.

- No Ubuntu or Debian release packages MinGW 15 (24.04 and 26.04 have 13.2; 26.10 and
  Debian's next have 16.2). The box has **Ubuntu 26.10's packages, installed on 24.04**
  (2026-12-12; fetched with `apt-get download` in an `ubuntu:26.10` container, then
  `sudo apt-get install ./*.deb` on the box; the files were not kept): the four
  `*-mingw-w64-*` compiler packages at `16.2.0-3ubuntu1+29ubuntu3`, and
  `mingw-w64-x86-64-dev` and `mingw-w64-common` at `13.0.0-2ubuntu1`. Everything they
  depend on is in 24.04 at a new enough version. The linker stays 24.04's
  (`binutils-mingw-w64-x86-64` 2.41: 26.10's asks the system's binutils to move).
  24.04 no longer updates these six; a newer one is installed the same way. To go
  back, `apt-get install --allow-downgrades` with 24.04's versions
  (`13.2.0-6ubuntu1+26.1`, `11.0.1-3build1`).
- Same build as before: POSIX threads, `msvcrt` (as Qt's kit; a `ucrt` MinGW, such as
  xPack's 15.2, must not be mixed with it). Every function the 161 DLLs of the Qt
  6.12.0 kit import from `libstdc++-6.dll`, `libgcc_s_seh-1.dll` and
  `libwinpthread-1.dll` is in 16.2's.
- `scripts/build-windows.sh` refuses a MinGW older than 15.
- OpenCV, the one C++ library compiled for Windows, has a folder per compiler
  (`deps/windows/opencv-<version>-gcc16`); the one built with 13 is beside it. The
  other libraries are DLLs reached through C interfaces and are shared.
- `build-windows/` keeps the compiler's version in `.compiler`, and the script removes
  the objects when it differs. A branch from before 2026-12-13 does not: remove
  `build-windows/CMakeFiles` by hand when going to one.
- The Linux compiler: GCC 16.2.0 built from its source by `scripts/build_gcc.sh` into
  `~/libs/gcc-16.2.0/` (2026-12-12, 38 minutes at 8 jobs, lowest available memory
  9.4 GiB), so that both sides are on one version, as Guillaume asked. 24.04 has no
  package of it, and 26.10's would replace the system's C++ runtime and linker. The
  full three-stage build; C and C++, 64-bit only; its own `libstdc++` and sanitizer
  libraries. The system's GCC 13.3 stays the default `g++`. It needs `libgmp-dev`,
  `libmpfr-dev`, `libmpc-dev` and `libisl-dev` from the system. It lacks the hardening
  defaults Ubuntu patches into its own GCC (stack protector, `_FORTIFY_SOURCE`,
  `-fcf-protection`, relro): a build that wants them asks for them.
- `cmake/toolchain-gcc16.cmake` names it (or `$GCC16_ROOT`) and gives every program
  the path of its `libstdc++` (an rpath): the libraries built with an older GCC that
  the program loads (ONNX Runtime, OpenCV) then run on that newer runtime.
  `CMakeLists.txt` refuses a GCC older than 16, so that a build made the old way does
  not take the system's 13 in silence.
- GCC 16 reads faults into correct code in two places so far, both reworded, with the
  reason beside them (a warning stops the build of `domain` and `domain_tests`): a sum
  of three strings in `train::freeName` (`-Wrestrict`), and lists written in place in
  seven `CHECK`s of `testLoraCatalog` (`-Wdangling-pointer`).
- `clang-tidy` (18 on 24.04) does not read GCC 16's headers: it stops inside them.
  `scripts/lint.sh` makes it read the system's GCC 13 headers, so the lint checks our
  code against the C++ library of 13, not of 16. A clang-tidy that reads 16's is not in
  24.04 (19 and 20 are packaged there; neither was tried).

---

# Configuration flags

## USE_CUDA
Enables CUDA Execution Provider for ONNX Runtime.

Applies to:
- UNet
- CLIP text encoders
- VAE (if supported by runtime)

This provides full GPU acceleration when CUDA-compatible hardware is available.

---

## USE_DML
Enables DirectML Execution Provider (Windows only). Its build takes another ONNX
Runtime than the CUDA one: the DirectML package 1.24.4 (`ONNX_DML_VERSION` in
`scripts/build-windows.sh`), not 1.32.0. Not run for now (`roadmap.md`). So that its
code keeps compiling, `--dml-check` after a CUDA build compiles and links it in
`build-windows-dml/` (about 4 minutes the first time, no zip, never deployed): pass it
before a deploy. That it links says nothing about whether it works.

Applies to:
- UNet only

Limitations:
- CLIP text encoders run on CPU
- VAE runs on CPU due to known ONNX/DML operator limitations (e.g. Reshape issues)

---

## USE_GENAI
Enables ONNX Runtime GenAI for the optional offline LLM prompt enhancer
(`OrtLlmEnhancer`). Requires `ORT_GENAI_ROOT`. Off by default; when off, a
null enhancer is used and the LLM bar stays hidden.

---

# Important CMake behavior

The sources are listed by hand, one list per target, in `CMakeLists.txt`. A new
`.cpp` goes in the list of its target; the configure stops with the file's name when
a `.cpp` under `src/` is in no list or in two. The glob (`CONFIGURE_DEPENDS`) is kept
only for that check, so the next build runs it again after a file is added.

## The targets

Four static libraries and the executable, each linking only the ones below it. The
`window` library is the Qt window, beside `cli`. Qt's include paths and its code generators (moc,
the QML module) are given to that target alone, so the headless code cannot come to
depend on Qt, and a command makes no Qt object (`main.cpp` decides before the window's
one function is called). The exe still loads Qt's libraries at its start, for a
command too: they must be found, on Windows in the app folder.

| Target | What | Links |
|---|---|---|
| `domain` (`DOMAIN_SOURCES`) | the headless rules, parsers, import, config, train rules; `domain_tests` links it | the JSON library |
| `runtime` (`RUNTIME_SOURCES`) | ONNX Runtime and OpenCV: `src/sd/ort`, the job service, the detectors, the upscaler, the sheet, the LLM enhancer | `domain`, ONNX Runtime, OpenCV (GenAI) |
| `cli` (`CLI_SOURCES`) | the commands of the command line (`src/headless`) | `runtime` |
| `window` (`WINDOW_SOURCES`, `WINDOW_QML`, `WINDOW_FONTS`) | the Qt window (`src/window`, its pages in `src/window/qml`, its font in `src/window/fonts`) | `runtime`, Qt (Core, Gui, Qml, Quick; its pages import Qt Quick Shapes, Effects and Templates, loaded at run time) |
| `image_generator` (`APP_SOURCES`) | `main.cpp`: a command or the window | `cli`, `window` and its QML plugin |

- `USE_CUDA`, `USE_DML` and `USE_GENAI` are defines of `runtime`, given to every
  target above it (headers of the runtime read them); `domain` never sees them.
- A headless file under `src/sd/` goes in `sd/core/` and `DOMAIN_SOURCES`; one that
  uses ONNX Runtime or OpenCV in `sd/ort/` and `RUNTIME_SOURCES`.
- OpenCV is included by module (`opencv2/core.hpp`, `imgproc.hpp`, `imgcodecs.hpp`), never
  through the umbrella `opencv2/opencv.hpp`, and a file that only times something includes
  `sd/ort/SdTiming.hpp` (`Clock`, `fmtMs`), not `SdUtils.hpp`: both keep a rebuild short.

## The `domain` library

- A file of `DOMAIN_SOURCES` must not include a window toolkit's, OpenCV's or ONNX Runtime's headers:
  the library has no include path for them, so it does not compile.
- `ENABLE_SANITIZERS` builds the library with the sanitizers too.

## Warnings

Every target is compiled with `-Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wold-style-cast -Wnon-virtual-dtor` (the headers of ONNX
Runtime and OpenCV are system includes: their warnings are not shown). In `domain` and
`domain_tests` a warning stops the build (`-Werror`, option `WARNINGS_AS_ERRORS`): ON
for the native builds, OFF when cross-compiling (the Windows build has another
compiler version, and its own warnings must not stop a deploy: read them in its
output) and in the sanitizer build. `runtime` and `cli` are not under it:
they include ONNX Runtime and OpenCV headers. A warning that is wrong about the
code is silenced where it is, with its reason, not by turning the option off.

## Tests

`domain_tests` (`tests/domain/`, option `BUILD_TESTS`, ON by default, skipped
when cross-compiling) is a headless test executable — no window, no ONNX model. It
links the `domain` static library (see "The `domain` library" above) and covers the CLIP tokenizer
(against reference token ids), prompt parse / compile / merge, the Karras schedule edge
cases, the Normal and SGM uniform schedules and one step of each sampler (`src/sampling/SdSampler.cpp`), the safetensors loader on malformed input, the imported-model registry (incl.
relative / legacy path resolution, an unreadable file, the rebuild from the folders), the import id / resume / collision rules
and what is put right at start (`src/import/ImportPlan.cpp`), a cancel during the export (with a stand-in Python), the LoRA folder scan (`src/lora/LoraCatalog.cpp`), the Python venv readiness check
(`PythonEnvManager::isReady()`, with stand-in interpreters), the two states of that environment and the pip commands between them (`src/import/PythonEnvPlan.cpp`; a whole setup with stand-in Pythons that record each command; the change asked from the window, `PythonEnvSwitch`: done, cancelled, failed, refused during an import, an import waiting for it; the Settings row's text and buttons, `pyenv::switchRow`), `Subprocess` whole-tree kill and
the cancellable `runToCompletion()` (Linux only, with `sh` stand-ins), `AppConfig` load-save round trips
and wrong-typed input, `model.json` parsing, the image size rules (`src/size/ImageSize.cpp`), the live preview's frame and slot (`src/preview/LatentPreview.cpp`), the detailer's regions, areas and masks (`src/detail/DetailPlan.cpp`), the job built from the Generate screen (`src/job/GenerationJobBuilder.cpp`: seed, size, mask, LoRAs, hires mode), the image file writer (`src/gallery/ImageFile.cpp`), `parseExternalIndex` on truncated / corrupt
`.onnx` input, LoRA key grouping + matching, the imported-model display order, applying an LLM
enhancement result (`llm::applyEnhancement`), the
output-directory / gallery rules in `src/gallery/OutputGallery.cpp` (newest-first scan,
`img_<timestamp>.png` and batch `_N` naming, selection after refresh / delete, the
"direct child of the output directory" delete guard), and the generation data saved in
each PNG (`src/gallery/ImageMetadata.cpp`: text chunk insertion and reading with its CRC,
damaged / cut / non-PNG input, the record's JSON round trip and lenient read, the
`parameters` text; `src/gallery/RecordSummary.cpp`: the rows of the Info column and the Reuse plan).

```bash
ctest --test-dir build --output-on-failure
```

The tests are one file per area in `tests/domain/` (`prompt_tests.cpp`,
`sampling_tests.cpp`, `inpaint_tests.cpp`, `region_tests.cpp`, `headless_tests.cpp`,
`job_tests.cpp`, `lora_tests.cpp`, `gallery_tests.cpp`, `platform_tests.cpp`,
`import_tests.cpp`, `models_tests.cpp`, `text_llm_tests.cpp`, `config_tests.cpp`,
`controlnet_tests.cpp`, `detect_tests.cpp`, `onnx_tests.cpp`, `train_tests.cpp`), so a
change to one recompiles one. They are one program, and one `ctest` entry per area
(`domain.import`, `domain.train`...), so a failure names its area and `ctest -j` runs
the areas side by side:

- `./build/domain_tests models` runs every test in one process and prints `OK: N/N
  checks passed`, the count of all the checks; `./build/domain_tests models import`
  runs one area (the name of its file).
- Each test is given a temporary folder of its own: none reads what another wrote, and
  an area passes alone as it does among the others (checked when this was done,
  2026-12-11). Keep it so: a test makes what it needs.
- `TestSupport.hpp`: the `CHECK` macro and its two counters, the helpers several areas
  use (`throws`, `writeSafetensors`, `slurp`), and the declaration of every test.
- `main.cpp`: the table of the tests, by area, in the order they run.
- A new test: its function in the file of its area (not `static`), its declaration in
  `TestSupport.hpp`, its line in `main.cpp`'s table. A new area: a new file, and its
  name in `DOMAIN_TEST_AREAS` in `CMakeLists.txt`.

`runtime_tests` (`tests/runtime/`) links the `runtime` library: the real loader, model
cache and pipeline run on ONNX Runtime's CPU provider with a **toy model**
(`tests/runtime/models/toy_sd15`: the files, inputs and outputs of an SD 1.5 export,
with a VAE encoder, a weight in `unet.onnx.data` and its companion safetensors, about
5 kB with the toy LoRA and the UNet that gives NaN beside it; a run in milliseconds). No
card and no real model; the whole program runs in about three seconds. Built only in a build without a GPU provider (`build/`): with one the
loader would put the toy sessions on the card. Its `ctest` entries are `runtime.cache`,
`runtime.run`, `runtime.edit` (an Edit, inpainting, hires), `runtime.lora` (a LoRA
merge, a UNet that gives NaN) and `runtime.job` (a job as the window runs it: built,
posted to the worker, run by `GenerationService`, its outcome collected; a contact
sheet and a recolour too); `./build/runtime_tests tests/runtime/models [AREA]` runs it by hand.

- It checks the path of a run, not its image: a toy model's pixels mean nothing and are
  compared only with each other (the same seed, another seed, before and after a stop),
  never with a stored hash, which another ONNX Runtime version could change. The images
  of the real models are the golden harness's.
- The toy model's files are checked in, so the tests need no Python.
  `tests/runtime/make_toy_models.py` makes them (with the import environment's Python:
  `onnx`, `numpy`); run it only to change a toy model, and commit the files it writes.
- Each test makes its own `sd::Pipeline` or `ModelManager` and has its own temporary
  folder. Another model for the cache is a copy of the toy's folder (`copyOfToy`).
- It shares `tests/domain/TestSupport.hpp` (the `CHECK` macro and its counters); its own
  tests are declared in `RuntimeTests.hpp` and listed in its `main.cpp`; `RunSupport.hpp`
  has what the tests that run the pipeline share (the smallest run, the pixels of a file). A new area: a new
  file, and its name in `RUNTIME_TEST_AREAS`.

The same tests under the address and undefined-behaviour sanitizers (option
`ENABLE_SANITIZERS`, OFF by default, GCC / Clang, the `domain_tests` target only: the app
links ONNX Runtime, which is not built for it). The parsers the tests cover read
files from outside (safetensors header, ONNX protobuf wire, PNG chunks). In a build folder
of its own, about seven minutes to build (GCC 16, 2026-12-14):

```bash
cmake --preset asan
cmake --build --preset asan
ctest --preset asan
```

A finding stops the run (`-fno-sanitize-recover=undefined`). Clean on 2026-12-14 with
GCC 16, and the compile prints no warning. On GCC 13 it printed `-Wmaybe-uninitialized`
warnings from the standard library's `<regex>`, which came with the sanitizer flags and
said nothing about the project's code (this build turns `-Werror` off for itself).

The same tests under the thread sanitizer (option `ENABLE_THREAD_SANITIZER`, the `tsan`
preset, `build-tsan/`; a folder cannot have both sanitizers): the job runner, the long
tasks, the work queue and the reader of a child process have threads. About six minutes
to build (GCC 16). The tests are started through `setarch -R`: GCC 13's thread sanitizer
stopped at start with "unexpected memory mapping" under the kernel's address
randomisation. GCC 16's runs without it (2026-12-14, the tests started directly); it is
kept as a precaution, at no cost. The preset runs the `domain.` entries only. Clean on
2026-12-14 with GCC 16.

Pipeline output itself is covered by the golden harness (`docs/golden_harness.md`),
which needs a real model.

The import scripts have their own tests in `tests/scripts/` (Python `unittest`; `ctest`
runs them as `import_script_tests` when the configure finds a Python that has their
modules, see below): the files of an exported component (`export_files.py`: stale files, the
single weight file, the damaged-weight-file check, `verify_export`), the graph changes
(`export_graph_fixes.py`: fp16 conversion, the Resize / Sqrt-cast / constant fixes) and
the parts of `import_model.py` that need no export (architecture detection, the hires
and LoRA capabilities, the verifier's report, the files of an imported ControlNet). They build small graphs by hand and need
`onnx`, `numpy` and `onnxconverter-common` but not torch, so they run in a second with
the import environment's Python:

```bash
cd tests/scripts && ~/sd_models/.import_venv/bin/python -m unittest discover -b
```

For `ctest` to run them, the configure looks for such a Python: the one given with
`-DIMPORT_TEST_PYTHON=<python>` (kept in the cache), else `python_env/bin/python` next
to the build (the environment the app makes for imports), else `python3`. It prints
which one it took, or that the test is not registered. On the Linux dev box:

```bash
cmake --preset cpu -DIMPORT_TEST_PYTHON=$HOME/sd_models/.import_venv/bin/python
```

The app's end of the engine (`src/engine`, and `Subprocess::startTalking`) is the
`engine` area of `domain_tests`: it starts a fake engine, `tests/engine/fake_engine.py`,
which any `python3` runs (the configure looks for one; without it those tests say so
and check nothing). About 3 s. The same fake engine is behind `runtime.engine`: the
pipeline's run on a model of the engine's format, the PNG and its data included.

The engine itself (`engine/`, the Python program that makes the images) has three entries in
`ctest`: `engine_tests` (pytest over `tests/engine/`: the rules that need no torch, and
the engine run as a process on toy models the tests make, on the processor, about 20 s),
`engine_ruff` and `engine_pyright` (`pyproject.toml`). They need the app's own Python
packages, torch included, and the three of `engine/requirements_dev.txt`, which the app
never installs. The configure takes the Python given with `-DENGINE_TEST_PYTHON=<python>`,
else `python_env/bin/python` next to the build, else the one next to the CUDA build, and
prints which entries it registered. On the Linux dev box the environment is the app's
own, beside the CUDA build (5.8 GB; on Linux the plain install already brings the CUDA
build of torch):

```bash
cd build-cuda && ./image_generator python-env              # the app's setup
cd .. && build-cuda/python_env/bin/python -m pip install \
    -c scripts/constraints_import.txt -r engine/requirements_dev.txt
build-cuda/python_env/bin/python -m pytest                  # the tests alone, from the repo's root
```

An export itself (the trace of a real checkpoint) is not covered by them: that is checked
by importing a model and comparing its files, or with the golden harness.

## Post-build copy steps

The build copies runtime assets next to the binary via POST_BUILD commands:
- `config.json`
- `models/` (tokenizer files `vocab.json` + `merges.txt`)
- `scripts/` (the model-import Python)
- creates `assets/generated/` (output dir) with a `.gitkeep`
- `licenses/` (the text of the font's licence, which must go with the app: the exe carries Inter)
- on Windows: required runtime DLLs

---

## Reading a crash's minidump

A crash on Windows leaves `logs/<run>.dmp` beside its log (`src/platform/CrashTrace`).
The deployed exe keeps its DWARF debug sections (a MinGW build has no PDB): WinDbg
on Windows, or `minidump-stackwalk` (rust-minidump) on Linux, gives the stack as
modules and offsets, and `x86_64-w64-mingw32-addr2line -f -C -e image_generator.exe
<address>` turns an offset of ours into a function and a line. The trap: the address is
only good for the exe that crashed. `build-windows/` holds it until the next build;
keep a copy of a deployed exe for as long as its crash is being read.

## The Windows deploy

`bash scripts/deploy-windows.sh` copies `build-windows/` to the app folder on the share
(`$DEPLOY_DIR`, or the path in the script). Without `--go` it only lists what it would
copy: read that list first. What is left out (the app's settings, the images, the
imported models, the build's own files) is in the script and nowhere else: the list
typed by hand on 2026-12-11 had `config.json` without its leading slash and dropped
the 10 `config.json` of `hf_configs/` (now `engine/convert/hf_configs/`), which stopped QA pass 35. With `--go`
it refuses while the app runs on Windows, copies, puts `docs/feature_guide.md` there as
`FEATURES.md`, and fails when the settings file changed, when the exe is not the one
built or when `scripts/` or `engine/` on the share differs from the build's. It does not start the
exe: `--version` on Windows is run after it. Nothing is removed from the share.

The app folder is `shared_vm/image-generation` (a new install of 2026-12-18; the two
folders of before, one per branch, were removed). The script does not make it: a first
install starts with a `mkdir`. The detectors and the upscalers come with the build (the upscalers once fetched:
`scripts/fetch_upscalers.sh`, which needs a Python with the app's packages);
the models do not, and are imported there.

# Static analysis and formatting

CMake exports `build/compile_commands.json` for editor tooling and `clang-tidy`.

The lint profile is the repo-root `.clang-tidy`: `bugprone-*`, `performance-*`,
`modernize-use-override` and `misc-unused-*`, less three checks that the file names
with the reason. The code passes it (2026-12-06), so a finding is a new one.

```bash
scripts/lint.sh                          # everything under src/, about ten minutes at 4 jobs
scripts/lint.sh src/sd/ort/Upscaler.cpp      # these files only
```

The script lists the findings, counts them per check and exits 1 when there are some.
It is not part of the build: the full run is heavy (every file is parsed with the
ONNX Runtime and OpenCV headers), so it is run alone, after a change of some size.
`LINT_BUILD_DIR` picks another build folder's compile commands, `LINT_JOBS` the
number of jobs.

The Python of `engine/`, `scripts/` and their tests has its own profile, the repo-root
`ruff.toml` (rules for mistakes, not for style), run in a few seconds by
`scripts/lint.sh --python`. ruff is not one of the import's packages: it is taken from
`LINT_RUFF`, else the `PATH`, else `~/sd_models/.lint_venv/bin/ruff`. The scripts pass
it (2026-12-11).

Rules of the profile:

- A finding is fixed, not silenced. Where the code is right and the tool cannot see
  it, the line carries `// NOLINT(<check>): <the reason>`: a deliberate empty `catch`
  (`bugprone-empty-catch`), an optional checked a few lines above.
- An integer turned into a `float` is not reported (the layout and the image code are
  written that way); a `float` cut to an integer, or 64 bits cut to 32, is.
- Two `int` multiplied and used as a buffer size or an offset are computed in
  `size_t` / `ptrdiff_t` / `int64_t`
  (`bugprone-implicit-widening-of-multiplication-result`).
- A check is added to the profile once the code passes it; a check is turned off in
  `.clang-tidy` with its reason, not left failing.

Formatting is defined by the repo-root `.clang-format`. Format touched C++ files
with:

```bash
clang-format -i src/path/to/file.cpp
```

## Windows resources: icon, manifest, console

`resources/app.rc` is compiled into the Windows exe by `windres` (two `--include-dir`:
`assets/` for the icon, `resources/` for the manifest).

`resources/app.manifest` sets the process code page to UTF-8 (`activeCodePage`, Windows 10
version 1903 and later; older systems ignore it). The app's strings are UTF-8 everywhere:
UI text, the JSON files, and `std::filesystem::path` built from a `std::string` in this
MinGW toolchain. Without the manifest the command line, the ANSI Windows APIs
(`CreateProcessA`, and until 2026-12-06 `GetOpenFileNameA` and `GetModuleFileNameA`: the
file dialogs and the executable path now use the wide calls, `src/platform/`) and the C
runtime used the system code page, and any path with an accent failed with `filesystem error: Cannot convert
character sequence: Illegal byte sequence`. Checked on Windows on 2026-12-03: a headless
generation with an accented model folder and output path fails without the manifest and
works with it, and gives the same bytes as before on a plain path. An import of a
checkpoint with an accented name and folder, and an accented output folder, work too (QA
pass 12). Not checked: an accented Windows user name.

The exe is a console program, because headless runs print. In GUI mode `main()` calls
`FreeConsole()` when the process is the only user of its console (started from a shortcut
or the Explorer), so no console window stays next to the app; started from a terminal the
console is shared and kept.

The log lines printed there are UTF-8, and a console decodes them with its own output code
page, which the manifest does not change. `main()` sets it to UTF-8 (`SetConsoleOutputCP`)
for the time the app runs and puts the previous one back when `main()` returns; after a
crash the console stays in UTF-8. Compiled by the Windows build only; not yet seen in a
PowerShell window (`qa.md`).

Running the Windows exe from WSL: a process started through WSL interop (directly, or from
a `powershell.exe` started there) loads `C:\Windows\System32\onnxruntime.dll` (1.17) instead
of the one next to the exe and dies at start with `The requested API version [23] is not
available`. Start it through Windows instead:
`Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=...; CurrentDirectory=...}`
from `powershell.exe`, then `Wait-Process`; redirect output to files in the command line.
