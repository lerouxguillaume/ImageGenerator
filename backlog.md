# Backlog

Things to fix or to look at. Planned features are in `roadmap.md`. Things that are
built but not checked yet are in `qa.md`.

An item says what is wrong, what is known (what was measured, what was ruled out, what
was not tried) and what to do. The story of how it was found, day by day, is not kept
here: it is in the commits. An item that is closed is removed.

## High Priority

Nothing open (QA pass 19 closed the last two).

## Medium Priority

- LoCon LoRAs (convolution layers) are applied; what is not checked:
  - the values against a reference implementation (a PyTorch run with the same file);
    the three-part formula is only tested against the sum written out;
  - a LoCon in the plain form (kernel in `down`), and any SDXL LoCon: no such file at
    hand; the translation of the LDM resnet / sampler names has run in the domain
    tests only. The one file run is `Warrior_Couture.safetensors` (SD 1.5, LyCORIS
    three-part convolutions; 278 of 278 UNet layers, clean image, Linux and Windows).
  - Not explained, memory while a LoRA is merged (SDXL, 722 of 722 layers): on
    Windows the run peaks at 15.9 GB of private bytes for 10.6 GB of working set (QA
    pass 35b, G8, build `e0b9390`; the peak is at the end of the decode, 13.0 GB
    during the load). The time is no longer in question: 31.9 s for the run, 21.2 s
    of it loading the UNet with the LoRA (the merge 14.3 s), where pass 34 had 123 s
    and 61 s with 19.4 GB, before the merge went one tensor at a time. The base
    weights are freed before the session is built and the merged tensors not copied.
- After a GPU error the process leaves without releasing anything, the LLM library
  included (`OgaShutdown()` is not called on that exit): with an LLM that ran on the
  card, a crash at that exit is possible. Not seen, not tried. It is what is left of
  the crash on close of QA pass 35b, whose every other exit was clean in pass 36
  (build `328de9f`, 13 closes and commands, no Application Error). Beside it: the
  crash of 35b was in no log of the app; since 2026-12-13 a filter of the app writes
  the `[CRASH]` line with its module and a minidump (`src/platform/CrashTrace`), and
  says when a library had replaced it (not seen on Windows yet, `qa.md`).
- On a machine with Avast, an exe its Ransomware Shield does not know cannot write an
  image, and nothing tells the user why. Seen on the Windows machine on 2026-12-12 with
  the first `qt` build (`ee224e6`, in `image-generation-qt`): a generation runs to its
  end, then "Could not write the image file (check the output directory and free disk
  space)", from the window and from `generate`. The shield protects pictures and
  documents under the Desktop, where the share is, and refuses the rename
  `x.png.tmp` -> `x.png` of `platform::writeFileAtomic` with "access denied" (the same
  for `.jpg` and `.txt`; `.bin` and `.json` pass). Avast asks nothing, on screen or
  started through WMI; its `AvastSvc.log` has one `Rpc_AavmShowAntiRansomwareDialog ...
  finished with :0x44444444` line at the second of each refusal, and that is the only
  trace. Reproduced with a 30-line program in three folders, its runtime static or a
  DLL: not the folder, not our runtime. With the shield off the same runs write their
  image. Not known: why the daily app of `main` is let through (same code for this
  write; an exe Avast has known for long), why a second rename a few ms later passed
  in the test program, whether a new build of an allowed exe stays allowed. Ruled out
  as a fix, at Guillaume's word: trying the rename again (a workaround that hides the
  cause). To decide: what the app says when a write is refused with "access denied"
  (the message names the disk, not a protection), and whether the image should be
  written another way than a rename onto a picture's name.

## Low Priority

- ONNX Runtime writes its own messages to the console, not to the run's log: a
  `generate` on the card prints about 1,135 `[W:onnxruntime ...]` lines on stderr
  (QA pass 40, Windows CUDA, about 590 KB: initializers that appear in the graph's
  inputs, Memcpy nodes, nodes not given to the preferred provider), and none is in
  the log file. The environments are made at the WARNING level with the runtime's
  default logger (`SdTypes.hpp`, `SmallModel.cpp`). To do: a logging function of
  ours given to each `Ort::Env`, which writes the runtime's messages to the run's log
  (the nodes on the processor say something about speed) and prints only its errors
  on the console. The same on `main`.
- Maximized on Windows, the window loses three rows of pixels (first seen in QA pass
  14, measured in passes 20 to 23). Nothing is planned: the rows are lost after the
  app, and trying the driver's settings is not in the scope (2026-12-08). Kept for the
  day it is seen again or taken up. The whole story, capture by capture, is this file
  at `e3b5a5d`. A fault of the SFML window: closed by step 9 of the port
  (`roadmap_ui.md`) unless it is seen in the Qt window.
  - What is seen: a text or a button that crosses one of three screen rows is one row
    short (the top of the `Edge detail` label of the CONTROLNET card with the rail at
    the bottom, the underscore of the Info column's MODEL row, a button 21 rows high
    for 22). At 1920 × 1080 the app draws 1009 rows and the screen shows 1006 of
    them: frame rows 168, 505 and 842 are missing (one every 337; screen rows 191,
    526, 861), and three dark rows (`#130B08`) sit under the drawing, above the
    taskbar. Not maximized (1280 × 800), every row is shown.
  - Ruled out: the layout and the drawing code (texts on whole pixels, the rail's
    clipped area in whole numbers); the sizes (SFML's, the view, the viewport and the
    client area are all 1920 × 1009 in the log, and Windows read from outside agrees);
    the app and SFML's drawing (the frame read back from the window's own buffer has
    all 1009 rows and the button 22 rows high). The window code has no scaling and no
    buffer of its own: a 1280 × 800 window made by SFML, maximized by one `ShowWindow`
    before the first frame, the view set at the resize event.
  - Not known: which of the driver, Windows or SFML's hand-over (SFML 2.6.1, a
    prebuilt library on Windows) squeezes the frame; whether the monitor shows it at
    all (every measurement is from the QA tool's screen captures; three black rows
    right above the taskbar, seen by eye, would say it does). Not reproduced on Linux
    (Xephyr, another font).
  - Not tried: the driver's "Vulkan/OpenGL present method"; from the app's side
    (guesses) maximizing after the first frames, a size nudge after maximizing, a
    window made at the full size.
  - The tools written for it are out of the app and in git at `7e1356f` and before: a
    `Window sizes:` line in the log, and `--debug-frames` with F12, which saves the
    frame as the app drew it.
  - Found on the way and still there: the text fields place their text between
    pixels (`SingleLineTextField.cpp`, not looked at further); button labels are on
    whole pixels since. Of the SFML window too: closed by step 9 unless seen again.

From the audit of 2026-12-10 (read, nothing measured).

- The Python side of a training has no test: the training loop (`train_lora`) is
  checked only by a real training. Tested beside it (`tests/scripts/`): the rules that
  need no model (`test_lora_train_rules.py`: the pairs, the trigger word, the sizes,
  the layer names, the steps and the files), and on a stand-in UNet where the LoRA
  layers go, that they start as nothing and learn, and the file written
  (`test_train_lora.py`). Not looked at: what a few steps of the real loop on that
  stand-in could check in seconds.
- Tools proposed and not adopted (one developer, no CI; each is run by hand):
  - clang-tidy, more checks in `.clang-tidy` (today `bugprone-*`, `performance-*`,
    `modernize-use-override`, `misc-unused-*`): `misc-include-cleaner` (dead includes,
    compile time), `readability-function-size` with a limit such as 150 lines (new god
    functions), `modernize-use-nodiscard` (ignored results),
    `cppcoreguidelines-pro-type-member-init`, `concurrency-*`. Cost: a first pass to
    make the code pass, then nothing.
  - The app itself under ASan + UBSan on the Linux CPU build, one generation (memory
    errors in the pipeline and the loader; the `asan` preset builds `domain_tests`
    only). ASan with ONNX Runtime works but is slow: once, by hand.
  - A pre-commit hook: the format check (`clang-format --dry-run` on the diff) and
    `ctest` of `domain`, seconds per commit; lint stays by hand.
  - Coverage (`--coverage` on `domain_tests`, `gcovr`): which rules have no test, in a
    build folder of its own, once per step of the port.
  - Not worth it: include-what-you-use (noisy; clang-tidy's include-cleaner does most
    of it).
- The lint over all of `src/` does not pass: `scripts/lint.sh` without a file stops on
  57 findings, 56 of them `clang-diagnostic-sign-conversion` (an `int` used as an
  index or a size) and the "too many errors" stop that follows. Known: 12 are in
  `src/sd/core/OnnxControlInputs.cpp` and were there before `e0b9390`; the lint of
  the touched files alone passes, which is how the commits since were checked. The
  whole run of 2026-12-12 (branch `qt`, files identical on `main`) gives where they
  are: `inpaint/InpaintMask.cpp` 19 (it is the file that reaches clang's limit of 20
  errors, so its other checks do not run), `sd/core/OnnxControlInputs.cpp` 12,
  `sampling/SdScheduler.cpp` 9, `sampling/SdSampler.cpp` 7, `inpaint/MaskCanvas.cpp` 3,
  `detail/DetailPlan.cpp` 2, and one each in `recolour/Recolour.cpp`,
  `prompt/ClipTokenizer.cpp`, `gallery/ThumbCache.cpp`, `detect/YoloxDecode.cpp`. Not
  checked: since when, and each one by one (those read are sizes made of a width and
  a height). A guess: since
  `-Wconversion` came in `497c5f2`, which clang reads as including the change of sign
  and gcc does not (both builds compile without a warning). To do: either an explicit
  cast at each place (as that commit did for the conversions gcc saw), or
  `-Wno-sign-conversion` for the lint if the check is judged not worth it; then one
  whole run of the lint.
- The window lags with a long prompt in the prompt field (QA pass 35b, O3; seen and
  confirmed by Guillaume, Windows, build `e0b9390`). The prompt that showed it is the
  one of `img_1797025172591258600.png` in the output folder: 2000 characters as
  compiled (exactly 2000, which may be a limit of the field: not checked), 279 words,
  127 items between commas, on an SDXL model. Not measured: the time of a frame, from
  what length it shows, whether Blocks does it too. Not read for this: the code. The
  likely causes are things done again at each frame on the whole text (the wrap of the
  field's lines, the count of tokens under it, the parse of the prompt). To do: the
  time of a frame against the prompt's length in the running window, in Classic and
  in Blocks, then what the measure names. The window's code is what `roadmap_ui.md`
  replaces: a fix in today's text field may not be worth it.
- The memory meter reads about 0.27 GB above `nvidia-smi` (QA passes 38 and 39, the Qt
  window's top bar; the same figure is in the logs and the out-of-memory messages).
  Read in the code, not verified by a run: `GpuMemoryMonitor.cpp` asks
  `nvmlDeviceGetMemoryInfo`, whose "used" counts the memory the driver keeps for
  itself; `nvidia-smi` asks `nvmlDeviceGetMemoryInfo_v2`, which gives that part aside
  as "reserved". To do (decided 2026-12-13): ask the `_v2` call and show "used"
  without the reserved part, "free" as the driver gives it (the reserved part is not
  the app's to take), the first call kept for a driver that lacks `_v2`. Headless
  code: on `main` after the merge of `qt` (no change of `main` before it).
- The Qt window's text has ClearType's coloured edges on Windows (QA passes 37 to 39,
  seen in enlarged screenshots; left as built, 2026-12-13: the app sets nothing and Qt
  follows the system). Not settled by a look: whether grey smoothing reads better on
  the window's dark surfaces. To do, some day or never, not part of the UI revisit:
  one build with grey smoothing forced (which Qt setting gives the best letters is to
  try), the same screens beside today's on Windows, judged by Guillaume's eye at
  normal distance, at the small sizes (10 to 13 px) above all.
