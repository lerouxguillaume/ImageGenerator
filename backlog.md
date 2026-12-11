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
- The window crashed once when it was closed (QA pass 35b, build `e0b9390`, Windows):
  an access violation in `onnxruntime_providers_cuda.dll` (0xc0000005, offset
  0xd11a8f), right after `ModelManager: releasing 1 cached model(s) on request.`, the
  log's last line. Known from the log: the SDXL model and the LLM were both loaded,
  which no other close of that day had. That state is reached in one way: after a
  generation (the image model loaded, the LLM unloaded), a change of the LLM folder in
  Settings loads the LLM without giving the image model back
  (`EnhancerSession::setFolder` does not call the release that `enhance()` calls). It
  is also against the rule that the LLM is never kept beside the image model. At the
  close the window goes first, the LLM with it, then `main()` releases the image
  model. Not known: whether the crash comes each time in that state (to try by hand:
  one SDXL image, another LLM folder saved in Settings, wait for the Enhance bar,
  close with the X); whether it is the order of the two releases or the two having
  been loaded together; why the app's crash line is not in the log. To do, proposed
  and not decided: `setFolder` gives the image model back before it loads the LLM,
  with a domain test; cost, the generation after a change of the LLM folder loads its
  model again (10 to 25 s). The event's text is in
  `qa-report-35b\logs\N_close_crash_events.txt` on the share.

## Low Priority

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

- No test runs a job from end to end: `GenerationService` on the toy model of
  `tests/runtime/`, from a request to the file written and the status the window
  reads. Covered beside it: the rules (`domain_tests`), and `ModelManager`, the loader
  and a plain run, an Edit, hires, a LoRA merge, a full card (`runtime_tests`). To do:
  one `runtime_tests` area that starts a job through the service and reads its outcome.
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
  the touched files alone passes, which is how the commits since were checked. Not
  checked: which other files hold the rest, and since when. A guess: since
  `-Wconversion` came in `497c5f2`, which clang reads as including the change of sign
  and gcc does not (both builds compile without a warning). To do: either an explicit
  cast at each place (as that commit did for the conversions gcc saw), or
  `-Wno-sign-conversion` for the lint if the check is judged not worth it; then one
  whole run of the lint.
- The Windows deploy is typed by hand from a note outside the repo: the rsync of
  `build-windows/` to the share with its list of things left out, the copy of
  `docs/feature_guide.md` as `FEATURES.md`, the check that the app is closed. On
  2026-12-11 the list had `config.json` without its leading slash, every file of that
  name was dropped (the 10 of `scripts/hf_configs/`), and QA pass 35 stopped at its
  imports. To do: `scripts/deploy-windows.sh` holding the list (`/config.json`), a dry
  run first, the app's settings file compared before and after, and at the end a
  comparison of `scripts/` between the build and the share; `docs/build_system.md`
  then names it.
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
