# Backlog

Things to fix or to look at. Planned features are in `roadmap.md`. Things that are
built but not checked yet are in `qa.md`.

An item says what is wrong, what is known (what was measured, what was ruled out, what
was not tried) and what to do. The story of how it was found, day by day, is not kept
here: it is in the commits. An item that is closed is removed.

## High Priority

Nothing open (QA pass 19 closed the last two).

## Medium Priority

- An import fails behind an antivirus that scans HTTPS (QA pass 14, C2, Avast): the
  first import of an architecture fetches a small config from huggingface.co
  (`scripts/export_env.py`, `load_single_file_pipeline`; later imports use the local
  cache), the request fails with CERTIFICATE_VERIFY_FAILED and the dialog says "Export
  failed (exit 1) ... Can't load config for ..." after 36 s. The same would happen with
  no network. Idea: ship those config files with the app so that no import goes online.
- LoCon LoRAs (convolution layers) are applied; what is not checked:
  - the values against a reference implementation (a PyTorch run with the same file);
    the three-part formula is only tested against the sum written out;
  - a LoCon in the plain form (kernel in `down`), and any SDXL LoCon: no such file at
    hand; the translation of the LDM resnet / sampler names has run in the domain
    tests only. The one file run is `Warrior_Couture.safetensors` (SD 1.5, LyCORIS
    three-part convolutions; 278 of 278 UNet layers, clean image, Linux and Windows).
  - Not explained, memory while a LoRA is merged (SDXL, 722 of 722 layers): the app
    stays at about 9.3 GB once the merged tensors are released; on Windows the same
    run peaks at 19.4 GB of private bytes (9.3 GB of working set) and takes 123 s
    against about 50 s on Linux, 61 s of it loading the UNet with the LoRA. The base
    weights are freed before the session is built and the merged tensors not copied.

## Low Priority

- Maximized on Windows, the window loses three rows of pixels (first seen in QA pass
  14, measured in passes 20 to 23). Nothing is planned: the rows are lost after the
  app, and trying the driver's settings is not in the scope (2026-12-08). Kept for the
  day it is seen again or taken up. The whole story, capture by capture, is this file
  at `e3b5a5d`.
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
    whole pixels since.

From QA pass 31 (2026-12-09, `qa-report-31/report.md`, G3 and I2).

- A stop waits for a model load that has begun. `Stop` on the sheet of the epochs
  took 22 s: the click came one second into the load of the next file (the base
  weights read, the LoRA patched, the UNet session made: about 20 s of the 32 s of
  an image), and the first stop check after it is at the start of the denoising
  (`SdPipeline.cpp`). The same wait is there for `Cancel` on the Generate screen
  when it is clicked during a load. Since the pass the sheet's page says so
  (`loading its file`, `Stopping...`); the wait itself is unchanged. To do: stop
  checks inside the load (`SdLoader.cpp`, between the sessions and around the LoRA
  patch), which every generation goes through. Closing the window during a sheet
  took about 8 s in the same pass (I2), where a training ends at once: thought to be
  the same wait, not confirmed.

From QA pass 33 (2026-12-10, `qa-report-33/report.md`, F1).

- The command line as a whole, to review: the modes (`--headless-...`), their flags and
  what each reads of the app's settings, so that it is one good interface and not a
  set of flags added one by one. Seen in the pass: `--headless-train` did not read
  `config.json` (it does since, with `--config FILE` for another file), while the
  other modes still take the built-in folders whatever Settings says (`--lora-dir`
  of a generation, the upscaler, the ControlNet folder: `GoldenRun.cpp`). To decide in
  the review: which modes read the settings and which must not (the golden harness),
  the same flag meaning the same thing in every mode, a `--help` that lists them, the
  exit codes, and what a mode prints when it is stopped (Ctrl+C prints nothing).
- The versions of a LoRA cannot be deleted in the app. Since pass 33 a training of the
  same dataset is proposed under the next free name (`kael`, `kael_2`, `kael_3`...), so
  they add up: a LoRA of about 85 MB and its `<name>_epochs\` folder of about 850 MB
  each, removed by hand in the file explorer today. To do: a way to delete a LoRA
  trained in the app with its run's folder, from the app (where: the LoRA list, the
  training page or the sheet's page; with what question before; whether a LoRA from
  elsewhere can be deleted too: to decide).
