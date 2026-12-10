# Backlog

Things to fix or to look at. Planned features are in `roadmap.md`. Things that are
built but not checked yet are in `qa.md`.

## High Priority

Nothing open (QA pass 19 closed the last two).

## Medium Priority

- An import fails behind an antivirus that scans HTTPS (QA pass 14, C2, Avast): the
  first import of an architecture fetches a small config from huggingface.co
  (`scripts/export_env.py`, `load_single_file_pipeline`; later imports use the local
  cache), the request fails with CERTIFICATE_VERIFY_FAILED and the dialog says "Export
  failed (exit 1) ... Can't load config for ..." after 36 s. The same would happen with
  no network. Idea: ship those config files with the app so that no import goes online.
- LoCon LoRAs (convolution layers): supported since 2026-12-03, partly verified.
  Convolution base weights are read
  from the model's own data file, so no re-import is needed. Checked with one file,
  `Warrior_Couture.safetensors` (SD 1.5, LyCORIS three-part convolutions), on the Linux
  CUDA build and on Windows (QA pass 12, F1): 278 of 278 UNet layers applied, 64 base
  weights read, clean image. Not checked:
  - the values against a reference implementation (PyTorch run with the same file); the
    three-part formula is only tested against the sum written out;
  - a LoCon in the plain form (kernel in `down`), and any SDXL LoCon: no such file yet;
    the translation of the LDM resnet / sampler names has run in the domain tests only.
  Memory while a LoRA is merged: the base weights are
  freed before the session is built and the merged tensors are not copied. The SDXL LoRA
  run peaks at 9.5 GB for the app on Linux and at 9.3 GB of working set on Windows (QA
  pass 12, F3: 722 of 722, three `base weights released` lines). Not explained: the app
  stays at about 9.3 GB once the merged tensors are released; on Windows the same run
  peaks at 19.4 GB of private bytes and takes 123 s against about 50 s on Linux, 61 s of
  it loading the UNet with the LoRA.

## Low Priority

From QA pass 20 (2026-12-08, `qa-report-20/report.md`, "Unexpected"), seen again in
pass 21.

- CONTROLNET card: once, with the rail scrolled to the bottom and the few-steps note
  just gone, the top of the `Edge detail` label was cut (F1, `shots\F1_steps9.png`).
  Looked at on 2026-12-08, the shot enlarged beside `F1_steps8.png`: the label is not
  under the button (the same gap as at 8 steps); the top one or two rows of pixels of
  its letters are missing, and `40%` on the same line is whole. Not the layout (the
  label is 7 px under the button at any scroll), not a text between two pixels (drawn
  on whole pixels), not the rail's clipped view (whole numbers). Cause not found.
  A session on Linux the same day (Xephyr at 1920 × 1009, the rail's scrollbar dragged
  pixel by pixel over 40 positions, the rows of each text line counted): the label kept
  its height at every position, not reproduced (another font than on Windows). What
  the session did find: the label of a button was not drawn on whole pixels
  (`Buttons.cpp`) and had 9 rows of pixels at four positions in five, 10 at the fifth;
  rounded since, 9 at all 40. The two items of pass 14 below (the underscore of the
  MODEL row, the "a knight" chip) may be the same kind of fault; neither is drawn by a
  button, and the text fields still place their text between pixels
  (`SingleLineTextField.cpp`, not looked at further).
  QA pass 21 (2026-12-08, exe `28bdcd4`, H2) saw it again, and each time: with the
  card's method on `Photo: detect its edges` and the rail dragged down, the label
  loses its top row of pixels (the top bar of the E, the dot of the i) at the two
  lowest positions of ten (`shots\H2_q08.png`, `H2_q09.png`; whole at q03 to q07), and
  in 6 captures of 6 with the rail at the bottom and Steps moved between 8 and 9
  (`shots\H2_steps_edgedetail.png`).
  Read the same day from the pixels of those captures (1920 × 1080, the window
  maximized): it is not the label. The app draws 1009 rows and they are shown in 1006
  rows of the screen (rows 23 to 1028; the three rows under them, above the taskbar,
  are dark and not the app's), so three rows of the drawing are lost, at one sixth,
  half and five sixths of the height: screen rows near 191, 526 and 861. Whatever is
  drawn on one of them loses a row: the label and its `40%` at 526 (the line above
  said `40%` was whole: its digits hide the loss), the `Other image...` button 21
  rows high in place of 22 where it crosses 526 (`H2_q07.png`, `H2_p07.png`), the
  schedule buttons one row short across 191 (`H2_p08.png`), the method button across
  861 (`H2_q03.png`). At the bottom of the rail the label's top row falls on row 526,
  which is why it was seen there. The drawing code is not at fault (texts on whole
  pixels, the rail's clipped area in whole numbers). Which size is off is not known:
  SFML's size of the maximized window, the view, or the surface Windows shows. Not
  seen on Linux, where the Xephyr window had its asked size.
  Written the same day, built on Linux only: a `Window sizes:` line in the log at the start and
  at each change (SFML's size, the view, the viewport, and on Windows the client
  area, the window, the work area, the dpi, maximized or not; `app.cpp`). To read in
  the log of the next Windows pass; the fix depends on which two differ.
  The underscore of the Info column's MODEL row (QA pass 14, B2: `perfectdeliberate
  v5SD15` at some positions, with a NEGATIVE block above it) is the same fault, read
  on 2026-12-08 from `qa-report-14/shots/B3_1.3.png`: the row's letters are on screen
  rows 182 to 189, the `p` has one row of descender where the font has two, and the
  underscore's row, 191, is not drawn. That capture has the app on rows 23 to 1028
  with three dark rows under it too, so the fault was there on 2026-12-04. Its own
  item is folded into this one.
  QA pass 22 (2026-12-08, exe `f98e882`, B1 to B5) read the sizes: none differs.
  Maximized, the log line gives SFML, view, viewport and client area all 1920 × 1009
  (window 1936 × 1048 at -8,-8, work area 1920 × 1032, dpi 96), and Windows read from
  outside the app gives the same client area, on screen rows 23 to 1031. The drawing
  still fills rows 23 to 1028 only, with three dark rows under it (1029 to 1031,
  `#130B08`, not the app's colour); the `Other image...` button is 21 rows across
  screen row 526 and 22 rows 40 rows above it; the label has no top row. Not
  maximized (1280 × 800, then 1280 × 760 after a drag), nothing is lost: every client
  row is drawn, the button is 22 rows at the middle and away from it, the label is
  whole. So the app draws 1009 rows with the right sizes and they are shown in 1006
  after its view and viewport; where is not known (suspected and not shown: how the
  finished frame of a maximized window is put on the screen, by the driver or by
  Windows).
  Written the same day, built on Linux only (its Windows part, the card's name, not
  compiled): started with `--debug-frames`, the app writes at its start which card
  draws the window, and F12 saves the frame as the app drew it, read back from the
  window's own buffer before it is handed to the system
  (`Image_generator.frame_<n>.png` beside the log, a `Debug frame:` line; `app.cpp`).
  To read in the next Windows pass (`qa.md`): all 1009 rows in the saved frame and
  the button 22 rows high means the rows are lost after the app (then the driver's
  "Vulkan/OpenGL present method" tried in the same pass); a row missing in it means
  inside the app or SFML.
  QA pass 23 (2026-12-08, exe `7619970`, C2 to C4) read the saved frames: the rows
  are lost after the app. Maximized, the app's own frame is 1920 × 1009 with the
  `Other image...` button 22 rows high in it (frame rows 494 to 515), and the screen
  shows 1006 of those rows, pixel for pixel over all 1920 columns: frame rows 168,
  505 and 842 are not on the screen (one every 337 rows; screen rows 191, 526, 861),
  and the three rows under the drawing are dark. Not maximized (1280 × 800), all 800
  rows of the frame are on the screen. So neither the app nor SFML loses them: what
  puts the finished frame of a maximized window on the screen does (the driver or
  Windows; which of the two is not shown). The driver's "Vulkan/OpenGL present
  method" was not tried and is not in the scope (his call, 2026-12-08). Nothing
  left to fix in the app's drawing; nothing planned.
  The window code read the same day (`app.cpp`): a 1280 × 800 window made by SFML,
  maximized at once by one call of Windows (`ShowWindow`, before the first frame),
  the view set to the new size at the resize event, then clear, draw and hand over
  at each frame. No scaling, no buffer of its own, nothing that could resample; no
  1006 or 1012 in the app or in the sizes of the log. What squeezes a whole 1009-row
  frame into 1006 rows is after it: the driver, Windows, or SFML's hand-over (SFML
  2.6.1 is a prebuilt library on Windows, its code is not in the repo). Not known
  either: whether the monitor shows it. Every measurement is from the QA tool's
  screen captures, and the fault was first seen in captures (pass 14), not by eye;
  three black rows right above the taskbar, the window maximized, would say it is
  on the screen. Not tried from the app's side (guesses): maximizing after the
  first frames, a size nudge after maximizing, a window made at the full size.
  Left there (his call, 2026-12-08). The tools written for it are removed from the
  app the same day: the `Window sizes:` line and `--debug-frames` with F12 (in git
  at `7e1356f` and before, should the item be taken up again).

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
