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
- The app's SDXL image is far from PyTorch's (2026-12-04): 11.8 on 255 on average,
  53 % of the pixels within 8, for `juggernautXL_ragnarokBy` at 10 steps, where SD 1.5
  gives 0.6 and 99 %. It is the same picture with other colours and details. The
  latents of the steps stay close (means equal to 0.002), which points at what follows
  them (the fp16 VAE decode) or at fp16 drift in the UNet; neither was looked at. The
  reference is `scripts/golden/pytorch_reference_sdxl.py`, itself new and checked
  against nothing else. docs/10_pipeline/controlnet.md, "SDXL".
  Decided 2026-12-06, not started: locate the gap, after the reference run of the
  few-step ControlNet item (it uses the same script). The final latent of the app
  decoded by the reference, and the reverse: the pair that matches names the half at
  fault. First, read-only: which VAE decoder an import ends up with, and whether the
  harness can save and load that latent.
  Run on 2026-12-08 (Linux CUDA, 10 steps, guidance 7, seed 5, 1024 × 1024, "a
  lighthouse on a rocky coast at sunset, waves, dramatic clouds"; `--save-latent` on
  the harness and on the reference script, `--load-latent` on the script). The
  decoder is not the cause, though an import gives SDXL an fp16 decoder where SD 1.5
  has an fp32 one and the reference decodes in fp32: the app's latent decoded by the
  reference's VAE is the app's image (0.54 on 255, 100 % of the pixels within 8).
  The latents differ: against the reference's, a difference of 0.095 rms for a
  spread of 0.97 (9.8 %), correlation 0.995, the same means per channel; the images
  6.64 on 255, 73.3 % within 8 (the figure depends on the image: 11.8 was another
  prompt). The difference is there after the first step (the latent's range
  [-36.82, 39.28] in the app, [-36.94, 39.16] in the reference) and grows. So it is
  made before the decode: the text encoders (this local model is an old export,
  with the mask input fed with ones), the fp16 UNet, or the pooled text and the
  size ids. Next: the embeddings the UNet is given, compared value by value (a light
  run); if they are the same, the UNet. The reference run ended this time: 285 s, a
  peak of 12.5 GB, 3.5 GB of RAM left.
  The embeddings are the same (`--save-cond` on both sides, the same day): the
  prompt's and the negative's differ from the reference's by 0.02 % of their rms
  (CLIP-L 0.01 %, OpenCLIP-G 0.04 %, no token above 0.13 %), the pooled ones by
  0.02 %. So neither text encoder, nor the mask input fed with ones. What is left is
  the fp16 UNet: the noise, the sampler and the schedule are those of SD 1.5, which
  matches, and both sides print the same noise levels. Not known yet: rounding in
  fp16, which guidance 7 multiplies and ten steps compound (nothing to fix then), or
  a fault of the exported UNet. Next: one UNet call measured alone, with `--steps 1`
  at guidance 1 and at 7 (the saved latent is then the UNet's own prediction).
- LoCon LoRAs (convolution layers): supported since 2026-12-03, partly verified.
  (docs/30_lora/lora_matching.md, lora_key_format.md) Convolution base weights are read
  from the model's own data file, so no re-import is needed. Checked with one file,
  `Warrior_Couture.safetensors` (SD 1.5, LyCORIS three-part convolutions), on the Linux
  CUDA build and on Windows (QA pass 12, F1): 278 of 278 UNet layers applied, 64 base
  weights read, clean image. Not checked:
  - the values against a reference implementation (PyTorch run with the same file); the
    three-part formula is only tested against the sum written out;
  - a LoCon in the plain form (kernel in `down`), and any SDXL LoCon: no such file yet;
    the translation of the LDM resnet / sampler names has run in the domain tests only.
  Memory while a LoRA is merged (docs/30_lora/lora_caching.md): the base weights are
  freed before the session is built and the merged tensors are not copied. The SDXL LoRA
  run peaks at 9.5 GB for the app on Linux and at 9.3 GB of working set on Windows (QA
  pass 12, F3: 722 of 722, three `base weights released` lines). Not explained: the app
  stays at about 9.3 GB once the merged tensors are released; on Windows the same run
  peaks at 19.4 GB of private bytes and takes 123 s against about 50 s on Linux, 61 s of
  it loading the UNet with the LoRA.

From QA pass 18 (2026-12-07, exe `3af1dbd`, `qa-report-18/report.md`, all sections run
on Windows). Its crash at the end of a headless run, the `.bak` of a broken file and the
rebuilt model list were fixed and seen in QA pass 19; the LoRA ticks, the hires slider
step, `\` in a sequence file and `config.json` read from its `.bak` in QA pass 20.

- A command-line import (`scripts/import_model.py`) writes no `import_source.json`, so the
  dialog cannot recognise its export and exports the file again. Looked at on
  2026-12-07 and left for now (his call), because of the date below. Also, the dialog
  only looks in the folder it would name itself (`sanitizeId`: a `.` becomes `_`), so a
  record helps only when the script's output folder has that name.
  The date the Windows app records is one hour off the file's own date
  (`~/sd_models/dreamshaperXL_lightningDPMSDE/import_source.json`: 3600 s from the file's
  date, in the libstdc++ file clock): the MinGW build reads it through the C runtime's
  `stat`, which shifts by the summer time of the day it reads, not of the file. So the
  script (Python reads the right date) cannot write a record the app agrees with, and
  the dialog alone likely sees a file recorded in winter and imported again in summer as
  another model (a `_2` folder). Not seen; read from that file. What was proposed: a gap
  of exactly ±3600 s with the same size counts as the same file
  (`SourceFingerprint::sameSource`); the script writes the record only when there is
  none, in the app's clock; domain tests and a Python test.
  Decided 2026-12-08: not the one-hour rule; the file is identified by its content,
  as other tools do. Written the same day: the record has the file's SHA-256
  (`src/import/Sha256.{hpp,cpp}`), read once at the start of each import on the
  import's thread; with a hash on both sides, size and hash decide and the date is
  not looked at; a record of before keeps size and date until its model is imported
  again; the plan first looks for the hash in every model folder, so a folder of
  another name is found; the script writes the record when there is none
  (docs/55_import/import_pipeline.md). Domain tests and Python tests; built on
  Linux, no import run, the time the hash takes on a real file not measured
  (`qa.md`).

## Low Priority

From QA pass 22 (2026-12-08, exe `f98e882`, `qa-report-22/report.md`, "Anything else
seen").

- CONTROLNET card, the rail at the bottom: a click on Type that reaches the depth
  ControlNet (from openpose) moved the rail without any drag; the card was drawn about
  190 screen rows lower after the click (C2: the Type row from about row 285 to about
  row 475). It moved by about as much when another control image was chosen. The rail
  was dragged back after each click, so whether the click back to canny moves it too
  is not known. Not the known move of one line for the few-steps note.
  Read on 2026-12-08: when what the preview depends on changes, the old preview was
  dropped before the new one was asked for, so the card was 188 px shorter (the
  preview's 180 and its gap of 8) until it came; the rail, at its bottom, was pulled
  up to the new end and stayed there once the card had its height back. Any change
  of the preview does it, the click back to canny too; the click on Type between an
  edge and a depth ControlNet only since `39a61fc` (the cut is part of the preview's
  key), another image chosen since the preview exists.
  Written the same day: the card keeps the preview's place, empty, with `Detecting
  pose...` or `Estimating depth...` in it, until the new preview is there
  (`SettingsPanel::awaitControlPreview`); it still gets shorter when no preview comes
  (`No pose found in this image`). No test (the rail is the window's), built on
  Linux, the window not seen (`qa.md`).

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
