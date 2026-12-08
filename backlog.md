# Backlog

Things to fix or to look at. Planned features are in `roadmap.md`. Things that are
built but not checked yet are in `qa.md`.

## High Priority

Nothing open (QA pass 19 closed the last two).

## Medium Priority

- Hires with ControlNet is slow above about 640 px on a 12 GB card (2026-12-04, SD 1.5):
  2.8 s per step of the hires pass at 768 px in pixel mode, against 0.28 s without
  ControlNet; 0.9 s in latent mode; 0.2 s at 640 px. The image is right. The card reads
  full during the pass, so memory is the likely cause; two settings on the ControlNet's
  session changed nothing. What was measured and what was not tried:
  docs/10_pipeline/controlnet.md, "Open".
  A plain run is hit too (QA pass 15; reproduced on Linux CUDA, 2026-12-05): SD 1.5 with
  a ControlNet at 512 × 768 or 768 × 512, two of the five named sizes, runs at 0.9 s per
  step with a 6 s decode and the card full (11.7 GB), against 0.12 s at 512 × 512; SDXL
  with the full-size pose ControlNet at 832 × 1216 fills the card as well. Taking memory
  as asked for instead of rounded up, on every session, brings the SD 1.5 run back to
  0.2 s with the same image, but makes the SDXL run six times slower (10.7 s per step)
  and does not help the hires passes: not kept. To decide: that option for SD 1.5 only
  (a patch for the two sizes), or sessions giving back what they took (the fix for the
  hires and SDXL cases too, a larger piece of work).
  Measured again on 2026-12-07 with one memory pool for the sessions (`d6bd10e`,
  `scripts/golden/sequences/medium_*.txt`, 3 sessions, Linux CUDA): 512 × 768 and
  768 × 512 with canny at 0.20 s per step, decode 0.25 s (fixed). Hires 1.5 from 512
  with canny, alone in a fresh process: 0.34 s per step in Latent mode (0.9). In the
  file, after other runs: 3.2 to 3.4 s per step in Pixel and Latent mode, and 768 × 512
  with hires 1.5 (1152 × 768) ends instead of running out of memory but at 18 to 22 s
  per step. SDXL, full-size pose at 832 × 1216: 0.85 s per step, decode 1.5 s.
  With the pool giving its memory back at the end of each image (2026-12-07, same
  file, 3 sessions): hires 1.5 from 512 with canny at 0.34 s per step in Pixel and
  Latent mode, decode 0.4 s; 627 s for the file against 1186. Left: 768 × 512 with
  hires 1.5 (1152 × 768) at 11.3 s per step, decode 8.4 s (the item below, the same
  size); the give-back after the hires encode was not run on this file.
  QA pass 18 on Windows (B4, F1): canny at 768 × 512 with hires 1.2 ends in Pixel mode at
  0.50 s per step (out of memory in pass 17) and in Latent mode at 1.67 s per step, 75 W
  (a spill); the square photo at 3:2 with hires 1.2 ends at 0.64 s per step.
- Hires on a base that is not square runs out of GPU memory on SD 1.5 (2026-12-05,
  Linux CUDA, 12 GB, found with the image sizes): Portrait (512 × 768) at scale 1.5
  gives a second pass at 768 × 1152 that runs at 9 s per step and then fails at the VAE
  decode, in Pixel and in Latent mode; the user waits about 100 s for the error. At 1.25
  (640 × 960) it ends, at 4.5 s per step. The square base at scale 2 (1024 × 1024, more
  pixels) ends at 7 s per step, and a plain run at 1024 × 1024 is at 1.6 s per step. So
  the second pass is several times slower than a run at its size from the start: what
  the UNet took for the base size is not used again for the hires size, and a larger
  base leaves less. The same family as the High item (sessions keep what they took).
  Not tried: giving the UNet's memory back between the two passes. Until then nothing
  stops the user: no ceiling on the SD 1.5 hires scale by base size. SDXL not run.
  docs/10_pipeline/image_size.md, "Open".
  Windows too, with a ControlNet (QA pass 16, B13): 768 × 512 with canny and hires 1.5
  (1152 × 768) stops with "Out of GPU memory" on an allocation of 3 GB.
  Decided 2026-12-06, built the same day (seen in QA pass 17): no ceiling; a line
  under the hires slider gives the size of the second pass and becomes a warning
  ("slow, may run out of memory") on SD 1.5 above 768 × 768 pixels when the card has
  12 GB or less (docs/10_pipeline/image_size.md). The run itself is as before: the
  item stays until the sessions give memory back (`roadmap.md`), and the warning is to
  loosen or remove then. Not covered by the warning: the same pass with a ControlNet,
  slow from 768 × 768 (the first Medium item), and SDXL.
  Measured again on 2026-12-07 with one memory pool for the sessions (`d6bd10e`,
  `scripts/golden/sequences/medium_*.txt`, 3 sessions, Linux CUDA): in the
  file's order, 512 × 768 with hires 1.5 ends at 9.4 s per step (out of memory before),
  1.25 at 0.24 s per step (4.5); 512 with hires 2 runs out of memory right after it.
  Alone in a fresh process the hires 2 run ends at 2.35 s per step, decode 0.62 s (7 s
  per step before). The build from before the pool (`be4e29c`, the same file, one
  session) fails at the same run, and at the hires 1.5 one too: not new. So a large
  run leaves the pool full of blocks of its own sizes, and the next run of another
  shape cannot find room.
  With the pool giving its memory back (2026-12-07, same file, 3 sessions; the High
  item): at the end of each image only, the hires 1.25 run after the 1.5 one went to
  2.8 to 3.1 s per step (0.24) and the hires 2 run ended at 2.5; also after the VAE
  encode that starts the second pass: hires 1.25 at 0.25 s per step, hires 2 at 0.58
  to 0.62 (a plain 1024 × 1024 run: 0.59), no run out of memory, about 155 s for the
  file against 205. So the slow second passes came from what the decode and the encode
  at the large size left in the pool, not from the UNet at that size.
  Left: 512 × 768 with hires 1.5 (768 × 1152): the first hires pass of a process at that
  size runs at 6.2 to 7.4 s per step (Linux) and 7.1 to 10.0 (Windows, QA pass 18 B3 and
  E4), every later one at 0.43 to 0.47, the same image; it is a spill (about 55 W at
  100 % busy against 190), and neither cuDNN setting changes it
  (docs/00_overview/gpu_memory.md, last section). It no longer runs out of memory on
  Windows. The warning under the hires slider stays until this case is fixed.
  QA pass 19 (2026-12-07, Windows) with the driver's "CUDA - Sysmem Fallback Policy" at
  "Prefer No Sysmem Fallback" for the app: that first pass ran at 0.98 s per step in a
  fresh app (7 to 10 with the default setting), and canny at 768 × 512 with hires 1.5 at
  1.76; neither ran out of memory. So the run fits on the card and the driver moves
  memory out of it anyway. Directions: the cap on the shared pool (`roadmap.md`, GPU
  memory, "a choice, not a setting"), or that driver setting recommended. With it, a
  run that does not fit fails instead (SDXL Lightning hires 1.1 and 1.5 did).
- An SDXL extension to 1536 × 1024 is at about 10 s per step (2026-12-06, Linux CUDA,
  `juggernautXL_ragnarokBy`, 1024 × 1024 and 512 px on the right, a fresh process): 188 s
  for 18 steps, against 0.66 s per step for a plain run at that size; the decode took
  10.7 s. The image is right. Not measured where the memory goes; very likely the card
  overflowing once the VAE encoder has run at that size too (the family of the High
  item, and of the SD 1.5 VAE encoder warmed up at 1024 × 1024 in image_size.md). To
  try: an Edit of a 1536 × 1024 image without an extension (if as slow, it is the size
  of an Edit, not outpainting), and the VAE encoder released before the steps.
  Measured again on 2026-12-07 with one memory pool for the sessions (`d6bd10e`,
  `scripts/golden/sequences/medium_*.txt`, 3 sessions, Linux CUDA): 1.26
  s per step (about 10), decode 5.7 s (10.7). The decode is what is left: the tiled
  decode (roadmap).
- Large sizes are slow on 12 GB (2026-12-05, same runs): SD 1.5 at 1024 × 1024 is at
  1.6 s per step with a 16 s decode, 1024 × 576 has a 9 s decode, SDXL at 1536 × 1024 a
  10 s decode. They are allowed (the limits are the family's, not the card's).
  Decided 2026-12-06: no warning on the SIZE card for now; it waits for the sessions
  that give memory back and the decode in tiles (`roadmap.md`, "GPU memory: sessions
  that give back what they took"), which should make most of these sizes fast.
  Measured again on 2026-12-07 with one memory pool for the sessions (`d6bd10e`,
  `scripts/golden/sequences/medium_*.txt`, 3 sessions, Linux CUDA): SD 1.5 at
  1024 × 1024 1.37 s per step with a 0.65 s decode (1.6 and 16 s); 1024 × 576 a 0.35 s
  decode (9 s); SDXL at 1536 × 1024 1.26 s per step, decode 5.7 to 7 s (10 s).
  With the pool giving its memory back (2026-12-07): SD 1.5 at 1024 × 1024 0.58 to 0.63
  s per step, decode 0.66 s; SDXL at 1536 × 1024 0.66 s per step, decode 2.4 s.
  QA pass 18 on Windows (E2, a fresh app): the 1024 decodes after the large run at 0.37
  s (6.7 to 8 in pass 16: fixed). But the typed 1536 × 1024 run itself at 1.74 s per step
  at 100 W (pass 16: 0.68), decode 6.9 s (10.3): it spills, as the first large pass of a
  process does on SD 1.5 (the item above), and is slower than before the shared pool.
  Left: that run, and its decode (the tiled decode, `roadmap.md`).
- An import fails behind an antivirus that scans HTTPS (QA pass 14, C2, Avast): the
  first import of an architecture fetches a small config from huggingface.co
  (`scripts/export_env.py`, `load_single_file_pipeline`; later imports use the local
  cache), the request fails with CERTIFICATE_VERIFY_FAILED and the dialog says "Export
  failed (exit 1) ... Can't load config for ..." after 36 s. The same would happen with
  no network. Idea: ship those config files with the app so that no import goes online.
- Inpainting a plain area (QA pass 14, J10 and H7): painting over sky leaves a hazy
  patch with visible bands or a soft rectangle where the strokes were, and what the
  prompt asks for may not appear. Replacing an object (F4, F10) blends well.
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

- The graded soft edge, run headless on Linux CUDA on 2026-12-06 with the sources,
  masks, prompts and seeds of QA pass 16 (B1, B4, B5, B6, and D5 as a headless run),
  compared with the images of the pass. Better: the object drawn across the join is
  whole where it was ghosted (the vase of B1 right is now a stack of books, the lemons
  of the SDXL extension are solid); less of the source changes (the changed band goes
  from 38-41 px to 28-31 px on SD 1.5 and from 54 to 42 px on SDXL, the mean difference
  on the source part from 0.4-1.7 to 0.2-1.5). As before: `--mask-feather 0` (0.15 on
  255 from the Windows file), the same run twice (same file). What is not right:
  - SD 1.5, extension on the left (256 px, and 256 left with 128 right): the table
    ends exactly at the join and another piece of furniture starts beside it. The new
    part does not continue the scene, it starts its own. In the pass the table went on
    for a while with a ghosted book on it. Two images, one seed;
  - SD 1.5, extension on the right, with or without a mask: the wall changes tone
    along a straight vertical line at the join (it reads as a corner of the room).
    The pass 16 image had it too; D5 named it. SDXL has a faint lighter band there;
  - SD 1.5, bottom: the table top of the source fades into the wall where the new
    table under it is narrower (in the pass too);
  - SD 1.5, a painted mask with `--mask-feather 32`, "a small potted cactus": the
    saucer is cut along the straight lower edge of the mask and smeared under it, with
    DPM++ 2M and with Euler / Normal; Euler a gives a whole pot. The pass 16 image had
    a whole pot with a faded lower edge: not better here;
  - the fills at 0.75 are as in the pass (no apple with "original", a square patch
    with "surroundings" and with a colour, the hatched grain with noise); at 0.95 the
    four give a round apple, no longer cut square, on a small plate or plank.
  Also seen: SDXL with the Lightning LoRA, 4 steps, a painted mask, strength 0.9,
  feather 32 gave a clean image (an agave in a blue pot), where the default edge had
  given flat grey on 2026-12-05 (that item is out: QA pass 21 drew the area 6 times
  of 6, default edge and 32 px).
  That run peaked at 10.7 GB for the app, 4.4 GiB of RAM left.
  The sheets are not kept in the repository.
  QA pass 17 on Windows (2026-12-06, headless and in the window, `qa-report-17/img/`)
  saw the same: no ghost at the join of any extension (SD 1.5 and SDXL), the source
  changed over 30 to 35 px along the join only. And the same faults: the table ending
  at the join on the left, the straight change of tone in the wall on the right, and
  in the window a bottom extension where the sweater ends on a straight line and
  another garment starts (E1). On a painted mask it is not better than pass 16, and
  worse at 32 px: the default edge (8 px) leaves a straight cut through hair and a pot
  rim, a mast half see-through at the edge of the area and a smeared sleeve (A3, B4);
  32 px adds a rim that fades out along the mask's edge, where pass 16 had a whole
  pot; in the window the quay inside the mask comes out as a lighter rectangle with
  straight edges (E3), and with a mask and a side at once the area has a dark smudge
  along its top (E2). The asked object ("a small green rowing boat") was a boat of
  another colour each time. To decide: the next level in `roadmap.md` (an inpainting
  ControlNet), or the edge of a painted mask put back as it was in pass 16 while the
  extensions keep the graded one.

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

From QA pass 17 (2026-12-06, exe `0b7c5d0`, `qa-report-17/report.md`, all sections run
on Windows). The fixes written after it were seen in QA passes 18 to 21.

- A depth ControlNet with a square photo on a 3:2 or 2:3 size: the black bars of the
  control image come out as flat bands in the image (dark brown, beige), where canny
  fills them with scene (J3). Black is "far" for a depth ControlNet, so it draws
  nothing there. To decide: the photo cropped to the size in place of bars for depth,
  or the bars filled with the depth of the photo's edge.
  Decided 2026-12-08: cropped, for depth only, as other tools do by default. Written
  the same day (`controlnet::cropToShape`, domain tests; the generation data says
  `depthCrop`, an older image runs again with its bars). Seen in QA pass 20 (B2, F6):
  no flat band at 768 × 512 and 512 × 768, the preview cut to the shape, canny with its
  bars. Left: an older image run again was not checked (`qa.md`).
  A depth map given as it is got bars too. Written on 2026-12-08 (decided the same
  day): it is cut to the run's shape for a depth ControlNet, in the window and on the
  command line (`controlnet::givenFor`, domain tests). Seen in QA pass 21 (A5, H1): a
  square map at 768 × 512 and 512 × 768 cut to the shape, no bars and no flat band,
  the window's images the same files as the command line's; canny with its bars.

From QA pass 16 (2026-12-06, exe `d9dd39e`, `qa-report-16/report.md`, all sections run on
Windows).

- The fills of a painted area (B6, headless, an apple asked in a square mask): at 0.75
  a colour gives the subject in that tone; noise gives new content with a visible
  hatched grain; "surroundings" leaves a square patch. At 0.95 the four fills give the
  subject, and its outline is the straight edges of the mask. In the window, noise at
  strength 0.25 leaves raw noise in the area (F1): a low strength with that fill
  cannot work; the card now says so under 0.90 (seen in pass 17).
- Detail on a LoRA image gives a pale face: on an image made with a LoRA at 0.6 the
  redrawn face is paler, lower in contrast and hazier than the rest, with no seam (I3;
  the log says the LoRA is applied). On three people one face lost its stubble (I1).
  Things that are not faces being redrawn is the face detector of `roadmap.md` (the
  detailer).

## Low Priority

From QA pass 21 (2026-12-08, exe `28bdcd4`, `qa-report-21/report.md`, "Things not
expected").

- CONTROLNET card, a depth ControlNet with "Already a control image" (H1): the preview
  kept the image chosen before under another ControlNet, whole with black bars, until
  another image was chosen; a depth map chosen then was cut to the run's shape as it
  should be. Read on 2026-12-08: the preview is made again only when its key changes,
  and for an image given as it is the key had the file and the size, not whether the
  image is cut; the run builds its own spec from the card, so it should have used the
  cut image (not made in the pass).
  Written the same day: the cut is part of the key (`ImageGeneratorController.cpp`),
  no test (the key is the controller's; the rule of the cut is in the domain tests);
  built on Linux, the window not seen (`qa.md`).
- SIZE card (G1): right after 1536 × 1024 was typed on an SDXL model, the height field
  still with the focus, the label read `Square`
  (`shots\G1_sdxl_1536x1024_square.jpg`); it was right once the field was left.
  Read on 2026-12-08: the typed values are taken at Enter, at Tab after the height or
  at a click elsewhere, and until then the name and the lit ratio were those of the
  size still in effect (1024 × 1024).
  Written the same day: while a field is typed in, the name and the lit ratio are
  those of what the fields would give (`SettingsPanel::typedSize`, the rule Enter
  uses); no test, built on Linux, the window not seen (`qa.md`).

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

From QA pass 14 (2026-12-04); the report's own list is "Unexpected" in
`qa-report-14/report.md`.

- The "a knight" chip under the Classic field was clipped (B3): the box ended on the
  last letter, with no room on the right.
  Read on 2026-12-08 from `qa-report-14/shots/B3_1.3.png` and from a capture of pass 21
  (`qa-report-21/shots/H2_q00.png`, exe `28bdcd4`: the chip `a knight standing in a
  castle hall` ends inside `hall`): not the row of pixels lost in the maximized window
  (the item above). The boxes were measured with a text set to size 10 for the
  compiled line under the field and not set back, the labels drawn at size 11: a tenth
  too narrow, on any model that shows the compiled line (SD 1.5), on Linux as well.
  The label with `×` looked right because its sign was measured as two characters.
  Written the same day: the size set back before the chips are drawn, the labels
  measured as UTF-8 (`SettingsPanel.cpp`); no test, built on Linux, the window not
  seen (`qa.md`).
