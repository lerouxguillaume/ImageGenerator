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
- A ControlNet at full strength flattens a few-step image (QA pass 15, E5; reproduced on
  Linux CUDA, 2026-12-05): `juggernautXL_ragnarokBy` with the Lightning 4-step LoRA,
  Euler / SGM uniform, 4 steps, `control_sdxl_canny_mid`, `a house`, seed 42. At CFG 1
  and strength 1.0 the image is an even textured surface with the lines barely embossed
  (final latent within ±1.7, against ±2.6 without ControlNet); at 0.75 a house in grey
  sepia; at 0.5 a normal house in colour. CFG 2 at strength 1.0 gives a grey house, and
  the full-size `control_sdxl_canny` a flat beige with the lines only. So the one UNet
  run per step feeds the ControlNet correctly (0.5 is right) and the strength is what
  flattens. Not checked: what a reference implementation gives at strength 1.0 with
  this LoRA, the pose and depth ControlNets, the Lightning model without the LoRA, the
  LCM LoRA on SD 1.5 (QA's canny run there gave a house "like flat paper"). To decide
  Decided 2026-12-06, not run: first the same case in diffusers at strength 1.0 and 0.5
  (the reference). Flat there too: a note on the CONTROLNET card when a ControlNet is
  on with few steps and a high strength ("try a strength near 0.5"). A proper house
  there: a fault in the app's run, to look for.
  Run on 2026-12-07 (`scripts/golden/pytorch_reference_sdxl.py --lora --sampler euler`,
  the LoRA merged by hand, trailing timesteps 999/749/499/249): at strength 1.0 the
  reference's four steps follow the app's (final latent −1.67 … 1.69 against −1.68 …
  1.66, means −0.032 / −0.033; the app at 0.5: −2.02 … 1.82). The reference's decode
  was not reached (Claude Code stopped the run, the machine short of memory), so no
  reference image. Very likely flat there too: the card note is what is left, unless
  the decoded image says otherwise (one reference run at 1.0, about 12 GB, alone).
  Written on 2026-12-08: the card's note, at 8 steps or fewer with a strength above
  0.5 ("Few steps: try a strength near 0.5"; `controlnet::fewStepsNote`), seen in the
  window in QA pass 20 (F1). The reference image is still not decoded.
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
- Hires with an SDXL ControlNet (QA pass 14, J10): with a prompt that names something
  else than the control image (a lighthouse on the outline of a cat), the hires pass at
  1152 px turns the subject into a see-through shape with green and red lines along the
  edges; the image without hires, same seed, has a solid subject (and already some red
  lines). The hires pass enlarges the edge image, it does not detect the edges again.
  One image only; not tried with a prompt that agrees with the control image.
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

- The Lightning LoRA with a painted mask fills the area with flat grey (2026-12-05,
  headless, `juggernautXL_ragnarokBy` + `sdxl_lightning_4step_lora`, Euler, SGM
  uniform, 4 steps, CFG 1, strength 0.9, default fill). The same LoRA with an Edit, with
  hires or alone gives a clean image; the LCM LoRA on SD 1.5 with a mask too. Not
  looked at: more steps, another strength, "surroundings".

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
  feather 32 gave a clean image (an agave in a blue pot), where the item above found
  flat grey with the default edge on 2026-12-05; the default edge was not run again.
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

From QA pass 20 (2026-12-08, exe `6931f6d`, `qa-report-20/report.md`, all sections run
on Windows but one check).

- A broken `config.json` read from its `.bak` stays broken on the disk (E1): the values
  come back (model, LoRA folder, LLM), but nothing saves the file unless a setting
  changes, so after closing it is still the broken one and the ERROR line comes at
  every start. `AppConfig::load` counted on "the next save".
  Written on 2026-12-08, domain tests only: the values are saved right after such a
  read. To see on Windows (`qa.md`).
- A `--headless-sequence` file that starts with a UTF-8 BOM (B1): the first option of
  line 1 (`--model`) is ignored without a message and the run fails on `model file not
  found: models\text_encoder.onnx`. PowerShell's `Set-Content -Encoding utf8` writes
  one.
  Written on 2026-12-08, domain tests only: the mark at the start of a line is
  skipped (`splitLine`). To see on Windows (`qa.md`).
- The Arch row of the import dialog is filled only once Import runs (G3): until then
  it reads `Auto-detected from file on import` for any file, so the LoRA line written
  on 2026-12-08 shows after the refusal, not at Browse.
  Written on 2026-12-08: the header is read when the file is chosen (the controller,
  on the window's thread; not timed on a large file) and the row shows it at once; the
  row's text in the domain tests (`import_plan::archRow`), the window not seen
  (`qa.md`).
- The REGIONS card (D1): from `3 columns` back to `Left | Right`, Right takes the
  Middle text and the Right text is hidden until three columns are back (Left and
  Right kept would be expected).
  Written on 2026-12-08: a layout of two parts shows the first and the last text, the
  middle one is put aside and comes back (`region::withLayout`, domain tests; the
  window not seen, `qa.md`). The chosen layout button, which the pass found like the
  two others, is lit in gold text as every chosen button of the app is: left as it is.
- Two messages for a bad `--region` do not name the flag (A7): `region left 0.6 to
  0.4, top 0 to 1: a: each side is at least 0.05 of the image's (…)`, which also stops
  on "the image's", and `regions: 5 given, 4 at most`.
  Written on 2026-12-08, domain tests only: `--region: region left 0.6 to 0.4, … of the
  image (left before right, top before bottom)` and `--region: 5 regions given, 4 at
  most` (`headless::checkRegions`). To see on Windows (`qa.md`).
- `--headless-info` does not say that a depth photo was cut to the run's shape (B2):
  the CONTROL row reads `control_v11f1p_sd15_depth, strength 1, depth of
  knight_512.png` while the PNG has `"depthCrop":true`. The Info column of the window
  was not looked at.
  Written on 2026-12-08, domain tests only: the row ends with `, cut to the image's
  shape`, in `--headless-info` and in the Info column (the same rows); an image of
  before, with bars, reads as it did. To see on Windows (`qa.md`).
- `--headless-info` on an image with regions (A6): the weight of `--region-base` is
  written on the first region's row (`left half (the prompt alone at 0.2): …`), though
  it is the whole image's; three columns read `0 to 33 % across, 0 to 100 % down`, not
  left, middle, right.
  Written on 2026-12-08, domain tests only: the weight has a row of its own after the
  regions (`everywhere: the prompt alone at 0.2`) and the three columns read `left
  third`, `middle third`, `right third`; the Info column has the same rows. To see on
  Windows (`qa.md`).
- From an SDXL model at a typed 1536 × 1024 to an SD 1.5 model, the size stays at
  1024 × 1024 "Custom" (F5), not a size of SD 1.5. Read on 2026-12-08: a size without a
  name was kept on purpose, then cut side by side to what SD 1.5 can run.
  Written the same day (`imagesize::fitFamily`, domain tests; the window not seen,
  `qa.md`): on a change of family by hand such a size goes to the new family's scale
  with its shape (768 × 512 here); from a preset or Reuse it is kept when it can be
  run, else brought inside the limits with its shape (docs/10_pipeline/image_size.md).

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
on Windows). The fixes written after it were seen in QA passes 18 to 20.

- A depth ControlNet with a square photo on a 3:2 or 2:3 size: the black bars of the
  control image come out as flat bands in the image (dark brown, beige), where canny
  fills them with scene (J3). Black is "far" for a depth ControlNet, so it draws
  nothing there. To decide: the photo cropped to the size in place of bars for depth,
  or the bars filled with the depth of the photo's edge.
  Decided 2026-12-08: cropped, for depth only, as other tools do by default. Written
  the same day (`controlnet::cropToShape`, domain tests; the generation data says
  `depthCrop`, an older image runs again with its bars). Seen in QA pass 20 (B2, F6):
  no flat band at 768 × 512 and 512 × 768, the preview cut to the shape, canny with its
  bars. Left: a depth map given as it is still gets bars (not decided); an older image
  run again was not checked (`qa.md`).
- Small, each seen once:
  - right after a start the Generate screen shows "(no models — import one from the
    menu)" and "GPU memory: not detected" for 20 to 35 s, then the models come.
    Read on 2026-12-08: the pass's log has nothing between the LLM ready and the
    model list, 28 s later; the list itself is a few small files, and the screen is
    drawn once, empty, before the first `update()` that fills it. Where that
    `update()` waits was not found by reading. The log now says when a screen opens,
    how long the model list took, and where the time of any frame of a second or more
    went (`Slow frame: … ms (update …, events …, draw …)`, `app.cpp`). QA pass 20,
    two starts: the list about 1 s after the click, `Model list read in 2 ms`, no
    `Slow frame:` line in any log. Not reproduced, cause unknown;
  - at the narrowest and lowest window the Info rows are cut after STEPS; the QA
    tool's wheel reaches nothing, so whether they scroll there was not seen;
  - with a chooser open, the `×` of the app's window does nothing and says nothing;
  - the log's paths mix `/` and `\` on Windows.

From QA pass 16 (2026-12-06, exe `d9dd39e`, `qa-report-16/report.md`, all sections run on
Windows).

- The model list rebuilt from the folders after a broken `registry.json` loses its dates
  and its order (M7): every `importedAt` is set to the day of the rebuild and the list
  comes back in alphabetical order. A rare repair.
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

From QA pass 20 (2026-12-08, `qa-report-20/report.md`, "Unexpected").

- The first Browse of the import dialog after a start opens on the last folder of the
  control image chooser of the session before (G2): the import chooser has no folder
  of its own until it is used, and Windows gives the app's last one. In a session each
  chooser keeps its own.
  Written on 2026-12-08: the folder of the file chosen is kept in `config.json`
  (`importDir`, saved when a file is chosen) and the first Browse of a session opens
  there; the config's read and write in the domain tests, the window not seen
  (`qa.md`).
- CONTROLNET card: once, with the rail scrolled to the bottom and the few-steps note
  just gone, the top of the `Edge detail` label was cut (F1, `shots\F1_steps9.png`).
  Looked at on 2026-12-08, the shot enlarged beside `F1_steps8.png`: the label is not
  under the button (the same gap as at 8 steps); the top one or two rows of pixels of
  its letters are missing, and `40%` on the same line is whole. Not the layout (the
  label is 7 px under the button at any scroll), not a text between two pixels (drawn
  on whole pixels), not the rail's clipped view (whole numbers). Cause not found. Very
  likely one fault with two items of pass 14 below, a row of pixels of some glyphs lost
  at some positions: the underscore of the MODEL row, the clipped "a knight" chip. To
  find it: the app in a window at such a position, a session of its own.

From QA pass 16 (2026-12-06, `qa-report-16/report.md`, "Unexpected").

- The Edit strength slider read 0.55 while the log said `strength=0.500000` and step
  12 of 25 (K2). Not explained by the code: the slider's text and the run take the same
  value, and 0.55 would start at step 11. The QA tool's clicks moved sliders more than
  once in that section; to look at again if it is seen by hand.
- After the ControlNet is turned on again in a session, its first 6 steps at about
  830 ms against 450, then 450 on their own (QA pass 18, E1 run 5; about 2.3 s once).
  Read in `qa-report-18/logs/session_E.log` on 2026-12-07: not the ControlNet's fresh
  load (runs 1 and 2 loaded it too and started at 445 ms), not the text encoders (off
  the card since run 2). Run 5 came right after an Edit and an inpaint, which ran the VAE
  encoder at 1024 px; a slowdown that ends by itself looks like the Windows driver moving
  memory, which the log cannot show. Not reproduced on Linux (a sequence Edit, inpaint,
  then ControlNet with hires would).

From QA pass 14 (2026-12-04); the report's own list is "Unexpected" in
`qa-report-14/report.md`.

- Info: the MODEL row loses its underscore (`perfectdeliberate  v5SD15`) at some
  positions, seen with a NEGATIVE block above it in a 1920 x 1009 window (B2); the
  LORA row of the same column is right. Texts are already drawn on whole pixels (the
  fix after pass 13), so that was not the cause. Cause not found. (The same fault as
  the `Edge detail` label of pass 20 above, very likely.)
- With a LoRA and an 83-token prompt on SD 1.5 the LoRA's subject did not show, where
  it shows with a short prompt (H6). The LoRA is applied (the image changes); the same
  prompt without it has no such subject either. One prompt only.
- ControlNet card: the edge preview is very noisy on fur or carpet (E1).
- The "a knight" chip under the Classic field was clipped (B3). Not explained: the
  chips are kept to two rows on purpose and a chip wider than the card is drawn past
  its edge, but this one is short. The capture has to be looked at. (Possibly the same
  fault as the `Edge detail` label of pass 20 above.)
- Live preview on SDXL: the colours are greyer than the final image (the composition
  is right).
