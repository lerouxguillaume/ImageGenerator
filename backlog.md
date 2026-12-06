# Backlog

Things to fix or to look at. Planned features are in `roadmap.md`. Things that are
built but not checked yet are in `qa.md`.

## High Priority

- SDXL overflows the 12 GB card, and a run after the first can be many times slower
  (QA pass 14, J10, 2026-12-04; looked at on Linux CUDA on 2026-12-05). On Windows:
  `juggernautXL_ragnarokBy` with the mid-size ControlNet and hires at 1152 px, run after
  a LoRA run, an Edit and an inpainting run in the same app, took 9.8 s per step in the
  first pass and 12.1 s in the hires pass (6.9 minutes for one image, no error); the
  same settings in a freshly started app: 0.43 and 0.61 s per step, the same image.
  On Linux, in the window (nested display), same model and ControlNet, 25 steps, hires
  1.1 in latent mode:
  - QA's sequence (ControlNet, + LoRA, Edit, inpaint, then hires): the four first runs
    at 0.43 to 0.45 s per step, then the hires pass at 3.59 s per step, against 0.60 as
    the first run of a fresh app. The base pass stayed normal here.
  - No LoRA, Edit or inpaint is needed: the same hires run repeated in a fresh app gave
    0.60, 1.10, 1.43, 1.74 s per step in one session and 0.61, 0.71, 0.75, 0.83 in
    another with nothing changed (Windows held about 200 MiB of the card the first
    time, about 90 the second). Two plain runs in between brought it back to 1.08.
  - Without ControlNet the hires pass is slow every time, 1.6 to 1.9 s per step: the
    text encoders (about 3.3 GB) stay on the card.
  - The card reads 11.8 of 12 GB before every run after the first, whatever is loaded,
    so that reading tells nothing. RAM is not involved.
  So it is not a leak nor one feature: the sessions keep what they took (ONNX Runtime's
  default CUDA options, `SdLoader.cpp`), the card is at its limit from the first run,
  and about a hundred MiB decide whether a pass spills into shared memory. Tried on
  2026-12-05 and not kept:
  - pools that grow by what is asked for (`arena_extend_strategy` 1) on all sessions:
    much worse, base pass 6.7 s per step on a fresh first run;
  - memory given back after each VAE and text encoder run
    (`memory.enable_memory_arena_shrinkage`): 0.60, 0.59, 0.60, 0.86 on the repeated
    hires run and 1.20 without ControlNet, a gain inside the noise between sessions.
  Done on 2026-12-05 (`2f10aee`): the text encoders are released after the text is
  encoded in every SDXL run, and a run with the same prompts as the last one loads
  nothing. Measured headless on Linux, the build of before against the new one, three
  fresh runs each (docs/00_overview/gpu_memory.md): the hires pass without ControlNet
  goes from 1.82 to 0.50 s per step, the card from 11.9 to 7.9 GB during the steps of a
  plain run; a run with a ControlNet does not change (it already released them). Still
  open, and the reason this item stays: the slowdown of runs made one after the other
  in the same app (QA's sequence, the repeated hires run with a ControlNet) was not
  measured again: it needs the window, a headless process makes one run. With the same
  prompts the encoders are no longer loaded again between those runs; whether that
  was what pushed the card over is not known.
  Not tried: a give-back on the UNet and the ControlNet between the two passes, a
  limit per session, the cuDNN workspace options on all sessions (they may change
  pixels: goldens). A test has to be repeated over several sessions: one session
  proves nothing.
  Measured again in the window on Linux on 2026-12-05 (evening, `3eae7ab`, after the
  text encoder release), `juggernautXL_ragnarokBy`, 25 steps, the same prompt each time:
  - the full-size pose ControlNet (`control_sdxl_openpose`), 1024 × 1024, four runs in
    a row: 1.8 s per step on the first (70 s), then 7.9 s per step on the three others
    (199 s each). One headless run: 1.7 s per step. This is the worst case seen;
  - the session stays slow afterwards: the mid canny ControlNet with hires 1.1, run
    right after, took 5.6 s per step in the first pass and 7.8 s in the second (256 s);
  - the same mid ControlNet with hires 1.1 in a fresh app, four runs: first pass 0.44 to
    0.46 s per step, hires pass 2.06, 1.96, 1.96, 1.95 s per step, 42 s per run. So the
    drift from run to run is gone (the encoders are not loaded again), but the hires
    pass is at 2 s per step from the first run;
  - SDXL Detail in the window: 11 s per face against 6 s headless, the decode of each
    face taking 5.3 s (0.4 s headless);
  - SD 1.5 is hit too in a long session (several sizes, Edits, one hires run): the card
    stays at 10 to 12 GB, the hires pass at 768 px took 2.3 s per step (0.22 s fresh)
    and every 512 × 512 run with a ControlNet 0.95 s per step (29 s per image, 9 s
    fresh);
  - the meter read 11.9 GB during the steps of a plain SDXL run at full speed (0.37 s
    per step, decode 0.4 s), where the headless measurement gave 7.9 GB.
  QA pass 16 on Windows (2026-12-06, exe `d9dd39e`, RTX 4070 SUPER 12 GB, in the window)
  gives the same picture, with these figures:
  - a plain SDXL run: the meter reads 11.7 to 11.8 GB during the steps of the second and
    third runs, at full speed (0.38 s per step, decode 0.6 s); the 8 GB of the headless
    measurement is never seen in the window, on Windows either;
  - late in a long session everything is about ten times slower: SDXL Detail at 116 s per
    face against 8 s in a fresh app, SD 1.5 with canny at 512 px 1.7 s per step against
    0.13, the SD 1.5 hires pass at 768 px 2.6 to 3.3 s per step. A restart brings it back;
  - new: after one run at a typed 1536 × 1024 (0.68 s per step, decode 10.3 s) the VAE
    decode of every 1024 px image stays at 6.7 to 8 s until the app is closed, against
    0.6 s before it. So the decoder keeps what it took for the large size;
  - the mid canny ControlNet with hires 1.1 at the end of the pass 14 sequence: first
    pass 0.59 s per step, hires pass 4.4 s, 95 s in all, no error;
  - the full-size pose ControlNet, four runs in a row in a fresh app: 0.59 s per step
    each, no slowdown (Linux gave 1.8 then 7.9).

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
  after seeing it in the window: a note on the CONTROLNET card when the run is few-step.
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
- An SDXL extension to 1536 × 1024 is at about 10 s per step (2026-12-06, Linux CUDA,
  `juggernautXL_ragnarokBy`, 1024 × 1024 and 512 px on the right, a fresh process): 188 s
  for 18 steps, against 0.66 s per step for a plain run at that size; the decode took
  10.7 s. The image is right. Not measured where the memory goes; very likely the card
  overflowing once the VAE encoder has run at that size too (the family of the High
  item, and of the SD 1.5 VAE encoder warmed up at 1024 × 1024 in image_size.md). To
  try: an Edit of a 1536 × 1024 image without an extension (if as slow, it is the size
  of an Edit, not outpainting), and the VAE encoder released before the steps.
- Large sizes are slow on 12 GB (2026-12-05, same runs): SD 1.5 at 1024 × 1024 is at
  1.6 s per step with a 16 s decode, 1024 × 576 has a 9 s decode, SDXL at 1536 × 1024 a
  10 s decode. They are allowed (the limits are the family's, not the card's). To
  decide: a warning on the SIZE card from the memory detected, as planned for the SDXL
  hires scale (`roadmap.md`, "GPU memory").
- The VAE decode of an SDXL hires image still runs with the card full (2026-12-05,
  Linux CUDA, hires 1.1 in latent mode, 1126 px): 5.9 s without ControlNet, 9.5 s with
  the mid-size one, where the decode of a plain 1024 px image is now 0.4 to 0.6 s (it
  was 8 s before the text encoders were released in every run, `2f10aee`). The card is
  at 11.9 GB when it starts: the UNet keeps what it took for the hires size. Not tried:
  giving that memory back before the decode. docs/00_overview/gpu_memory.md.
- `a knight BREAK a castle at night` gives a castle and no knight (QA pass 14, H3):
  three seeds on SD 1.5, one on SDXL. The count and the chunks are right (`6 tokens, 2
  chunks`, "a knight" then "a castle at night"). Looked at on Linux CUDA on 2026-12-05
  (`perfectdeliberate_v5SD15`, 25 steps, seeds 1, 2 and 3643773663820964516), knights
  out of three images: `a knight BREAK a castle at night` 0, `a knight, a castle at
  night` 2, `a castle at night BREAK a knight` 0, `a castle at night, a knight` 0.
  The two `BREAK` orders give the same image (0.4 to 1.1 on 255 apart on average): the
  UNet does not know the order of the chunks. So the knight is fragile in this prompt
  with or without `BREAK` (it only shows when it comes first in one chunk), and
  `BREAK` takes away that first place. Nothing points at the cutting or the encoding;
  what is not known is whether the reference gives the same (no PyTorch or A1111
  image was made). The check itself was a poor one: a prompt whose two subjects both
  show without `BREAK`, in either order, would say more.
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
  LoHa and LoKr are not applied; the log names them.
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

From QA pass 16 (2026-12-06, exe `d9dd39e`, `qa-report-16/report.md`, all sections run on
Windows). Two of its failures are fixed and wait in `qa.md` (the Recolour button, the
image not saved while a file dialog is open).

- The working directory moves while a file dialog is open (L1). On Windows the open-file
  dialog changes the working directory of the whole process until it closes
  (`OFN_NOCHANGEDIR` only puts it back at the end), and since 2026-12-06 the dialogs
  no longer stop the app. The output folder is now taken from the executable's folder
  (`gallery::absoluteOutputDir`). Still read or written relative to the working
  directory: `config.json`, `presets.json`, and the LoRA, upscaler, ControlNet and
  detector folders of the settings when they are relative. So a preset saved, the
  settings saved, or a generation started with that dialog open can go to, or look in,
  the wrong folder. Not seen by QA; follows from the code. To do: the same rule for
  those paths, or the dialog run where it cannot move the app's directory.
- An Edit with hires on applies hires on top of the source's size (K4): a 768 × 768
  source on SD 1.5 with hires 1.5 goes to 1152 × 1152 and runs out of GPU memory, while
  the SIZE card says "768 × 768, from the source image". With hires off the Edit is
  right. To decide: hires off in an Edit whose source is already larger than the
  model's own size (with a note on the card), or the final size shown on the SIZE card.
- The model list rebuilt from the folders loses an older import (M7):
  `animagineXLV31_v31`, a whole SDXL export from 2026-07-07 with no `*.complete` markers
  and no `import_source.json`, is not registered again and the log says nothing about
  it. Every `importedAt` is set to the day of the rebuild and the list comes back in
  alphabetical order, so the order of the model list changes. Cause, read in the code:
  `import_plan::finishedExports` only takes a folder that has `import_source.json`, and
  `rebuildFromFolders` stamps `utcNow()` on each. To do: also take a folder whose
  `model.json` is whole and whose `.onnx` files are there, date it from the folder, and
  log each folder left out.
- A second click on a "choose" button while its dialog is open sends the dialog behind
  the app's window (L1, J1): the window then looks blocked and nothing says a dialog is
  hidden. The same with the folder dialog of the settings window. Cause, read in the
  code: the dialogs have no owner window (`src/platform/FileDialogs.cpp`), so a click
  on the app puts the app in front. To decide: the dialog brought back to the front at
  that click, or the app's window as its owner (the dialog then stays above it, and
  the window takes no click until it closes, while it goes on drawing).
- The arrow keys do not move through the gallery (L4, pressed by hand; QA pass 13 had
  noted it). Nothing reads them: the gallery had Left / Right long ago and lost them in
  the rework of the window (`3479907`); only the text fields take the arrows now. So it
  is a feature to write, not a fault of this batch; the `qa.md` check assumed it.
- The import dialog's step marks are empty boxes on Windows (M1, M6): green for a done
  step, blue for the running one, no tick or cross drawn. Cause, read in the code: the
  marks are the characters `✓ ✗ ▶` (`ImportModelModal.cpp`), and the font the app takes
  on Windows is `arial.ttf`, which has none of them. To do: draw the three marks as
  shapes, so that no font is needed.
- Extending an image blends about 44 px of the source at the join (B1, D1, D2; the soft
  edge of an extension is 48 px). Sizes and placement are right and there is no hard
  line, but a new object that crosses that band comes out faded or cut (a vase, books,
  a step in a table's edge). With a painted mask in the same run a vertical line of
  tone shows in a wall at the join (D5).
- The fills of a painted area (B6, headless, an apple asked in a square mask): at 0.75
  a colour gives the subject in that tone; noise gives new content with a visible
  hatched grain; "surroundings" leaves a square patch. At 0.95 the four fills give the
  subject, and its outline is the straight edges of the mask. In the window, noise at
  strength 0.25 leaves raw noise in the area (F1): a low strength with that fill
  cannot work, and nothing says so.
- Detail redraws things that are not faces, and a LoRA image's face comes out pale:
  the windows of a farmhouse were read as a face (score 0.38) and redrawn (I5), and the
  same image gives "1 person, 5 body joints" to the pose detector (J4); the helmet of
  pass 14 had 0.51. On an image made with a LoRA at 0.6 the redrawn face is paler,
  lower in contrast and hazier than the rest, with no seam (I3; the log says the LoRA
  is applied). On three people one face lost its stubble (I1).

## Before a release

- The DirectML build is not supported for now (decided 2026-12-06). Only the CUDA build
  is tested: no QA pass has run a DirectML build, and it is left out of the passes.
  `scripts/build-windows.sh` without `--cuda` still makes one, and its code is still
  edited with the rest, compiled and never run: the processor fallback of the UNet now
  takes the same input list as the run on the card, and the ControlNet's session uses
  the UNet's options. Before the app is given to anyone without an NVIDIA card, make
  that build and run on it: an SD 1.5 generation; one with `--controlnet <folder>
  --control-image <edges.png>`; a run where the UNet fails on the card, to see the
  fallback to the processor (docs/10_pipeline/gpu_fallback.md); the window. Known
  limits: the VAE decoder and the SDXL UNet run on the processor.

## Low Priority

From QA pass 16 (2026-12-06, `qa-report-16/report.md`, "Unexpected").

- The Steps slider stops at 5: a 4-step LoRA cannot be run at 4 steps in the window (K7).
- The Edit strength slider shows 0.55 while the log says `strength=0.500000` (K2).
- "Unfinished export of this same file detected" is never shown when an import resumes
  (M4), in the dialog or in the logs; the resume itself works.
- A x2 upscale logs `Upscale done: 12 tiles, x4 -> 3072x2048` for a 1536 × 1024 file
  (G1). The Info SIZE row of an upscaled image keeps the size of its source (F4, G1).
- The CONTROLNET card showed "depth (1 of 3)" at start although `config.json` had the
  canny ControlNet saved (C7). Choosing an SD 1.5 model runs the depth detection again
  on the card's image (L5).
- The narrow window (716 px) with Info open: the picture is a strip of about 10 px and
  the gallery header overlaps ("GAL" and "221 images"). The `x` of the Info column
  clears the selection instead of only closing the column (N2).
- In grid view the "Nothing to detail" banner does not show (I5). After a batch with
  the contact sheet on, the last image is selected, not the sheet (H1). A long label of
  a sheet is cut at its start (H2).
- A file put in the output folder by another process shows in the gallery only after
  the next change of the gallery (I7, F).
- Extending on two sides that are not opposite (D3, SDXL 1024 × 1024, right and bottom
  at 512): the line reads "1216 × 1280 (the most this model takes)", so 192 px on the
  right and 256 below. That is the rule (a step off the side that adds the most until
  the pixels fit); to decide whether uneven sides are what is wanted.
- Recolour: a dark colour reads lighter than typed (`#1a2f6b` gives a periwinkle),
  because the lightness of the area is kept (F1). Detail right after a x4 upscale says
  "large enough already" (G1): expected, noted.
- A model folder with `vae_encoder.onnx` removed still has `vae_encoder=yes` in its
  `model.json`; the run refuses it with the right message (A5).
- The size buttons read 1:1, 2:3, 3:2, 9:16 and 16:9 and the card's buttons "Other
  image..." and "Use selected": `qa.md` and the QA prompt used older names (C2, C6).

From QA pass 15 (2026-12-05, exe `bbf74e8`, `qa-report-15/report.md`). The pass ran
the headless part only: the QA session could not get control of the window, so no
check in the window was run and those checks are still in `qa.md`. The prompt did not
list `--control-pose` / `--control-depth`, so the pose and depth checks (F4, F5, F8)
were not run headless either. The two larger findings are under Medium.

- Headless: a photo given with `--control-image` to a pose or depth ControlNet, without
  `--control-pose` / `--control-depth`, is used as the control image as is, with no
  warning. A warning would mean guessing the ControlNet's kind; not decided. Seen
  again in pass 16 (B15): the image does not take the pose.
- SDXL decode: 1.0 s at 1024 × 1024 against 0.33 s at the other 1-megapixel sizes
  (832 × 1216, 1216 × 832, 768 × 1344, 1344 × 768), on Windows, in every square run of
  the pass. Not looked at. Pass 16 (B17): 1143 ms against 338 ms.

From QA pass 14 (2026-12-04); the report's own list is "Unexpected" in
`qa-report-14/report.md`.

- Info: the MODEL row loses its underscore (`perfectdeliberate  v5SD15`) at some
  positions, seen with a NEGATIVE block above it in a 1920 x 1009 window (B2); the
  LORA row of the same column is right. Texts are already drawn on whole pixels (the
  fix after pass 13), so that was not the cause. Cause not found.
- With a LoRA and an 83-token prompt on SD 1.5 the LoRA's subject did not show, where
  it shows with a short prompt (H6). The LoRA is applied (the image changes); the same
  prompt without it has no such subject either. One prompt only.
- ControlNet card: the edge preview is very noisy on fur or carpet (E1).
- The "a knight" chip under the Classic field was clipped (B3). Not explained: the
  chips are kept to two rows on purpose and a chip wider than the card is drawn past
  its edge, but this one is short. The capture has to be looked at.
- Detailer: on an image of three knights one helmet was taken for a face (score 0.51)
  and redrawn.
- Live preview on SDXL: the colours are greyer than the final image (the composition
  is right).
