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

- CONTROLNET card: the photo button is matched to the ControlNet only when `Type` is
  clicked (2026-12-05, window on Linux; `SettingsPanel.cpp`, the `methodForNet` call).
  Card turned on with a depth ControlNet first in the list: the button reads "Photo:
  detect its edges" and the preview shows edges. After a switch from an SD 1.5 model
  with a pose ControlNet to an SDXL model: `Type` reads `canny` and the button "Photo:
  detect the pose", with a skeleton. A Generate at that moment gives the ControlNet an
  image it was not trained on. Cycling `Type` puts it right.
- The Lightning LoRA with a painted mask fills the area with flat grey (2026-12-05,
  headless, `juggernautXL_ragnarokBy` + `sdxl_lightning_4step_lora`, Euler, SGM
  uniform, 4 steps, CFG 1, strength 0.9, default fill). The same LoRA with an Edit, with
  hires or alone gives a clean image; the LCM LoRA on SD 1.5 with a mask too. Not
  looked at: more steps, another strength, "surroundings".

## Low Priority

From QA pass 15 (2026-12-05, exe `bbf74e8`, `qa-report-15/report.md`). The pass ran
the headless part only: the QA session could not get control of the window, so no
check in the window was run and those checks are still in `qa.md`. The prompt did not
list `--control-pose` / `--control-depth`, so the pose and depth checks (F4, F5, F8)
were not run headless either. The two larger findings are under Medium.

- Headless: a second `--lora` on the command line is dropped without a message (one
  LoRA is taken, by design). To do: stop the run with a line that says so.
- Headless: a photo given with `--control-image` to a pose or depth ControlNet, without
  `--control-pose` / `--control-depth`, is used as the control image as is, with no
  warning. A warning would mean guessing the ControlNet's kind; not decided.
- SDXL decode: 1.0 s at 1024 × 1024 against 0.33 s at the other 1-megapixel sizes
  (832 × 1216, 1216 × 832, 768 × 1344, 1344 × 768), on Windows, in every square run of
  the pass. Not looked at.
- No `Detectors: ...` line in the log 10 s after the window starts (A3). It is written
  with the `ControlNet: ...` line when the generator screen is first shown
  (`ImageGeneratorController::update()`), and the log was copied from the menu, so this
  is probably not a fault. To confirm in the window.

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
- Cancel: `Denoising cancelled: N of M steps of this pass done` is written only when the
  cancel is seen between two steps (`SdDenoise.cpp`). A cancel that lands during a UNet
  run, three of four on 2026-12-05, writes only `Generation cancelled mid-step (ORT
  terminated)`, so the count is not in the log.
- Info: the SOURCE row of an inpainting run over its surroundings is cut (`strength 0.8,
  inpainted over its surr…`) in a 1400 px window.
- Sliders: with the handle at an end of the track, a press on the half of the handle
  that is past the track does nothing (the press is tested on the track's rectangle,
  `SettingsPanel.cpp`).
- A preset saved without a ControlNet leaves the CONTROLNET card on with its image when
  it is applied; the card also comes back on at the next start. A Generate then failed
  on "No pose found" from a card that was scrolled out of view. To decide: whether
  such a preset turns the card off.
- CONTROLNET card: a control photo that has not the shape of the image is stretched
  to it (a square photo of people with the Wide size gives wide people).
- Detailer: on an image of three knights one helmet was taken for a face (score 0.51)
  and redrawn.
- Live preview on SDXL: the colours are greyer than the final image (the composition
  is right).
- The gallery is not read again when coming back from the menu: a file added to the
  output folder shows after the next generation.
- Linux: an empty box (missing glyph) starts the compiled-prompt line under the
  Positive field.
