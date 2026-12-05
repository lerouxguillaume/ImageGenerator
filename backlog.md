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
  Not tried: releasing the text encoders after the text is encoded in every SDXL run
  (the item below; it frees 3.3 GB where the rest moved megabytes), the same give-back
  on the UNet and the ControlNet between the two passes, a limit per session, the
  cuDNN workspace options on all sessions (they may change pixels: goldens). A test
  has to be repeated over several sessions: one session proves nothing. Logs of the
  day were in the scratchpad and are not kept.

## Medium Priority

- Hires with ControlNet is slow above about 640 px on a 12 GB card (2026-12-04, SD 1.5):
  2.8 s per step of the hires pass at 768 px in pixel mode, against 0.28 s without
  ControlNet; 0.9 s in latent mode; 0.2 s at 640 px. The image is right. The card reads
  full during the pass, so memory is the likely cause; two settings on the ControlNet's
  session changed nothing. What was measured and what was not tried:
  docs/10_pipeline/controlnet.md, "Open".
- The VAE decode of a plain SDXL image takes 8 s on a 12 GB card, against 1.2 s when
  the text encoders are not on the card (2026-12-04, Linux CUDA, 1024 px: 7.96 s in a
  plain run, 1.24 s in a run with the mid-size ControlNet, which releases them; 7.7 s
  again with the full-size ControlNet, which fills the card as much). The card is full
  (11.9 of 12.3 GB) when the decode starts, so it runs in overflow. Releasing the text
  encoders after the text is encoded in every SDXL run would cost about 3 s at the
  next run (they are loaded again) and save about 6.7 s per image; with the same
  prompt run again, the text would not even need encoding. Not tried on a plain run.
  docs/00_overview/gpu_memory.md. The same on Windows (QA pass 14, J4): 7.0 s in a
  plain run, 1.4 s with the mid-size ControlNet. Related (J8): a run with an SDXL
  ControlNet after another one releases the ControlNet and loads the text encoders
  again each time (2 to 3.5 s), even when the prompt and the LoRAs have not changed;
  keeping the encoded text of the last run would avoid both.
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

## Low Priority

- On a re-import of a ControlNet the "exists / replaced" message was never seen in the
  import dialog (QA pass 14, C6, captures every 2 s). Not looked at.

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
- The chip under the Classic field shows "castle 1.2×" for a weight of 1.25, and long
  prompts show their first two parts only (B3).
- A headless run started while the window app is open writes no log of its own to the
  usual file (A2). During a cancel in the hires pass the step shown in the window and
  the one in the log differ (A3).
