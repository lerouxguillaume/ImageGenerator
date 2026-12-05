# Backlog

Things to fix or to look at. Planned features are in `roadmap.md`. Things that are
built but not checked yet are in `qa.md`.

## High Priority

- SDXL steps at 10 to 12 s in a long session on Windows (QA pass 14, J10, 2026-12-04):
  `juggernautXL_ragnarokBy` with the mid-size ControlNet and hires at 1152 px, run after
  a LoRA run, an Edit and an inpainting run in the same app, took 9.8 s per step in the
  first pass and 12.1 s in the hires pass (6.9 minutes for one image, no error). The
  same settings and seed in a freshly started app: 0.43 and 0.61 s per step, the same
  image. From the log (`qa-report-14/logs/session7_J10.log`): the first pass is slow
  from its first step (about 5 s per UNet call); the inpainting run one minute earlier,
  same model and ControlNet, ran at 0.43 s per step; nothing is loaded between the two
  except the usual text encoders and ControlNet; the card reads 11.8 of 12.0 GB at the
  start of every run of that session. The 6.7 GB of shared GPU memory the report gives
  was read the same after the fast run, so it does not tell the two apart. Cause not
  found; not reproduced. A headless run is one process per run, so it has to be
  reproduced in the window.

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
- Edit or inpainting on an image larger than the model's size gives an image at the
  model's size (QA pass 14, H7: a 768 px hires image comes back at 512 px). It is what
  docs/10_pipeline/inpainting.md says, but the result is then no longer the source
  with only the masked part changed.
- The import dialog cannot be left while an import runs: Close does nothing (QA pass
  14, C6), so nothing can be generated during an import. To decide whether that is
  wanted. On a re-import of a ControlNet the "exists / replaced" message was never
  seen in the dialog (captures every 2 s).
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

From QA pass 14 (2026-12-04); the report's own list is "Unexpected" in
`qa-report-14/report.md`.

- Info: the MODEL row loses its underscore (`perfectdeliberate  v5SD15`) at some
  positions, seen with a NEGATIVE block above it in a 1920 x 1009 window (B2); the
  LORA row of the same column is right. Texts are already drawn on whole pixels (the
  fix after pass 13), so that was not the cause. Cause not found.
- At the narrowest width the action bar has three rows of two buttons, not two of
  three, and the caption under the image is cut ("512 x 5") (B1). All buttons work.
- The `×` on the image also drops the editing source and its mask (F3).
- The progress bar of an Edit or an inpainting run stops where the steps stop (about
  75 % at strength 0.75) before "Decoding image..." (F7).
- Info cuts a long prompt after six lines with "..." (H4); the whole prompt can only be
  read in the field after Reuse.
- The token count of the card and the log's differ by one at times (85 / 86, 82 / 83)
  (H1, H6). "The last 16 are not read" for 237 tokens where 237 - 225 = 12: the chunks
  end at commas, so the figure is right but reads oddly.
- An SD 1.5 LoRA stays ticked after switching to an SDXL model: the list is not
  filtered by family (H6).
- With a LoRA and an 83-token prompt on SD 1.5 the LoRA's subject did not show, where
  it shows with a short prompt (H6). The LoRA is applied (the image changes); the same
  prompt without it has no such subject either. One prompt only.
- ControlNet card: at strength 0 the ControlNet still runs (same time per step) (E3);
  the "image not found" note of a preset stays in the bar after the preset is applied
  again successfully (E9); the edge preview is very noisy on fur or carpet (E1).
- The chip under the Classic field shows "castle 1.2×" for a weight of 1.25, and long
  prompts show their first two parts only (B3).
- The hires scale slider shows one decimal (1.125 reads 1.1), and a click on a slider's
  track does nothing, only a drag (J10).
- A headless run started while the window app is open writes no log of its own to the
  usual file (A2). During a cancel in the hires pass the step shown in the window and
  the one in the log differ (A3).
