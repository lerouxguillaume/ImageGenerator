# Backlog

Things to fix or to look at. Planned features are in `roadmap.md`. Things that are
built but not checked yet are in `qa.md`.

## High Priority

Nothing at the moment.

## Medium Priority

- Hires with ControlNet is slow above about 640 px on a 12 GB card (2026-12-04, SD 1.5):
  2.8 s per step of the hires pass at 768 px in pixel mode, against 0.28 s without
  ControlNet; 0.9 s in latent mode; 0.2 s at 640 px. The image is right. The card reads
  full during the pass, so memory is the likely cause; two settings on the ControlNet's
  session changed nothing. What was measured and what was not tried:
  docs/10_pipeline/controlnet.md, "Open".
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

Nothing at the moment.
