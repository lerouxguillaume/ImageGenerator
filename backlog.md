# Backlog

Things to fix or to look at. Planned features are in `roadmap.md`.

## High Priority

Nothing at the moment.

## Medium Priority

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

- Seed and LoRA-strength fields: three details left (QA pass 12, section G; the rest
  passes: typing, paste, Ctrl+A, mouse selection, lock on edit, strength in the log,
  clipping under the Generate strip).
  - Ctrl+Z in the LoRA strength field goes back to the starting value in one step, not
    edit by edit as in the seed field (G9).
  - A seed of `-5` is accepted and a random seed is used and shown, but the switch stays
    "Locked" on that random number, so the next run reuses it (G8).
  - The `auto — random each run` hint of an emptied seed field appears only once another
    text field takes the focus; a click on an empty area or on the image leaves the focus
    in the seed field (G6).

- A model id made from an accented file name is unreadable and can collide.
  (QA pass 12, H1; `import_plan::sanitizeId`) `toonyou_é.safetensors` gives the id and
  folder `toonyou___`: each byte of the UTF-8 character becomes `_`. Two different
  accented names of the same length give the same id. The import itself, the file picker,
  an accented output folder and the gallery all work on Windows.

- A cancelled re-import leaves `<id>.staging/` on disk.
  (QA pass 12, H3) The folder is what a resume reuses, and it goes when the same file is
  imported again; nothing removes it otherwise. To do: clean up the stale ones (decided
  2026-12-03; when and which ones is to be proposed).

- The import dialog's time estimate is far off.
  (QA pass 12) It showed "~14:35 left" at 0:17 for an import that took 1:15. Not looked
  at.

- Non-ASCII log characters print garbled in a PowerShell console.
  (QA pass 12, H4) σ, — and → come out as `¤â`, `Ô Çö`; the log file is right. Can only
  be checked on Windows.

- One out-of-memory failure is not recognised as such.
  Under WSL2 one out-of-memory run in five failed with a raw ONNX Runtime message
  (`Non-zero status code returned while running Conv node ...
  /decoder/up_blocks.3/resnets.0 ...`) instead of "Out of GPU memory": the text was not
  captured, so the wording that should be recognised is not known. On Windows the two
  runs of QA pass 12 gave the expected text.

- Not verified yet.
  - No venv has been built from the pinned package file from scratch, and wheels for
    Python 3.10 / 3.11 are unchecked.
  - The failure path of `check_external_data_layout` (an import whose weight file is
    damaged must fail) has not run: nothing was damaged in QA pass 10.
