# Backlog

Things to fix or to look at. Planned features are in `roadmap.md`.

## High Priority

Nothing at the moment.

## Medium Priority

- VRAM-aware SDXL hires: warn/limit instead of OOM-mid-run.
  SDXL hires at 1.5× (1536px) OOMs the VAE decode on a ~12 GB card — in-app the UNet session's
  CUDA arena stays resident, leaving no room for the mid-block self-attention buffer (O(N²),
  ~2.7 GB at 1536px). Today the user gets a clear "out of GPU memory" error only *after* sitting
  through the (slow, high-res) hires denoise. Improve the UX: surface the VRAM limitation in the
  SettingsPanel hires controls (e.g. a note that high scales need lots of VRAM, or a soft cap
  derived from detected VRAM), so the failure is explained up front rather than discovered
  mid-run. The heavier structural fix — tiled VAE decode (`VaeDecodeStrategy` stub in `SdVae.cpp`)
  so large decodes never allocate one giant attention buffer — would remove the ceiling entirely;
  pair it with the arena-shrinkage option (release the UNet arena before decode) if pursued.
  The same decode already spills at 1024 without hires (QA pass 5, D1: 5.5 GB of shared GPU
  memory during the 7.6 s decode, dedicated peak 11,958 of 12,282 MiB).
  In Pixel mode at 1.5× the failure is in the VAE *encoder* (QA pass 12, H6:
  `/encoder/mid_block/attentions.0/Softmax`, a 2.7 GB request, about 19 s after the first
  pass and before any second-pass step), so tiling has to cover the encode as well. The app
  survives it: the error text is the expected one, and generating, changing model, Enhance
  and closing all work afterwards (twice).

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

- An import peaks at 13.6 GB of memory for SD 1.5 and 22.9 GB for SDXL, mostly paged (QA passes 9 and 10); not investigated, kept as a note by decision of 2026-12-03.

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

- Small findings of QA pass 12, not investigated.
  - The import dialog showed "~14:35 left" at 0:17 for an import that took 1:15.
  - Started from PowerShell, the console prints σ, — and → garbled (`¤â`, `Ô Çö`); the
    log file is right.
  - A cancelled re-import leaves `<id>.staging/` on disk until the same file is imported
    again (it is what a resume reuses); nothing removes it otherwise.
  - After an SDXL generation about 5.7 GB of shared GPU memory stays in use next to
    11.9 GB dedicated (I2, as in QA pass 6); both are released when Enhance unloads the
    model (553 MB / 169 MB left). To decide whether anything is done about it.
- Not verified yet.
  Import:
  - No venv has been built from the pinned package file from scratch, and wheels for
    Python 3.10 / 3.11 are unchecked.
  - The wrapped failure reason and log path of the import dialog, and the short
    certificate message: no failure long enough to wrap and no certificate error so far.
  - The failure path of `check_external_data_layout` (an import whose weight file is
    damaged must fail) has not run on Windows: nothing was damaged in QA pass 10.
  - A model imported before fingerprints is replaced once by a different file of the
    same name.
  Generation:
  - The SDXL second text encoder's padding (id 0) was compared before / after in the
    app, never with a PyTorch reference (a diffusers SDXL run needs about 14 GB of RAM).
  - Under WSL2 one out-of-memory run in five failed with a raw ONNX Runtime message
    (`Non-zero status code returned while running Conv node ...
    /decoder/up_blocks.3/resnets.0 ...`) instead of "Out of GPU memory": the text was not
    captured, so the wording that should be recognised is not known. On Windows the two
    runs of QA pass 12 gave the expected text.
  - The Windows build is deterministic (same bytes on two runs, and the same as QA pass
    10 for SD 1.5) but does not give the bytes of the Linux CUDA goldens (QA pass 12,
    F4), so the goldens say nothing about Windows.
- Small findings of QA pass 4, not investigated.
  - `import_source.json` stores a negative `mtime` (`-4662690312`). Left as is on purpose:
    it is stable, and changing the clock would make every model imported so far look like
    a different file on its next re-import.
