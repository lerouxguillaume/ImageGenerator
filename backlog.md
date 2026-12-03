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

- One out-of-memory failure is not recognised as such.
  Under WSL2 one out-of-memory run in five failed with a raw ONNX Runtime message
  (`Non-zero status code returned while running Conv node ...
  /decoder/up_blocks.3/resnets.0 ...`) instead of "Out of GPU memory": the text was not
  captured, so the wording that should be recognised is not known. On Windows the two
  runs of QA pass 12 gave the expected text.

- Not verified yet.
  - Started from PowerShell, the log lines printed σ, — and → garbled (QA pass 12, H4).
    The console is set to UTF-8 while the app runs since 2026-12-03 (`main.cpp`): to see
    in a PowerShell window, and that the shell's own output is normal after the app
    closes.
  - Import dialog, changed 2026-12-03, never seen in the window: no "time left" any
    more, and a lighter band sweeps the filled part of the bar while an import runs. To
    look at on Windows: is the band visible on the blue fill, and not distracting.
  - Staging directories of unfinished re-imports are deleted at app start since
    2026-12-03 (domain test only): to see once on Windows, where one is on the share
    (`realisticVisionV60B1_v51VAE.staging`), with its log line.
  - Seed field, fixed 2026-12-03 after QA pass 12 (G6, G8), built on Linux only, to see
    in the window: a locked seed of `-5` gives a random seed and the switch goes off; an
    emptied seed field shows its `auto` hint after a click anywhere else (image, empty
    panel area, lock switch).
  - No venv has been built from the pinned package file from scratch, and wheels for
    Python 3.10 / 3.11 are unchecked.
  - The failure path of `check_external_data_layout` (an import whose weight file is
    damaged must fail) has not run: nothing was damaged in QA pass 10.
