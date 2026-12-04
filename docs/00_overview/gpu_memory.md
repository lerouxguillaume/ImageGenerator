# GPU memory detection

The app reads how much memory the graphics card has and how much is in use, shows it,
and offers a "does this fit" check. Status, 2026-12-04: the reading, the meter and the
log lines exist, and one decision is taken from it: the question asked before a hires run
in "Upscaler" mode. The other planned uses are in `roadmap.md`.

## The reading: `src/gpu/GpuMemoryMonitor.{hpp,cpp}`

- Source: NVIDIA's management library, the one `nvidia-smi` uses: `libnvidia-ml.so.1`
  on Linux (also looked for in `/usr/lib/wsl/lib/`, where WSL2 puts it), `nvml.dll` on
  Windows (`System32`, or the old `NVSMI` folder). It is loaded at run time, with the
  few entry points declared in our own code: no NVIDIA header, no build dependency, the
  same code in the CPU, CUDA and DirectML builds.
- `gpu::readGpuMemory()`: one reading, now. Never throws. No NVIDIA card, no library, or
  a failed call give `detected == false`; the reason is logged once
  (`GPU memory: not detected: ...`).
- `gpu::GpuMemoryMonitor`: a thread that reads once per second and keeps the last
  reading (`latest()`), so the thread that draws never waits on the driver. Owned by
  `ImageGeneratorController`.
- The figures are those of the **whole card, all programs together**. Under Windows and
  WSL the driver does not say what each program holds, so the app cannot tell its own
  share from another program's.
- `usedMb` is the library's "used", which counts the memory the driver reserves for
  itself (about 280 MiB on the dev box): it is that much higher than the "used" printed
  by `nvidia-smi`, while total and free are the same.
- The first card is read (index 0). On a machine with several cards this may not be the
  one the models run on: not handled.
- Not covered: cards that are not NVIDIA (DirectML on AMD / Intel). Windows has its own
  query for those; not written.

Checked on the Linux box (WSL2, RTX 4070 SUPER), CPU and CUDA builds, against
`nvidia-smi`: same name, total and free. Not run on Windows.

## The rules: `src/gpu/GpuMemory.{hpp,cpp}`

Headless, covered by `domain_tests`.

- `GpuMemory`: `detected`, `name`, `totalMb`, `usedMb`, `freeMb()`.
- `meterText()`: `GPU  3.2 / 12.0 GB` (MiB divided by 1024, one decimal), or
  `GPU memory: not detected`.
- `levelOf()`: `Normal` under 75 % used, `Tight` from 75 %, `Full` from 90 %, `Unknown`
  when nothing is detected.
- `describe()`: `NVIDIA GeForce RTX 4070 SUPER, 3.2 of 12.0 GB used (8.8 GB free)`, for
  the log and the settings window.
- `fits(memory, neededMb, marginMb = 512)`: `Yes` when the free memory covers the need
  plus the margin, `No` otherwise, `Unknown` when nothing is detected. No caller yet.
- `fitsBeside(memory, otherUsedMb, modelMb, neededMb, marginMb = 512)`: the same
  question before a run that loads or already holds an SD model. It works from the
  card's total, not from the reading of the moment:
  `total - other - model - needed >= margin`. `kSd15ModelMb` = 5500 and `kSdxlModelMb`
  = 11500 are the estimates for the model, rough figures from the 12 GB dev card.
  Caller: `ImageGeneratorController::launchGeneration`, for the hires mode "Upscaler"
  (docs/10_pipeline/upscaler.md). `otherUsedMb` is what the card held the last time no
  image model of ours was loaded (`gpuOtherUsedMb_`, refreshed in `update()` through
  `sd::noModelLoaded()`); a loaded LLM counts as "other".

## Where it shows

- **Top bar** (`MenuBar::gpuMemory`, set each frame by the controller): the meter text
  and a 64 px bar, left of the Save / Settings buttons. Bar colour: green, the theme's
  orange from 75 %, red from 90 %. When the window is too narrow to keep clear of the
  title, the bar goes first, then the whole meter. Not detected: the text alone, muted.
- **Settings window**: one line bottom left, `GPU: <describe()>`, as read when the
  window was opened.
- **Log**: `GPU memory: ...` when the generator screen is created, and
  `GPU memory at the start of the generation: ...` / `... of the upscale: ...`.
- **Headless**: `./image_generator --headless-gpu-info` prints the description and the
  raw figures; exit code 1 when nothing is detected.

## What the figures mean in practice (12 GB card, 2026-12-04)

- An SDXL generation alone peaks at 11.9 of 12.3 GB. Where it goes (Linux CUDA,
  `juggernautXL_ragnarokBy`, 1024 px, read once per half second, 2026-12-04): CUDA and
  the small text encoder 1.4 GB, the UNet's weights 5.1, the two VAE halves 0.3, the
  large text encoder (OpenCLIP-G, fp32) 3.1, the UNet's working memory, taken at its
  warm-up, 2.0. The figure is then flat until the end of the run. The text encoders are
  about 3.3 GB that are used for under 0.1 s: a run with an SDXL ControlNet releases
  them for the steps (docs/10_pipeline/controlnet.md, "SDXL").
- When the card overflows on Windows / WSL nothing fails: the memory spills into shared
  memory and the work crawls (docs/10_pipeline/upscaler.md). A reading above 90 % is the
  sign to look for.
- The free memory at the click on Generate is not the free memory during the run: the
  SD model is loaded, or grows, afterwards. A check made before a run has to subtract an
  estimate for what the run itself will take.
