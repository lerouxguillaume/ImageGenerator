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
  warm-up, 2.0. That is the peak of the load. The text encoders are about 3.3 GB that
  are used for under 0.1 s: since 2026-12-05 every SDXL run on CUDA releases them once
  the text is encoded (docs/10_pipeline/pipeline_orchestration.md, "Text encoding: the
  text of the last run is kept"), so the card goes back to 7.9 GB for the steps of a
  plain run. Measured on 2026-12-05 on the same box, the build of before the change
  against the new one, three fresh runs each, the two alternating, the same image file
  in each pair:

  | Run (`juggernautXL_ragnarokBy`) | Before | After |
  |---|---|---|
  | Plain, 1024 px, 20 steps: per step | 349 to 352 ms | 347 to 354 ms |
  | Plain: VAE decode | 7.6 to 7.9 s | 0.4 to 0.6 s |
  | Plain: card during the steps | 11.9 GB | 7.9 GB |
  | Hires 1.1 latent (1126 px), 25 steps: per step of the hires pass | 1.82 s | 0.49 to 0.51 s |
  | Hires 1.1 latent: VAE decode | 9.5 s | 5.8 to 5.9 s |
  | Mid ControlNet + hires 1.1 latent, 3 images in one run: per step of the hires pass | 0.57 s | 0.57 s |
  | Mid ControlNet + hires 1.1 latent: VAE decode | 9.4 to 9.6 s | 9.4 to 9.5 s |

  A run with a ControlNet already released the encoders, so it does not change. The
  card is at 10.9 GB during a hires pass without ControlNet and full (11.9 GB) at its
  decode and during a hires pass with the ControlNet: those decodes still overflow.
  `kSdxlModelMb` (11500) is still right for the load itself, which peaks before the
  release. Not measured: runs one after the other in the window (the headless mode
  makes one run per process), and Windows.
- One pool for the sessions (since 2026-12-07, CUDA build): every session of a model
  (the two text encoders, the UNet on both load paths, the VAE decoder and encoder, the
  ControlNet) takes its card memory from one pool registered on the model's `Ort::Env`
  (`SdLoader.cpp`, `loadModels`: `CreateAndRegisterAllocatorV2("CUDAExecutionProvider",
  MemoryInfo("Cuda", OrtArenaAllocator, 0, OrtMemTypeDefault), {}, ArenaCfg(0, -1, -1,
  -1))` and `session.use_env_allocators` = 1 on `ctx.session_opts`, which all of them
  are made from or copied from). Before, each session had a pool of its own that only
  grew and that it kept: what one freed the others could not use, and the room a large
  run took stayed with whichever session had taken it (decodes of 5 to 10 s, runs at
  7 to 12 s per step; the attempts that moved the room between pools without sharing
  it are in `backlog.md` at `218c65f`, High item). Now what one session frees, the next takes: the
  text encoders' 3.3 GB once released, the decoder's working memory, the UNet's
  between two runs. The pool gives its free memory back to the driver twice per image:
  after the last decode (`decodeLatent(..., endOfImage)`) and after the VAE encode that
  starts a hires second pass (`encodeImage(..., beforeHiresPass)`). Those two VAE runs
  carry run options with only `memory.enable_memory_arena_shrinkage` = `gpu:0` (still
  not `ctx.run_opts`: a cancel does not reach the VAE); `ctx.sharedCudaPool` says the
  pool exists. Without it, the blocks a large run cut the pool into stayed for the next
  run and its second pass spilled (`backlog.md` at `92a54cf`, Medium items). What the pool cannot
  give back is what is in use, the weights first: the card reads about 3.9 GB after an
  SD 1.5 run, and up to the card's size during one. The pool goes with its `Ort::Env`
  when the model is unloaded. A load first unregisters a pool
  left on the env (ONNX Runtime has one env per process; an upscaler's or detector's
  `Ort::Env` alive at that moment would have kept the old one). The upscaler and the
  detectors (`SmallModel`) keep pools of their own. Measured on Linux on 2026-12-07
  with `--headless-sequence` (docs/90_debug/golden_harness.md), three files of SDXL
  runs, three sessions each: 283 / 256 / 280 s against 395 / 675 / 1022 s, no run
  slower; the figures are in `backlog.md` at `218c65f`, High item. Seen on Windows in
  QA pass 18 (2026-12-07; a LoRA, an Edit, an inpainting run, the hires Upscaler and
  Pixel modes on SDXL, Detail, Upscale, a change of model): decodes at 1024 px under
  1 s for a whole session, no run slower late than early. Not fixed by it: the first
  large pass of a process can still spill (last section; the SDXL 1536 × 1024 run at
  1.74 s per step on Windows).
- When the card overflows on Windows / WSL nothing fails: the memory spills into shared
  memory and the work crawls (docs/10_pipeline/upscaler.md). A reading above 90 % is the
  sign to look for. The reading alone does not tell a spill: a pass that spills and one
  that does not can both read 11.9 GB. The power does: about 180 to 190 W while the
  card computes, 52 to 62 W at "100 % busy" while it waits on spilled memory
  (`nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw -lms 200`).
- The spill is the driver's choice, not a lack of room (QA pass 19, 2026-12-07,
  Windows, 12 GB): with "CUDA - Sysmem Fallback Policy" set to "Prefer No Sysmem
  Fallback" for the exe in the NVIDIA Control Panel, the first SD 1.5 hires pass of a
  fresh app at 768 × 1152 ran at 0.98 s per step (7 to 10 with the driver's default),
  and canny at 768 × 512 with hires 1.5 at 1.76; neither ran out of memory. With it a
  run that does not fit fails with "Out of GPU memory" instead (SDXL Lightning hires
  1.1 and 1.5 did; the app recovers). Decided 2026-12-08: that setting is what the
  app recommends (the feature guide, "When something goes wrong"), as NVIDIA and the
  other Stable Diffusion tools do; the app does not cap its own memory (a cap on the
  shared pool stays an experiment in `roadmap.md`: the pass needs about the whole
  card, and a cap could make it fail where it only crawled).
- The free memory at the click on Generate is not the free memory during the run: the
  SD model is loaded, or grows, afterwards. A check made before a run has to subtract an
  estimate for what the run itself will take.

## ONNX Runtime settings measured and not kept (Linux, 12 GB card, 2026-12-07)

Measured with `--headless-sequence` against ONNX Runtime's defaults plus the shared
pool; nothing of them is in the code.

- The weights taken out of the graph's inputs at load (the exports keep them as inputs
  for the LoRA lookup by name; ONNX Runtime warns this "may prevent some of the graph
  optimizations"). SDXL UNet and VAE, 3 sessions: the same speed per step (0.36 s at
  1024) and per decode, the UNet's load 3 to 15 s longer, the app's RAM peak 5.2 GB
  against 1.8, and the pixels drift (same layout, details moved). The 3328 warnings
  of an SDXL run are only noise.
- The 140 copies from the CPU to the card in each SDXL UNet run (ONNX Runtime's
  "Memcpy nodes" warning): each attention's scale, one number computed from the
  tensor's shape on the CPU. At most about 4 % of a run on the CPU side, and the card
  is 97.7 % busy during the steps (sampled every 100 ms): making it a constant would
  gain nothing. The 1965 other operations placed on the CPU are size arithmetic and
  copy nothing.
- cuDNN's search for a convolution's method (`cudnn_conv_algo_search`): its first-run
  cost is about 0.6 s per size per process at SDXL 1024; not worth saving to disk
  (ONNX Runtime cannot anyway). `HEURISTIC`, and `cudnn_conv_use_max_workspace` = 0,
  change nothing on the case below.
- SD 1.5 hires 1.5 from 512 × 768 (second pass at 768 × 1152): the first hires pass of
  a process runs at 6.2 to 7.4 s per step, every later one at the same size at 0.43 to
  0.47 (decode 8.2 to 9.2 s against 3.6 to 4.3), with the same image. The same with a
  plain image made first, and in Latent mode. The slow pass is a spill (55 W at 100 %
  busy); the fast one reads the same 11.9 GB at 190 W. At that size the largest
  attention compares 13,824 positions over 8 heads (about 3 GB per score table in
  fp16), so the pass needs about the whole card, and where the driver places the
  pool's blocks the first time decides. No setting tried changes that.

