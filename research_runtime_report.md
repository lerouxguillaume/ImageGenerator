# Report: the runtime for the generation

The question: keep ONNX Runtime for the generation, tuned properly, move it to PyTorch in
a Python process that the C++ app drives (`roadmap_engine.md`, branch `engine`), or use
something else? Researched on 2026-12-15. Web reading only: nothing was built or run. "Read
in the code" means the project's source at that date.

## The decision (with Guillaume, 2026-12-15)

**PyTorch, for control.** Speed is not the deciding factor.

- **PyTorch:** the loop is ours, and the inside of the model can be reached too: the
  attention, the layers a LoRA touches, what a ControlNet adds at each step. A new idea is
  a code change.
- **ONNX Runtime:** the loop is ours, but the model is a closed graph. A change inside it
  means a new export and the models imported again, and each new architecture needs an
  export of its own.
- **stable-diffusion.cpp:** the runner-up. We would get what its scripts expose; beyond
  that, we would patch someone else's C++. Its scripting layer is three weeks old.

Python on Windows is not an obstacle: the app already installs an environment with torch
there, for the import and the training.

Two rules follow:
- diffusers gives the models and reads the files; its ready-made pipelines are not used. The
  samplers, the noise, the regions and the hires passes stay ours.
- When a faster path would close the model up (compiling it, for one), the open one wins.

The engine is built after the merge of `qt` into `main`.

## The comparison

| | ONNX Runtime, tuned | PyTorch + diffusers, Python process | stable-diffusion.cpp |
|---|---|---|---|
| Community checkpoint | export per model, fragile | single file loaded | single file loaded |
| New architectures | our export work each time | a release around new models, about monthly since October | often day 0 (FLUX.3 Klein, Qwen-Image 2.1) |
| LoRA | our own injector | kohya, DoRA; no LoHa or LoKr for SD 1.5 / SDXL seen in its converter | kohya, LoHa, LoKr, several with strengths |
| ControlNet | exported | yes | SD 1.5 documented; SDXL and Union in the code, not in the README |
| Our samplers, noise, regions | yes, today | yes | should be possible in DGL, not proven |
| Speed, SDXL 1024 | 377 ms a step today, untuned | 238 ms (ours) | unknown; 0.66x ComfyUI in August 2025 |
| Cond and uncond in one batch | to build | yes | built in, not with a ControlNet |
| AMD on Windows | other providers, not looked into further | AMD's own wheels, some cards only | ROCm and Vulkan builds in each release |
| Windows download | 441 MB (CUDA 12) | 2.1 GB for torch alone | 423 MB + 537 MB of CUDA files |
| If it crashes | takes the app down | the app survives | takes the app down, unless put in a process |
| Main risk | exports | size, two languages | young API, one main author |

## Option by option

### ONNX Runtime, done properly
- **The tuning is real.** Its own table, SD 1.5 at 512, 50 steps, RTX 3060: 10.2 s for the
  fp16 baseline, 4.7 s with all the fusions. That table dates from versions 1.13 / 1.14.
- **It needs the graph rewritten after the export**, which our "clean export" rule refuses.
- **That tooling is marked deprecated**, with a pointer to `olive-recipes`, whose file list I
  could not read.
- **GroupNormalization still has no CUDA kernel.** A pull request adding one was opened on
  2026-12-11 (#34507). It says a VAE decoder grows from 170 to 1160 nodes without it, which
  fits our slow decode and the memory it takes.
- **Our wrong images at head size 160 have a likely cause.** #34495, opened 2026-12-10, fixes
  a buffer sized for 160 and used as 192, in "split-KV" attention. Whether our case goes
  through that path is not verified.
- **The contrib GroupNorm has a fault too**: NaN on constant or high-offset groups (#34568,
  opened 2026-12-13). None of the three is merged.
- **The recent CUDA release notes** are almost all about language-model kernels.

### PyTorch + diffusers
- **The safest for correctness:** the reference most community models are tested against,
  and the only option we have measured.
- **Alive:** five minor releases from July to November 2026.
- **It moves under you:** 0.42 requires Python 3.11; 0.42.1 was a security fix in loading.
- **Packaging is proven:** ComfyUI Desktop and the InvokeAI launcher both install a Python
  environment with `uv`. Torch 2.15 for CUDA on Windows is a 2.1 GB download.
- **AMD on Windows:** AMD publishes its own wheels for the Radeon 7000 and 9000 series and
  some APUs. PyTorch's own ROCm 10.0 index had Linux wheels only.

### stable-diffusion.cpp
- **Alive:** builds every day, each with Windows files for CUDA, ROCm, Vulkan and CPU.
- **Fits the app:** a C interface, progress, previews, cancel, models kept loaded, memory
  budgets, our own tensors passed in.
- **DGL** describes a run as a script: predictors, sigmas, noise and masks are values. From
  its documentation, our noise can be passed in, and a one-step Euler to sigma 0 gives the
  denoised image, from which our samplers and the blend of regions can be written. That is
  my reading; no example of regional prompting exists in its docs.
- **DGL is very young:** added on 2026-11-22, version 0.0.0, "no compatibility guarantee".
  LoRA modes were already renamed once, on 2026-12-09.
- **Its speed on SDXL is not known today.** RTX 4090, SDXL 1024, August 2025: 4.96 it/s against 7.57
  for ComfyUI. Since then, faster than ComfyUI on Krea2 and equal at 1024 on Qwen-Image 2.1
  (October 2026, the author's figures), but for INT8 transformers. SDXL is mostly
  convolutions, so those gains may not carry over.
- **One main author:** 640 commits, the next contributor 107.
- **Known weak spots:** many open faults on Vulkan, Metal and ROCm, few on CUDA. The SDXL VAE
  needs its fp16-fix file or a scale option.

### Ruled out
- **TensorRT directly:** NVIDIA removed demoDiffusion from its repository in v11.3 (September
  2026). Engines are built per model and per card, with a limited range of sizes.
- **TensorRT RTX, Windows ML, MIGraphX, OpenVINO:** they run ONNX models, so the export
  stays. Windows ML downloads its providers on Windows 11 24H2 or later only. Not read further.
- **libtorch:** PyTorch's speed without diffusers: every architecture, LoRA format and
  checkpoint conversion would be ours to write in C++. Judged on that, not researched further.

## The risks at two to three years
- **ONNX Runtime:** each new architecture costs an export project; image faults get fixed slowly.
- **PyTorch:** upgrades of a large Python stack on users' machines; little risk of being abandoned.
- **stable-diffusion.cpp:** its author stops or breaks the API. The code is C++ we could pin
  and patch, but not maintain for new models.

## What it means for the plans
- **`roadmap_engine.md`:** stands. Control is to be written there as its main reason when
  the work starts; today it gives the limits of the export and of ONNX Runtime, then speed.
- **Step 5 of `roadmap_ui.md`:** unchanged.
- **Step 7, the Import screen:** designed for the PyTorch import, a .safetensors file in, a
  diffusers folder out, no ONNX export.

## What would reopen the choice
- AMD or Intel on Windows becoming a near goal: stable-diffusion.cpp ships builds for them.
- PyTorch or diffusers no longer maintained.

## Not verified
- Any 2026 speed of stable-diffusion.cpp for SDXL on CUDA, and its peak memory at 1536.
- That its SDXL ControlNet works: the code is there, the README says SD 1.5 only.
- Regions and our samplers in DGL, and the cost of compiling the script at each run.
- That #34495 is the cause of our wrong images.
- diffusers refusing LoHa / LoKr for SD 1.5 and SDXL: read in its conversion code, not tried.
  The app does not apply them today either.
- The full installed size of a Python environment, and which apps ship on ONNX Runtime for
  Stable Diffusion today.
- AMD's exact list of supported cards on Windows (from search summaries, not AMD's page).

## Sources
All read on 2026-12-15.
- stable-diffusion.cpp: [README](https://github.com/leejet/stable-diffusion.cpp),
  [DGL guide](https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/dgl.md),
  [LoRA](https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/models/lora.md),
  [releases](https://github.com/leejet/stable-diffusion.cpp/releases),
  [SDXL speed, #772](https://github.com/leejet/stable-diffusion.cpp/issues/772),
  [INT8 speed, #2235](https://github.com/leejet/stable-diffusion.cpp/pull/2235),
  [DGL added, #2396](https://github.com/leejet/stable-diffusion.cpp/pull/2396)
- ONNX Runtime: [CUDA kernels](https://github.com/microsoft/onnxruntime/blob/main/docs/OperatorKernels.md),
  [Stable Diffusion tooling](https://github.com/microsoft/onnxruntime/blob/main/onnxruntime/python/tools/transformers/models/stable_diffusion/README.md),
  [releases](https://github.com/microsoft/onnxruntime/releases),
  [#34495](https://github.com/microsoft/onnxruntime/pull/34495),
  [#34507](https://github.com/microsoft/onnxruntime/pull/34507),
  [#34568](https://github.com/microsoft/onnxruntime/pull/34568)
- PyTorch: [diffusers releases](https://github.com/huggingface/diffusers/releases),
  [its LoRA conversion](https://github.com/huggingface/diffusers/blob/main/src/diffusers/loaders/lora_conversion_utils.py),
  [CUDA wheels](https://download.pytorch.org/whl/cu132/torch/),
  [ROCm wheels](https://download.pytorch.org/whl/rocm10.0/torch/),
  [AMD on Windows](https://rocm.blogs.amd.com/artificial-intelligence/comfyui-windows/README.html),
  [ComfyUI Desktop](https://github.com/Comfy-Org/desktop),
  [InvokeAI launcher](https://github.com/Invoke-AI/launcher/)
- TensorRT: [releases](https://github.com/NVIDIA/TensorRT/releases); Windows ML:
  [providers](https://learn.microsoft.com/en-in/windows/ai/new-windows-ml/supported-execution-providers)
- The figures for the app today and for PyTorch: our benchmark of 2026-12-14, RTX 4070 SUPER,
  fp16. SD 1.5 at 512: 87 ms a step for the app, 44 for PyTorch; SDXL at 1024: 377 and 238;
  SDXL decode: 1.5 s and 285 ms. The app's side was not tuned (two runs a step for the
  guidance, default options).
