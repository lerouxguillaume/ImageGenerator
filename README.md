# ImageGenerator

Generates and edits images on the computer itself with Stable Diffusion models (SD 1.5
and SDXL). Nothing is sent anywhere.

A C++20 application: the inference runs in the program through ONNX Runtime, the window
is Qt 6 (Qt Quick). Python is used only to import a model and to train a LoRA, never to
generate. It runs on Linux and Windows; the supported build uses an NVIDIA card through
CUDA. A DirectML build can be made but is not supported for now (untested).

## What it does

- **Create**: a prompt (one text or blocks), a model, LoRAs, a size; the image forms as
  it is made, and more requests wait in a line behind the one that runs.
- **Tools on an image**: redraw from it, paint an area to redraw, extend it, recolour an
  area, guide a run by a pose, edges or a depth (ControlNet), a text per region,
  upscale, fix faces, sharpen detail.
- **Library**: the images made, with a search on their prompts, filters, favourites,
  compare, sheets and a trash. Each image holds the settings it was made with, and
  opens again in Create.
- **Models**: checkpoints, LoRAs, ControlNets and upscalers; a `.safetensors` checkpoint
  or ControlNet is imported (exported to ONNX) from the window.
- **Train**: a LoRA trained on a folder of images with captions (SDXL).
- **A command line** for all of it, without the window: `image_generator help`.

How each is used: [`docs/feature_guide.md`](docs/feature_guide.md).

## Building

Every build is made with GCC 16 and needs Qt 6.12, ONNX Runtime and OpenCV; where each
comes from, their versions and the Windows cross-build are in
[`docs/build_system.md`](docs/build_system.md).

```bash
cmake --preset cpu  && cmake --build --preset cpu     # Linux, on the processor: build/
cmake --preset cuda && cmake --build --preset cuda    # Linux, CUDA: build-cuda/
bash scripts/build-windows.sh --cuda --genai          # Windows, cross-built from Linux
ctest --preset cpu                                    # the tests
```

## Running

```bash
./build/image_generator                  # the window
./build/image_generator help             # the commands
```

The program runs from its own folder, which holds `models/` (the tokenizer's files, the
imported models and their list, `models/imported/registry.json`), the settings
(`config.json`) and the logs (`logs/`, one file per run). A model is imported from the
Models screen or with `image_generator import FILE`; images go to `assets/generated/`
unless Settings names another folder.

## The source

| Folder | What |
|---|---|
| `src/sd` | the pipeline: text encoders, UNet, VAE, samplers, LoRA, ControlNet, on ONNX Runtime |
| `src/window` | the Qt window; the only code with Qt |
| `src/headless`, `src/command` | the command line; the table of the window's actions |
| the other folders of `src/` | the rules of each feature, without a window or a model, covered by `domain_tests` |
| `scripts/` | the import's and the training's Python, the builds, the golden harness |
| `tests/` | `domain_tests` (the headless rules), `runtime_tests` (the real loader and pipeline on a toy model) |
| `docs/` | the feature guide, the build, the golden harness, the window, the import |

The code and its comments are the source of truth for what the code does; `CLAUDE.md`
has the working rules and the invariants.
