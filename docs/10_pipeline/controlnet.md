# ControlNet

The composition of an image follows a control image: edges, a depth map, a pose. A
ControlNet is a second network run next to the UNet at each step; it reads the control
image and gives corrections that are added inside the UNet.

State on 2026-12-04: it runs from the window (the CONTROLNET card) and from the
headless flags, on SD 1.5, with the canny ControlNet (`control_v11p_sd15_canny`); the
control image is given as it is or made from a photo (its edges). Each PNG records the
ControlNet it was made with (docs/10_pipeline/generation_data.md). A ControlNet file is
imported from the Import dialog (docs/55_import/import_pipeline.md, "A ControlNet
file"; built 2026-12-04, a whole import not seen yet). Not built: SDXL, depth and pose.
The plan is in `roadmap.md`.

---

# Files

| File (`src/sd/`) | What it holds |
|---|---|
| `OnnxControlInputs.{hpp,cpp}` | `addControlInputs()`: the inputs added to the UNet's graph at load. Headless, in `domain_tests` |
| `ControlNetInfo.{hpp,cpp}` | `loadControlNetInfo()`: reads `controlnet.json`. Headless, in `domain_tests` |
| `SdControlNet.{hpp,cpp}` | Loading the ControlNet's session, the control image of a pass, the run at each step |
| `ControlImage.{hpp,cpp}` | `cannyEdges()`: the control image made from a photo. OpenCV only, so the window can call it |
| `OrtFeed.hpp` | The named input list of one ONNX Runtime call; takes the ControlNet's output tensors as UNet inputs |
| `ProtoWire.hpp` | The protobuf reading and writing shared by the two graph edits |
| `src/controlnet/ControlNetCatalog.{hpp,cpp}` | `controlnet::scan()`: the ControlNets installed. Headless, in `domain_tests` |

A ControlNet is a folder made by `scripts/export_controlnet.py`
(docs/50_export/export_overview.md): `controlnet.onnx` (+ `.data`) and `controlnet.json`
(`kind: controlnet`, `type`, `down_block_residuals`).

---

# The UNet takes the corrections without a re-import

An exported UNet has no input for the corrections. `loadUnetSession` (`SdLoader.cpp`)
adds them to the graph bytes when the UNet is loaded, after the text length is freed
(docs/20_models/model_loading.md):

- 12 inputs `down_block_residual_0 .. 11` (one per skip connection, in the order of
  diffusers) and `mid_block_residual`. Each goes through a new `Add` node onto the
  tensor the up blocks read.
- The places are found from the structure, not from tensor names (they vary between
  exports): a skip connection is the second input of a node
  `/unet/up_blocks.<b>/Concat[_<k>]`; the middle block's output is the first input of
  the first of them. The last skip connection is also what the middle block reads: only
  the copy the up block reads is corrected, as in diffusers.
- Each input has a default of zero (an initializer of the same name, shape `[1,1,1,1]`).
  A run that does not feed them gets the same UNet: the goldens match exactly with the
  inputs added. So one session serves runs with and without a ControlNet, and turning
  ControlNet on does not reload the UNet.
- ONNX Runtime lists an input that has a default with the initializers that can be
  overridden, not with the inputs. The loader counts them there and sets
  `ctx.unetControlResiduals` (0 = the model takes no ControlNet). The log has
  `UNet ControlNet  : 12 + 1 inputs` or `no inputs`.
- SD 1.5 only: the edit is not applied to an SDXL UNet for now.
- An export that did not keep the block names (the old static SDXL exports) is loaded as
  it is and runs without ControlNet.

The C++ edit gives, on a real SD 1.5 UNet, the same graph as the Python trial whose
wiring was checked against PyTorch (roadmap.md): same nodes in the same order, same
inputs, same defaults.

---

# A run with a ControlNet

`GenerationParams::control` (`ControlConfig`): the ControlNet's folder, the control
image, a strength (0 to 2, 1 = as trained). An empty folder = off.

1. `readSourceImages()` reads the control image before anything expensive.
   `checkControl()` reads `controlnet.json` and refuses an SDXL model or a ControlNet of
   the other family before the model is loaded.
2. `prepareControl()` loads the ControlNet's session into `ctx.controlnet`, with the
   UNet's session options (same device). It is kept for the next run when the folder is
   the same; a run without ControlNet releases it (`releaseControl()`), so its memory is
   held only by runs that use it. It is refused, with a message that names the cause,
   when the model is SDXL, when the ControlNet is for another family, or when the graph
   is not the one the export script writes.
3. `setControlImage()` gives each pass the control image at its own size: stretched to
   the pass's pixels, RGB in [0, 1]. The hires pass gets it at the hires size, so pass 2
   keeps to it.
4. At each UNet call (`runUNetSingle`), `runControlNet()` runs first on the same latent,
   timestep and text, with the control image and the strength; its 13 outputs go to the
   UNet as they are (`OrtFeed::add(name, Ort::Value&&)`; converted when the two models
   do not have the same float type). It runs for the negative prompt and for the prompt,
   as diffusers does by default.

`ControlConfig::preprocess` says what the image given is. `None`: a control image, used
as it is (for canny, white lines on black). `Canny`: a photo; `prepareControl()` makes
its edges with `cannyEdges()` (`cv::Canny` on the three colour channels, thresholds
100 / 200 by default, lower = more lines) after stretching the photo to the size of the
run, so the lines are one pixel wide at that size. The hires pass enlarges that edge
image; it does not detect the edges again at the hires size. An image of another shape
than the run is stretched, not cropped.

img2img, inpainting, hires and LoRAs go through the same loop.

`ctx.run_opts` is used for the ControlNet's run, so a cancel stops it like a UNet step.

---

# Headless

```bash
./build-cuda/image_generator --headless-generate --model <model dir> --prompt "..." \
    --controlnet <controlnet dir> --control-image edges.png [--control-strength 1.0]

# A photo instead of an edge image: its edges are detected first
./build-cuda/image_generator --headless-generate ... --controlnet <controlnet dir> \
    --control-image photo.png --control-canny [--control-canny-low 100 --control-canny-high 200]

# The edges alone, to look at them
./build-cuda/image_generator --headless-canny --in photo.png --out edges.png \
    [--width 512 --height 512] [--low 100 --high 200]
```

---

# What was checked (2026-12-04, Linux CUDA, SD 1.5)

- The goldens, the hires reproducibility and the cancel check match exactly with the
  inputs added to the UNet and not fed.
- Strength 0 gives the same file as a run without ControlNet.
- At strength 1 the image follows the control image (a drawn house: walls, roof, door,
  windows at the drawn places).
- A photo with `--control-canny` gives the same file as its edge image (made by
  `--headless-canny`) given directly; the image keeps the photo's outlines (a fox photo,
  the prompt "a wolf in a snowy forest": the wolf has the fox's pose, the trees are in
  place).
- A cancel during a run with ControlNet stops it; the next image in the same process is
  normal.
- It runs with hires (both modes), with a LoRA, img2img, inpainting and a batch of two.
- One image against PyTorch, with `scripts/golden/pytorch_reference.py`
  (docs/90_debug/golden_harness.md) (`dreamshaper_8`, the drawn house, 20 steps, guidance 7.5,
  strength 1). The reference is the original checkpoint and ControlNet in diffusers,
  fp32 on the CPU, with the app's sampler and noise source written out in Python and the
  text taken from the second-to-last layer of CLIP, as the app's export does. The app's
  image (fp16, GPU) differs from it by 0.63 on 255 on average, 99.8 % of the pixels
  within 8. The same comparison without ControlNet gives 0.76 and 99.3 %: the app with
  a ControlNet is as close to PyTorch as the app without one.

# Open: hires with ControlNet is slow above about 640 px on 12 GB

Measured on 2026-12-04 (SD 1.5, 12 GB card, per step of the hires pass):

| Hires pass | Without ControlNet | With ControlNet |
|---|---|---|
| 640 px (scale 1.25), latent mode | not measured | 0.20 s |
| 768 px (scale 1.5), latent mode | not measured | 0.90 s |
| 768 px (scale 1.5), pixel mode | 0.28 s | 2.8 s |

The image is right; only the time is wrong. The card reads full (11.9 GB) during the
hires pass with and without ControlNet, so the likely cause is memory: the UNet, the
ControlNet and the VAE each keep what they took for the base size and take more for the
hires size. Giving the ControlNet's session its own CUDA options (memory taken as asked
for instead of rounded up, no maximum cuDNN workspace) changed nothing, and was taken
out again. Not tried: the same options on the UNet's session, releasing memory between
the two passes, which of the two networks is the slow one. In `backlog.md`.

Not checked: Windows, the DirectML and CPU builds, the CPU fallback of the UNet with
corrections, a ControlNet other than canny, SDXL.

---

# The window: the CONTROLNET card

**Where ControlNets are found.** `config.json`: `controlnetDir` (default `controlnets`,
next to the binary; no field in the Settings window). Each folder directly inside it
with a usable `controlnet.json` is one ControlNet (`controlnet::scan()`, not
recursive; `<id>.staging` and `<id>.old` are left out), scanned with the LoRAs and the
upscalers, at start and when the settings are saved, and again whenever the folder
itself changes (its modification time, read in `update()` like the registry's): a
ControlNet imported from the window appears in the card without a restart. Nothing is
shipped or downloaded: the `.safetensors` file of a ControlNet is given to the Import
dialog (docs/55_import/import_pipeline.md), or a folder made by
`scripts/export_controlnet.py` is copied there by hand. The name shown is the folder
name without the common prefix (`control_v11p_sd15_canny` is shown as `canny`).

**The card** (`SettingsPanel`, under HIRES FIX; drawn when a model is selected):

- A switch, "Follow a control image". Off and greyed out with "none installed" when
  no ControlNet of the model's family is installed, and with "not for SDXL yet" on an
  SDXL model.
- On: `Type` (the ControlNet; with several installed a click takes the next one),
  `Choose image...` (a file dialog) and `Use selected` (the image selected in the
  gallery), a switch between "Detect the edges of the image" (a photo) and "The image
  is already edges", the `Edge detail` slider (only when detecting), the preview, and
  the `Control strength` slider (0 to 2). The file name is in the card's header with a
  `×` that removes the image.
- `Edge detail` (0 to 100 %, 40 % at start) sets the two thresholds of `cv::Canny`:
  high = 300 - 250 x detail, low = high / 2 (40 % = 100 / 200, the headless default).
- The preview is the control image as the model will read it, at the size of the run:
  `ImageGeneratorController::updateControlNetCard()` makes it with `sd::cannyEdges()`
  (the function the run uses) and gives the panel RGBA pixels; it is made again only
  when the image, the size, the switch or the detail changes. The panel does not use
  OpenCV. An image that cannot be read is dropped, with a note in the action bar.
- With hires on, a line says that hires with ControlNet can be slow.

**The run.** `launchGeneration` sets `params.control = sp.controlConfig()`: off unless
the switch is on, the model is SD 1.5, a ControlNet is chosen and an image is given
(`SettingsPanel::controlActive()`). With the switch on and no image, the run is a plain
one.

**Kept across restarts.** `config.json`, block `controlCard` (`on`, `id`, `image`,
`detectEdges`, `edgeDetail`, `strength`): written when the card changes (not while a
slider is dragged), read once at start. An image that is no longer there is not put
back. The ControlNet is kept by id, also while an SDXL model empties the list
(`controlWantedId_`).

**Reuse.** On an image made with a ControlNet, Reuse turns the card on with the
record's ControlNet, image, edge switch, edge detail and strength; Generate then gives
the same image (checked 2026-12-04, pixel for pixel). The record holds only the file
name of the image: it is looked for in `config.outputDir`, then as the image the card
holds now. An image chosen from another folder is therefore found only while it is
still the card's. When the ControlNet is not installed or the image is not found, the
card is turned off and the note says which (`ControlNet not installed: <name>`,
`ControlNet image not found: <file>`). On an image made without a ControlNet, Reuse
turns the card off and keeps its values. The rule is in `gallery::planReuse()`
(`ReuseControl`), in `domain_tests`. An image made before the thresholds were recorded
(2026-12-04, one afternoon) keeps the card's edge detail.

**Presets.** A preset saved (Save, Save As) while the card is on with an image holds
the card: ControlNet id, image path, edge switch, edge detail, strength
(`Preset::control`, block `controlnet` in `presets.json`). Saved with the card off, or
before 2026-12-04, it holds nothing about it. Applying a preset that holds the card
puts it back; when its ControlNet is not installed or its image is no longer there,
the card is turned off and the action bar says which (`Preset: ControlNet not
installed: <name>`, `Preset: ControlNet image not found: <file>`). Applying a preset
that does not hold it leaves the card as it is: it does not turn it off.

---

# Rules

- Do NOT call OpenCV from `SettingsPanel`: the controller makes the preview.
- Do NOT look for the connection points by tensor name: use the `Concat` structure.
- Do NOT load a second UNet session for ControlNet: the inputs have a default of zero.
- Do NOT keep the ControlNet's image or strength in `GenerationContext`: they are the
  run's (`Conditioning::control`) and the pass's (`PassGeometry::control_image`).
