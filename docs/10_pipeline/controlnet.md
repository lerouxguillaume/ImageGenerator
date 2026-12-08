# ControlNet

The composition of an image follows a control image: edges, a depth map, a pose. A
ControlNet is a second network run next to the UNet at each step; it reads the control
image and gives corrections that are added inside the UNet.

State on 2026-12-04: it runs from the window (the CONTROLNET card) and from the
headless flags, on SD 1.5 with the canny ControlNet (`control_v11p_sd15_canny`) and on
SDXL with the two canny ControlNets of the diffusers team (see "SDXL" below); the
control image is given as it is or made from a photo (its edges). Each PNG records the
ControlNet it was made with (docs/10_pipeline/generation_data.md). A ControlNet file is
imported from the Import dialog (docs/55_import/import_pipeline.md, "A ControlNet
file"; built 2026-12-04, a whole import not seen yet). Not built: depth and pose.
The plan is in `roadmap.md`.

---

# Files

| File (`src/sd/`) | What it holds |
|---|---|
| `OnnxControlInputs.{hpp,cpp}` | `addControlInputs()`: the inputs added to the UNet's graph at load. Headless, in `domain_tests` |
| `ControlNetInfo.{hpp,cpp}` | `loadControlNetInfo()`: reads `controlnet.json`. Headless, in `domain_tests` |
| `SdControlNet.{hpp,cpp}` | Loading the ControlNet's session, the control image of a pass, the run at each step |
| `ControlImage.{hpp,cpp}` | `makeControlImage()`: the control image made from the image given (`cannyEdges()`, or a detected pose drawn by `drawPose()`), and `resolveControlSpec()`. Edges are OpenCV only and immediate; a pose runs a detector, so it is not for the UI thread |
| `OrtFeed.hpp` | The named input list of one ONNX Runtime call; takes the ControlNet's output tensors as UNet inputs |
| `ProtoWire.hpp` | The protobuf reading and writing shared by the two graph edits |
| `src/controlnet/ControlNetCatalog.{hpp,cpp}` | `controlnet::scan()`: the ControlNets installed. Headless, in `domain_tests` |
| `src/controlnet/ControlImageSpec.{hpp,cpp}` | `ImageSpec`: what a run does to the image given. `CardSettings`: what the card holds. The conversions between the two. Headless, in `domain_tests` |
| `src/controlnet/ControlJson.{hpp,cpp}` | The JSON of both: the card in `config.json` and `presets.json`, the spec in a PNG's generation data. Headless, in `domain_tests` |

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
- SDXL: the same edit gives 9 inputs and `mid_block_residual` (three blocks of three
  skip connections), and the log has `UNet ControlNet  : 9 + 1 inputs`. The SDXL
  goldens, the LoRA one included, match exactly with the inputs added (2026-12-04).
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
   `checkControl()` reads `controlnet.json` and refuses a ControlNet of the other family
   before the model is loaded.
2. The text is encoded first. On SDXL the text encoders are then released
   (`releaseTextEncoders()`): see "SDXL" below.
   `prepareControl()` loads the ControlNet's session into `ctx.controlnet`, with the
   UNet's session options (same device). It is kept for the next run when the folder is
   the same; a run without ControlNet releases it (`releaseControl()`), so its memory is
   held only by runs that use it. It is refused, with a message that names the cause,
   when the ControlNet is for another family, when the model's UNet did not take the
   inputs, or when the graph is not the one the export script writes.
3. `setControlImage()` gives each pass the control image at its own size: stretched to
   the pass's pixels, RGB in [0, 1]. The hires pass gets it at the hires size, so pass 2
   keeps to it.
4. At each UNet call (`runUNetSingle`), `runControlNet()` runs first on the same latent,
   timestep and text (on SDXL also the same pooled text and `time_ids`), with the
   control image and the strength; its outputs (13 on SD 1.5, 10 on SDXL) go to the
   UNet as they are (`OrtFeed::add(name, Ort::Value&&)`; converted when the two models
   do not have the same float type). It runs for the negative prompt and for the prompt,
   as diffusers does by default.

`ControlConfig::image` (`controlnet::ImageSpec`, a `std::variant`) says what is done to
the image given. `AsGiven`: nothing, it is a control image (for canny, white lines on
black). `CannyEdges{low, high}`: a photo; its edges are detected with `cannyEdges()`
(`cv::Canny` on the three colour channels, thresholds 100 / 200 by default, lower = more
lines) after resizing the photo to the size it takes in the run, so the lines are one
pixel wide at that size. `PoseOf{detector, hands}`: a photo of people; their pose is detected
(`sd::detectPose()`, on the CPU) and drawn as a skeleton at the size of the run
(docs/10_pipeline/detection.md). `sd::makeControlImage(image, spec, w, h, tools)` is
the one function that does it, for the run, for the card's preview (not for a pose yet)
and for the headless flags. The hires pass enlarges that control image (by one factor, cut to the pass's size as the
image itself is: docs/10_pipeline/image_size.md); it does not
make it again at the hires size. An image of another shape than the run is neither
stretched nor cropped: it keeps its shape, centred, with black bars on two sides
(`drawControlImage()`; the rule is the headless `controlnet::fitInside()`, and
`padToShape()` for an image given as it is, which keeps its own pixels). The control
image is made at the size the photo fits in (a pose is detected in the whole photo) and
laid on black, which edges and a pose read as nothing there: no line, no body. A
difference of one pixel after rounding is not a shape: no bar.

Depth is the exception (2026-12-08): black is "far away" for a depth ControlNet, and
the bars of a square photo on a 3:2 size came out as flat bands, dark brown or beige
(QA pass 17, J3). The depth is estimated on the whole photo and the part of the map
that has the run's shape is kept, centred (`controlnet::cropToShape()`, in
`domain_tests`): a square photo on 768 × 512 loses a sixth of its height at the top and
at the bottom. The generation data says so (`depthCrop: true`, and `, cut to the
image's shape` at the end of the `CONTROL` row of Info and `--headless-info`); an image made before
has no such key and is run again with its bars (`DepthOf::bars`), so `--from-image`
gives the same file as before, while Reuse in the window sets the card, which crops.
The card's preview shows the cut image. Seen on Windows in QA pass 20 (no flat band).

A depth map given as it is ("Already a control image", or `--control-image` without
`--control-depth`) to a depth ControlNet is cut the same way since 2026-12-08, in its
own pixels (`AsGiven::crop`, set by `controlnet::givenFor` from the ControlNet's kind,
which is read from its folder name; in `domain_tests`). The generation data has the
same `depthCrop: true`, without `preprocess`; an image made before has none and runs
again with its bars. An image given as it is to an edges or pose ControlNet, or to one
whose name does not say its kind, keeps its bars. Not seen in an image yet.

Since 2026-12-05 the run makes the control image at its start, before the model is
loaded (`runPipeline`, after the size of the run is known); `prepareControl()` receives
it later, when the ControlNet is loaded. So a problem with the image stops the run in
a second and not after a model load:

- A pose or depth names its detector by id. Without one, `resolveControlSpec()` takes
  the first detector of that task installed, and that id is what the generation data records. A detector
  that is not there or cannot be used is an error that says why.
- A photo in which no body joint is seen is an error ("No pose found in the control
  image"). The control image would be black and the run an uncontrolled one.
- No person box but joints found (usual on drawn characters): the run goes on, and the
  log says the whole image was read as one person.
- While the detector runs the stage is `DetectingPose` or `EstimatingDepth`, shown as
  "Detecting pose..." and "Estimating depth...". A cancel is honoured between the two
  models of a pose and after the load of a depth model; nothing else has been loaded
  yet.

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

# A photo of people: their pose is detected and drawn first
./build-cuda/image_generator --headless-generate ... --controlnet <pose controlnet dir> \
    --control-image photo.png --control-pose [--control-pose-hands] \
    [--detector dwpose] [--detector-dir detectors]

# Any photo: its depth is estimated and drawn in greys first
./build-cuda/image_generator --headless-generate ... --controlnet <depth controlnet dir> \
    --control-image photo.png --control-depth [--detector ID] [--detector-dir detectors]

# Without --control-pose / --control-depth the image is used as it is. With a
# ControlNet whose folder name says pose or depth, the run then writes a warning
# (the log and stderr: controlnet::asGivenWarning) and goes on: the image may be
# a skeleton or a depth map already, the run cannot tell.

# The edges alone, to look at them
./build-cuda/image_generator --headless-canny --in photo.png --out edges.png \
    [--width 512 --height 512] [--low 100 --high 200]
```

---

# What was checked (2026-12-04, Linux CUDA, SD 1.5; SDXL is in its own section)

- The goldens, the hires reproducibility and the cancel check match exactly with the
  inputs added to the UNet and not fed.
- Strength 0 gives the same file as a run without ControlNet. Since 2026-12-05 the
  ControlNet is not loaded or run at strength 0 (`ControlNet: strength 0, not run`).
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
out again.

## A plain run at Portrait or Landscape is hit too (2026-12-05)

Found by QA pass 15 on Windows and reproduced on Linux CUDA with the same figures:
SD 1.5 (`perfectdeliberate_v5SD15`), pose ControlNet, 20 steps, no hires.

| Run | Per step | Decode | Card at peak |
|---|---|---|---|
| 512 × 768, no ControlNet | 0.13 s | 0.6 s | 8.0 GB |
| 512 × 512, with ControlNet | 0.12 s | 0.16 s | 7.0 GB |
| 512 × 768, with ControlNet | 0.90 s | 6.2 s | 11.7 GB (full) |

So the cause is the card overflowing: the model's weights are about 2 GB, the rest is
what the sessions take at the first step (the plain run goes from 4.9 to 8.0 GB there).
SDXL with the full-size pose ControlNet at 832 × 1216 fills the card as well: 1.75 s per
step and a 7.4 s decode on Linux, 0.52 s and 7.2 s on Windows.

## CUDA options on every session, tried and taken out (2026-12-05)

All the CUDA sessions share one set of options (`ctx.session_opts`). Three options were
set there for a measurement, one at a time and together; the code was not kept.

| Run | Default | Memory taken as asked for |
|---|---|---|
| SD 1.5, pose ControlNet, 512 × 768: per step | 0.90 s | 0.20 s |
| same: decode | 6.2 s | 0.25 s |
| same: card at peak | 11.7 GB | 9.5 GB |
| SD 1.5 plain, 512 × 512: per step | about 0.085 s | 0.09 s |
| SDXL plain, 1024 × 1024: per step | 0.35 s | 0.35 s |
| SDXL, pose ControlNet, 832 × 1216: per step | 1.75 s | 10.7 s |
| SD 1.5 hires 1.5 with the canny ControlNet: per step of the hires pass | 2.8 s (2026-12-04) | 2.1 s |
| SD 1.5 Portrait, hires 1.5: per step of the hires pass | 9 s | 9.0 s |

- Memory taken as asked for instead of rounded up (`arena_extend_strategy =
  kSameAsRequested`): the SD 1.5 ControlNet run at 512 × 768 is fast again and its image
  is the same pixel for pixel, but the SDXL run with a ControlNet is six times slower,
  and the hires passes do not change. It only helps a run that is just over the limit.
- No maximum cuDNN workspace (`cudnn_conv_use_max_workspace = 0`): nothing changes.
- Heuristic cuDNN search (`cudnn_conv_algo_search = HEURISTIC`): 0.67 s per step, the
  card still full.
- The three together: as the first one alone, SDXL included (10.7 s).

Not tried: the first option for SD 1.5 only, releasing memory between the two passes
(sessions giving back what they took), which of the two networks is the slow one.
Since then (2026-12-07) the sessions share one pool that gives its memory back, and
these runs are no longer slow but for the first large pass of a process, which is the
driver's spill: docs/00_overview/gpu_memory.md, and `roadmap.md`, "GPU memory: sessions
that give back what they took".

Not checked: Windows, the DirectML and CPU builds, the CPU fallback of the UNet with
corrections, a ControlNet other than canny.

---

# SDXL

Built on 2026-12-04 (evening). The same code as SD 1.5, with three differences.

**The ControlNet takes two more inputs**, those of the SDXL UNet: `text_embeds` (the
pooled text) and `time_ids`, fed with the values of the UNet call it goes with. It gives
9 corrections and the middle one. `loadControlNet()` expects the inputs by name for the
family written in `controlnet.json`.

**The text encoders leave the card for the steps.** An SDXL model with its text
encoders fills a 12 GB card (11.9 of 12.3 GB, docs/00_overview/gpu_memory.md); the two
text encoders are 3.3 GB of it and are used for under 0.1 s. So `runPipeline` encodes
the text, then `releaseTextEncoders()` (`SdLoader`), then loads the ControlNet. Since
2026-12-05 this is no longer particular to a ControlNet: every SDXL run on CUDA releases
them, and a run with the same two prompts as the last one takes the text that run
encoded and loads nothing (docs/10_pipeline/pipeline_orchestration.md, "Text encoding:
the text of the last run is kept"). A run with another text starts with
`reloadTextEncoders()` (the LoRAs of the loaded model merged in again), after releasing
the ControlNet: the two do not fit together. `ctx.textEncodersReleased` says which state
the cached model is in. An SD 1.5 run never releases its encoder. The "Plain" row of the
table below is from before that change: a plain run now has the card at 7.9 GB during
the steps and decodes in 0.4 to 0.6 s.

**Which ControlNets.** Two were run, both from the diffusers team, both canny:
`controlnet-canny-sdxl-1.0` (2.5 GB in fp16, "full") and `-mid` (545 MB). They were
imported under the names `control_sdxl_canny` and `control_sdxl_canny_mid` (the
published files are all called `diffusion_pytorch_model.fp16.safetensors`: rename the
file before the import, its name becomes the id and what the card shows).

Measured on the Linux CUDA box (12 GB, `juggernautXL_ragnarokBy`, 1024 px, 20 steps):

| Run | Per step | Card during the steps | VAE decode | Text encoders again, next run |
|---|---|---|---|---|
| Plain | 365 ms | 11.9 GB | 8.0 s | not released |
| Mid ControlNet | 430 ms | 8.9 to 9.9 GB | 1.2 s | 3.2 s |
| Full ControlNet | 557 ms | 11.9 GB (full) | 7.7 s | 3.2 s |

The full one fits on this box with nothing to spare; a card that Windows also uses has
less room, and an overflow shows as slow steps, not as an error. The mid one leaves
2 GB. (The decode is fast only when the card is not full:
docs/00_overview/gpu_memory.md.)

Checked (same box, same model):

- The SDXL goldens, the LoRA one included, match exactly with the inputs added.
- Both ControlNets: the image follows the drawn house (walls, roof, windows at the
  drawn places).
- Strength 0 gives the same file as a run without ControlNet.
- A run cancelled after 3 steps, then a second run in the same process, with a LoRA:
  the text encoders are loaded again with the LoRA, and the second image is the same
  file as a fresh run gives.
- Hires at 1.125 (1152 px, latent mode) with the mid ControlNet: generates, 0.58 s per
  step of the second pass.
- One image against PyTorch (`scripts/golden/pytorch_reference_sdxl.py`, 10 steps,
  guidance 7, the mid ControlNet): the same picture, 10.3 on 255 on average, 48 % of
  the pixels within 8. Without ControlNet the same comparison gives 11.8 and 53 %. So
  the app with a ControlNet is as close to PyTorch as the app without one, as on
  SD 1.5; but the app's SDXL images are much further from PyTorch than its SD 1.5 ones
  (0.6), with or without ControlNet.
  The latents of the steps stay close (step 10: mean 0.2167 against 0.2159).
  Located on 2026-12-08 (docs/90_debug/golden_harness.md, last section): the gap is
  the rounding of the fp16 UNet, multiplied by the guidance and the first noise
  level and compounded over the steps; neither the fp16 VAE decoder nor the text
  encoders, and no fault of the export was found.

Not checked: the card in the window on an SDXL model, the import of an SDXL ControlNet
through the dialog (the export script was run directly), `--control-canny`, img2img
and inpainting with it, hires in pixel mode or above 1.125, the small ControlNet, a
model whose UNet did not take the inputs (the old static exports), Windows.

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

- A switch, "Follow a control image". Off and greyed out when no ControlNet of the
  model's family is installed, with "none installed" (SD 1.5) or "none installed for
  SDXL". The `Type` list holds the ControlNets of the model's family only.
- On: `Type` (the ControlNet; with several installed a click takes the next one),
  `Choose image...` (a file dialog) and `Use selected` (the image selected in the
  gallery), a button that says what the image is and goes to the next choice at each
  click, the `Edge detail` slider (only for edges), the `Detector` row (only for a pose
  with several pose detectors installed), the preview, and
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
- With 8 steps or fewer and a strength above 0.5, a line under the strength slider says
  "Few steps: try a strength near 0.5" (`controlnet::fewStepsNote`, in `domain_tests`).
  A few-step run with a strong ControlNet comes out flat and grey: SDXL with the
  Lightning 4-step LoRA and canny gave an even surface at 1.0, a grey house at 0.75 and
  a normal one at 0.5 (2026-12-05), and a PyTorch reference's four steps follow the
  app's at 1.0 (its image was not decoded). The two limits come from that one case; 8
  is there for LCM runs, which were not measured. The command line says nothing.

**The run.** `launchGeneration` sets `params.control = sp.controlConfig()`: off unless
the switch is on, a ControlNet of the model's family is chosen and an image is given
(`SettingsPanel::controlActive()`). With the switch on and no image, the run is a plain
one.

**Kept across restarts.** `config.json`, block `controlCard` (`on`, `id`, `idSd15`,
`idSdxl`, `image`, `method`, `edgeDetail`, `strength`): written when the card changes
(not while a slider is dragged), read once at start. An image that is no longer there
is not put back. The ControlNet is kept by id, one choice per family
(`controlWantedId_[2]`): going to a model of the other family and back keeps each, and
so does a restart: `idSd15` and `idSdxl` hold the two choices, `id` the one of the
family in use when the file was written. A file from before 2026-12-08 has `id` only:
it is read as the choice of both families (the one that has no such ControlNet goes to
its first). The image, the method and the strength are one for both families.

`method` is `canny` (the edges of the image are detected), `pose` (the pose of the
people in it is detected, body only), `depth` (its depth is estimated) or `none` (the
image is already a control image). `detector` is the id of the pose or depth detector;
absent = the first one installed. It is cleared when the method changes.

## What the card offers for a ControlNet

A ControlNet reads one kind of control image (`controlnet::Reads`: `Edges`, `Pose`,
`Depth`, `Unknown`). It is read from the folder name (`readsFromName()`: "canny",
"pose", "depth"),
because `controlnet.json` does not record it. The rules are in
`src/controlnet/ControlImageSpec`, with checks in `domain_tests`:

- `methodsFor()`: a canny ControlNet offers "Photo: detect its edges" and "Already a
  control image"; a pose one "Photo: detect the pose" and "Already a control image"; a
  depth one "Photo: estimate its depth" and "Already a control image"; an unknown one
  all four. Edges for a pose ControlNet would be a control image it was
  not trained on.
- `nextMethod()`: the click on the button. A method whose detector is not installed
  (`DetectorsInstalled`) is passed over.
- `methodForNet()`: when another ControlNet is selected, a photo method becomes the one
  of the new kind (`SettingsPanel::matchControlMethodToNet()`). It is called by the
  click on `Type` and by `updateControlNetCard()` each frame once the selection is
  settled, so a list filled again for another model family, a preset and Reuse go
  through it too: the button never shows a photo method of another kind than the
  ControlNet's.

With `method: pose` (or `depth`) and no detector of that task installed the card says
"No pose detector installed" ("No depth detector installed") and a run fails with the
reason. `config.detectorDir` (`detectors` by
default) is scanned with the ControlNets.

## The preview

`ControlPreviewWorker` (`src/controllers/`) makes every preview on its own thread:
reading the image, the edges, the pose or the depth, the drawing. The controller asks when what
the preview depends on changes (image, size of the run, method, thresholds, detector)
and takes the result at a later frame; a request replaces one that was waiting, so
only the newest is made. Nothing of it runs on the UI thread.

- A pose: the card says "Detecting pose..." until the skeleton is there (about a
  second). The worker keeps what a detector last found, a pose or a depth map (per
  image file, its time of change, task and detector), so another size draws it again
  without running the detector.
- A photo with no pose: "No pose found in this image" where the preview would be. The
  image stays on the card.
- Depth: "Estimating depth..." until the grey image is there (about half a second).
- A pose or depth preview is not asked for while a generation runs (the detector would take the
  CPU from it); it comes at the first frame after the run.
- The run does not use what the preview found: it detects again (the one path of
  `makeControlImage()`, whose two halves `detectForControl()` and `drawControlImage()`
  the worker calls). Until 2026-12-05 the block held `detectEdges` (true / false)
instead: it is still read when `method` is absent. The block is `on` plus a
`controlnet::CardSettings`, which a preset holds too: one writer and one reader for both
(`cardToJson()` / `cardFromJson()`).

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
that does not hold it turns the card off (decided 2026-12-06); the image and the
settings stay on the card.

---

# One description of the control image

Since 2026-12-05 the way a control image is made is written once
(`src/controlnet/ControlImageSpec.hpp`), in place of a `canny` flag and two thresholds
repeated in the run's settings, the PNG's data, `config.json`, the presets and the
window. Nothing changed in what the app does; it is the ground for pose and depth.

- **The run and the PNG** hold an `ImageSpec`: `AsGiven`, `CannyEdges{low, high}`,
  `PoseOf{detector, hands}` or `DepthOf{detector}`.
  The generation data keeps its keys (`preprocess`, `cannyLow`, `cannyHigh`, and for a
  pose or depth `detector`, for a pose `poseHands`;
  docs/10_pipeline/generation_data.md); a `preprocess` this version does not know is
  read as "given as it is".
- **The card, `config.json` and a preset** hold a `CardSettings`: ControlNet id, image,
  method, edge detail, strength. The card's "Edge detail" becomes thresholds in
  `cannyFromDetail()`, and thresholds become a slider position in `detailFromCanny()`
  (Reuse).
- **In the window** the controller puts a `CardSettings` on the card in one place
  (`putOnControlCard()`: at start, for a preset, for Reuse) and reads it in one place
  (`SettingsPanel::controlCardSettings()`).

A new way to make a control image is: one more alternative in `ImageSpec` (the compiler
then names every place that has to handle it), one more `ImageMethod`, its case in
`makeControlImage()`, and its fields in `ControlJson.cpp`. The pose and the depth were
added that way on 2026-12-05.

What was checked for the pose (2026-12-05, Linux CUDA): on SD 1.5
(`control_v11p_sd15_openpose`) and on SDXL, a run with `--control-pose` on a photo
gives the same pixels as a run given the skeleton of `--headless-detect` as it is;
`--from-image` gives them again; in the window, Reuse then Generate gives them again
and the card's choice is kept over a restart. The SD 1.5 goldens are unchanged by the
control image being made earlier. Not tried on Windows.

The card and the preview were seen under Xephyr the same day: the edges preview from
the worker; choosing the pose ControlNet moves "detect its edges" to "detect the pose",
"Detecting pose..." is drawn while the detector runs and the skeleton follows; the
button goes between its two choices; a flat image gives "No pose found in this image";
no detector folder gives "No pose detector installed"; Reuse then Generate gives the
pixels of the headless run and the card saves `detector: dwpose`. Not seen: the
`Detector` row (one detector installed), a preset saved and applied in the window (its
JSON is the card's, checked in `domain_tests`), a preview asked for during a run.

What was checked for depth (2026-12-05, Linux CUDA): on SD 1.5
(`control_v11f1p_sd15_depth`) and on SDXL (`control_sdxl_depth_mid`, the mid-size
ControlNet), a run with `--control-depth` on a photo gives the same pixels as a run
given the depth image of `--headless-detect --task depth` as it is; on SD 1.5
`--from-image` gives them again, and in the window Reuse then Generate too. SDXL at
1024: 0.44 s per step, 28 s for the run, card peak 11.9 GB. The pose run of the same
day gives the same pixels after the change, and the SD 1.5 goldens match. Under Xephyr:
`Type` on the depth ControlNet gives "Photo: estimate its depth", "Estimating depth..."
then the grey image. Not seen: the `Detector` row, "No depth detector installed" in the
window. Not tried on Windows.

---

# Rules

- Do NOT call OpenCV from `SettingsPanel`: the controller makes the preview.
- Do NOT look for the connection points by tensor name: use the `Concat` structure.
- Do NOT load a second UNet session for ControlNet: the inputs have a default of zero.
- Do NOT compare `"canny"` or test a method outside `src/controlnet/`: visit the
  `ImageSpec`, or use `recordName()` / `sourcePhrase()`.
- Do NOT write the card's fields by hand in `config.json` or a preset: `cardToJson()` /
  `cardFromJson()`.
- Do NOT keep the ControlNet's image or strength in `GenerationContext`: they are the
  run's (`Conditioning::control`) and the pass's (`PassGeometry::control_image`).
