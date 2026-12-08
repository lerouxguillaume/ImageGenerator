# Detailer

The faces of a finished image redrawn one by one and laid back. A face of 30
pixels in a wide shot has a handful of latent cells and comes out smeared; cut
out, enlarged to the model's own size and redrawn, it gets the whole model.

State on 2026-12-05: the rules, the code that runs them, a headless flag and a
**Detail** button in the window. Seen on the Linux CUDA build (below), the
window under a nested display with SD 1.5; not run on Windows (`qa.md`).

## What happens

`sd::detailFile()` (`src/sd/Detailer.{hpp,cpp}`):

1. The pose detector runs on the image, on the CPU (docs/10_pipeline/detection.md).
   It gives 68 points per face and 21 per hand.
2. `detail::regionsOf()` turns them into regions, in pixels of the image.
3. For each region, `detail::areaAround()` gives the part of the image redrawn:
   the region and what is around it, in the shape of the model's own size.
4. The area is cut out, enlarged to the model's size (512 or 1024) and redrawn
   by an inpainting run (docs/10_pipeline/inpainting.md) through an oval mask
   over the region, with the image's own prompt, settings and LoRAs.
5. The result is shrunk back and laid over the area through the same mask with
   its soft edge. Outside it the pixels are the source's own.
6. The image is saved as a new file, with the source's generation data and a
   `detail` entry.

The model is loaded once and the text encoded once: the runs after the first
find the same prompts (docs/10_pipeline/pipeline_orchestration.md). No
ControlNet and no hires in a redraw. Region `i` uses the image's seed + `i`.

## The rules (`src/detail/DetailPlan.{hpp,cpp}`, domain-tested)

No image library and no model in this file.

- **A region** (`regionsOf`): a face needs 20 of its 68 points seen
  (`detect::kVisibleScore`), a hand 8 of its 21. Its box is the box of the points
  seen, enlarged: for a face a fifth on each side, 45 % above (the points stop at
  the eyebrows) and 15 % below; for a hand 30 % on every side. Kept inside the
  image; under 8 pixels on a side it is no region. Faces come first, then the
  hands, each kind from the largest to the smallest, so the limit on regions
  keeps the main figures. Two hand boxes that overlap by more than 0.4 are one
  hand (the detector can put both hands of a person on the same one): the
  better seen is kept.
- **The area** (`areaAround`): twice the box (`kContext`), widened or heightened
  to the shape of the run, centred on the box, moved to stay inside the image,
  and shrunk to the largest that fits when the image is too small.
- **Worth redrawing** (`gains`): only when the area is shown to the model
  enlarged at least 1.25 times. A face that already has its pixels is left as
  it is, and logged.
- **The mask** (`areaMask`): the ellipse that fills the box, in the area. The
  soft edge is inpainting's own (`inpaint::feather`), outside the ellipse.

No more than `sd::kDetailMaxRegions` (8) regions per image. The strength of a
redraw is `sd::kDetailStrength` (0.5) unless asked.

## A run on an image in memory

The redraws go through `sd::runPipelineOnImage()` (`src/sd/SdPipelineImage.hpp`,
for code inside `src/sd/` only): the run of `runPipeline()` with the source and
the mask given as images and the result handed back, no file read or written.
`GenerationParams::initImagePath` must still be set: it is what makes the run an
Edit (the step count); the file is not opened. A model without a VAE encoder is
an error there, never a fall back to an image made from the prompt alone.

## In the window

- **Button** (`ResultPanel`, `btnDetail_`, between Reuse and Upscale): redraws
  the faces of the shown image into a new file, at the default strength. Hands
  are not offered.
- **What it uses**: the image's own generation data, never the settings panel:
  the model the image was made with (found by its id among the installed ones),
  its compiled prompts, steps, sampler, guidance, seed and LoRAs (found by file
  name among the LoRAs of the LoRA folder). A LoRA that is missing stops the
  job with a message.
- **When it is off** (`ImageGeneratorController::refreshDetailAvailability`,
  when an image is selected and when the detectors are rescanned): drawn
  disabled, with a note: "Detail needs an image made in the app" (no
  generation data), "the image's model is not installed", "the image's model
  has no VAE encoder", "no pose detector installed".
- **The job** (`launchDetail` → `GenerationService::runDetail`, a `DetailJob`):
  on the generation thread, like Upscale, with the generation overlay:
  "Detailing image..." / "Looking for faces...", then "Redrawing face n / N..."
  with the stages and steps of each redraw (`GenerationStage::DetectingFaces`,
  `ResultPanel::detailing`). Cancel stops it with nothing written.
- **At the end**: the new image is selected. When nothing was redrawn there is
  no new file: the source is shown again under a banner "Nothing to detail"
  ("No face was found in this image." or "The faces of this image are large
  enough already...") (`GenerationCallbacks::onNothing`,
  `ResultPanel::generationErrorTitle`).

## Generation data

`GenerationRecord::Detail`: the source's file name, the detector's id, the
strength, how many faces and hands were redrawn. Everything else in the record
is the source's, copied. Info shows `DETAIL  2 faces redrawn, strength 0.4` and
`FROM  <file>`. A source without data gives a file without data.

## Headless

    ./image_generator --headless-detail --in image.png --out detailed.png \
        [--strength 0.5] [--hands] [--no-faces] [--max N] [--boxes boxes.png] \
        [--detector ID] [--detector-dir DIR]

The model, the prompts, the steps, the sampler, the guidance, the seed and the
LoRAs are those recorded in the image; each can be given and then wins
(`--model`, `--prompt`, `--neg`, `--steps`, `--sampler`, `--schedule`,
`--guidance`, `--seed`, `--lora`, `--lora-scale`, `--lora-dir`). An image
without generation data needs `--model` and `--prompt`. `--boxes` also writes
the image with what was found drawn on it: the box of each region in green
(redrawn) or orange (left as it is), its area in white. With `--boxes-only` the run
stops there: nothing is redrawn and no model is loaded (the model's `model.json`
is still read, for the size of a redraw).

Exit code 0 when a file was written, 2 when nothing was redrawn (no face found,
or all large enough already; no file), 1 on an error.

## Seen on 2026-12-05 (Linux CUDA build, 25 steps)

- `perfectdeliberate_v5SD15`, two women in a park, wide shot, faces of 24 x 33
  pixels: both found, both smeared before and readable after. At 0.55 the
  features are more definite than at 0.4. The pixels that changed are inside
  (211, 193) to (310, 234): nothing else moved. 4 s for the first redraw (with
  the model load), 1.1 s for the second.
- `juggernautXL_ragnarokBy`, three hikers, faces of 19 to 43 pixels wide: three
  found, one of them a head seen from behind (score 0.42), redrawn without
  harm. The woman's smeared profile comes out clean. No seam. 24 s for the
  first redraw (with the load), 5.5 s for each of the next.
- `toonyou_beta6` (drawn), two girls in a street, faces of 23 x 26 pixels: both
  people and both faces found. At 0.4 the faces stay broken; at 0.6 they are
  drawn faces.

Detection alone (`--boxes-only --hands`) on seven panels of the comic strips
(five drawn in an anime style, two painted): the face is found and well placed
on six. On the seventh (a figure seen from the side, jumping) no person and no
face is found. The hand boxes are not dependable there: both hands put on the
same one (hence the overlap rule), a box on a bow tip, a box on a leg.

Hands on an SDXL photo-like image (two guitar players in a square, a crowd
behind): 7 faces and 9 hands found. The two main faces and the background
faces of about 26 pixels come out better; the faces of 11 to 16 pixels a
little. The hands are a little more defined, no finger count corrected: a small
gain. That image is why the largest regions go first.

In the window (SD 1.5, nested display): the button, "Redrawing face 1 / 2...",
the new image selected, the `DETAIL` and `FROM` rows of Info, the disabled
button and its note on a file without data, "Nothing to detail" on a
landscape, an image made with another model than the selected one, Cancel
(no file, the source shown again). The steps of an SD 1.5 redraw last a third
of a second: the live preview was not seen during them.

So on faces this small 0.4 is low: the default was raised to 0.5 that day (Guillaume). Not run: an image with LoRAs, an image that is not
square, a face near the edge, SDXL in the window, Windows.

## Known limits

- The detector is DWPose: on drawn characters it often finds no person
  (docs/10_pipeline/detection.md). A face it does not find is not redrawn.
- A head seen from behind can be taken for a face.
- Hands: the boxes are not dependable on drawn characters and the gain is
  small on photos. Headless only (`--hands`).
- The window has no setting for the strength.
- The prompt of a redraw is the whole image's (on an image made with a prompt per
  region: the text of the region the face is in, then the image's;
  regional_prompt.md, "The detailer on such an image"). At a high strength the model
  may draw more than a face in the area.
- The enlarged area is a plain resize: the redraw starts from a blurred face.

## Rules

- Keep the rules (regions, areas, masks) in `src/detail/`, with a check in
  `domain_tests`. `src/sd/Detailer` only runs the detector and the pipeline.
- Never write over the source: the detailed image is a new file.
- `detailFile()` runs on the generation thread, never beside a generation.
