# Detailer

The faces of a finished image redrawn one by one and laid back. A face of 30
pixels in a wide shot has a handful of latent cells and comes out smeared; cut
out, enlarged to the model's own size and redrawn, it gets the whole model.

State on 2026-12-05: the rules, the code that runs them and a headless flag.
Nothing in the window yet. Seen on three images on the Linux CUDA build (below);
not run on Windows.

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
  image; under 8 pixels on a side it is no region. Faces come first, in the
  order of the people, then the hands.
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

So on faces this small 0.4 is low: the default was raised to 0.5 that day (Guillaume). Not run: hands, an image with LoRAs, an
image that is not square, a face near the edge, Windows.

## Known limits

- The detector is DWPose: on drawn characters it often finds no person
  (docs/10_pipeline/detection.md). A face it does not find is not redrawn.
- A head seen from behind can be taken for a face.
- The prompt of a redraw is the whole image's. At a high strength the model may
  draw more than a face in the area.
- The enlarged area is a plain resize: the redraw starts from a blurred face.

## Rules

- Keep the rules (regions, areas, masks) in `src/detail/`, with a check in
  `domain_tests`. `src/sd/Detailer` only runs the detector and the pipeline.
- Never write over the source: the detailed image is a new file.
- `detailFile()` runs on the generation thread, never beside a generation.
