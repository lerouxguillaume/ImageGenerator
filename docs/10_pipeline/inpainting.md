# Inpainting

Regenerating only a painted area of an image. It is the img2img path
(pipeline_orchestration.md) with a mask; no inpainting checkpoint and no re-export.
Needs a source image and the VAE encoder, like img2img.

State on 2026-12-04: the pipeline and the headless flag exist; the brush in the window
does not yet (`roadmap.md`).

## Input

`GenerationParams::maskPath`: a grey image of any size, read with the source image
before anything is loaded. White (above mid-grey) = regenerate, black = keep. It is
resized to the size of the run, as the source image is. A mask without a source image is
an error; a mask with no white pixel is logged and the run is a plain img2img.

## The rules (`src/inpaint/InpaintMask.{hpp,cpp}`, domain-tested)

No image library and no model in this file: masks are arrays of floats.

- **Soft edge** (`feather`): `featherRadius` pixels (8 at 512 px, 16 at 1024 px), all of
  it outside the painted area. What was painted is replaced entirely; the join with the
  source is a gradient around it.
- **Latent mask** (`toLatent`): one cell per 8 x 8 pixels, 1 as soon as the soft edge
  touches the cell. Hard on purpose: a half-kept cell would be the average of two noisy
  latents.
- **During the steps** (`keepOutside`, called from `denoiseSingleLatent`): after each
  step the cells outside the mask are set to the source latent plus the start noise times
  the sigma the step ends at. The start noise is the one the run began with, so a mask
  adds no random draw: the same seed gives the same image, and img2img without a mask is
  unchanged.
- **At the end** (`pasteBack`, an image post-processor): the decoded image is laid over
  the source through the soft mask. Outside the soft edge the saved pixels are the
  source's own, not a trip through the VAE.

## What it does not do

- Hires fix is ignored on an inpainting run (logged): the mask has the size of the base
  image.
- The source is resized to the size of the run. An image larger than the model's size
  comes back at the model's size.
- The area is generated at the resolution of the whole image. A small area (a face of
  60 px) gets few latent cells and comes out soft; generating the area alone at full
  resolution and pasting it back is not built.
- At high strength the new content does not always continue what is next to it (a wall
  that stops at the edge of the mask).

## Generation data

The record's `img2img` entry gets `"inpaint": true`; Info shows `SOURCE  <file>,
strength S, inpainted`, and Reuse notes that the source and the mask are not restored.
The mask is not saved.

## Headless

    ./image_generator --headless-generate --model DIR --prompt "..." --seed N \
        --init source.png --mask mask.png --strength 0.75 --out out.png

Seen on the Linux CUDA build with `perfectdeliberate_v5SD15`, 512 px, 20 steps
(2026-12-04): a stone monument replaced by a barrel (21 % of the image, strength 0.9), a
helmet replaced by a bare head (1 %, strength 0.75). Not run: SDXL, Windows.
