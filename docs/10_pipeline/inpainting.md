# Inpainting

Regenerating only a painted area of an image. It is the img2img path
(pipeline_orchestration.md) with a mask; no inpainting checkpoint and no re-export.
Needs a source image and the VAE encoder, like img2img.

State on 2026-12-04: the pipeline and the headless flag were looked at on two images;
the brush in the window was seen working once on Linux (paint, erase, clear, brush
size, one Inpaint run); the rest of its checks are in `qa.md`.

## Input

`GenerationParams::maskPath`: a grey image of any size, read with the source image
before anything is loaded. The window hands its mask over in memory instead
(`maskGrey`, `maskW`, `maskH`; used when `maskPath` is empty), same meaning. White (above mid-grey) = regenerate, black = keep. It is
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
- **During the steps** (`keepOutside`, called from `denoiseLatent`, `src/sd/SdDenoise.cpp`): after each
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

## In the window

- **Canvas** (`src/inpaint/MaskCanvas.{hpp,cpp}`, domain-tested): the mask being painted,
  a grey image at the size of the source (scaled down to 1024 px on its longer side for a
  larger image). `stroke()` paints or erases a line of a given radius; `revision()`
  changes with the content.
- **Edit card** (`SettingsPanel`, shown with a source image and a VAE encoder): a
  **Paint mask** button (the brush on / off; turning it on raises the strength to 0.75
  when it is lower and nothing is painted yet), **Clear mask**, and with the brush on a
  **Brush** slider (radius 1 to 15 % of the image's shorter side, shown as the diameter)
  and a line of help. The primary button reads **Inpaint** when something is painted.
- **Result panel**: while the shown image is the Edit source, the mask is drawn over it
  in translucent red. With the brush on, a left drag on the image paints, a right drag
  erases, and a ring shows the brush under the pointer. The part of the image under the
  Info column is not painted.
- **Controller** (`ImageGeneratorController::update`): the mask belongs to the Edit
  source. Another source, or leaving Edit, drops the mask and turns the brush off.
  Selecting another image only hides it. `launchGeneration` copies a non-empty mask into
  the run's parameters; the settings themselves never hold it, so presets and Reuse do
  not carry a mask.
- After a run the new image is selected and the mask is kept on the source: Inpaint
  again gives another try of the same area. To go on from a result, click Edit on it
  (new source, no mask).
- With a mask painted the progress bar spans the base pass only, and the card notes that
  hires is not applied.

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
