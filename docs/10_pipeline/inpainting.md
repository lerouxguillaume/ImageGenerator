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
  source is a gradient around it. The width can be set (`GenerationParams::maskFeather`,
  `featherRadiusFor`, since 2026-12-06): 0 (a hard edge) to 64 px at the size of the
  run; -1, the default, is the rule above. A wider edge regenerates more around the
  area: the latent mask below covers the whole soft edge.
- **Latent mask** (`toLatent`): one cell per 8 x 8 pixels, 1 as soon as the soft edge
  touches the cell. Hard on purpose: a half-kept cell would be the average of two noisy
  latents.
- **What the area starts from** (`fillFromSurroundings`, `GenerationParams::maskFill`,
  since 2026-12-05): by default the source as it is (`MaskFill::Original`). The run
  starts from the encoded source plus noise scaled by the strength, so below strength 1
  the large shapes under the mask come back in the new content, and at strength 1 the
  source is not read at all (the run starts from noise alone, also outside what
  continues into the area). With `MaskFill::Surroundings` the pixels of the painted area
  (not its soft edge) are first replaced by the colours around it spread inward: the
  image at halved sizes, each made from the known pixels of the finer one, then each
  unknown pixel read back from the coarser level. What was there is gone, the light and
  the colours of the place stay. The filled copy is what is encoded; the source kept
  for the end is the real one, so nothing of the fill is in the saved image except
  through the generation. An image painted all over starts from mid-grey.
  Two more fills (since 2026-12-06), used the same way: `MaskFill::Colour`
  (`fillWithColour`, one colour, `GenerationParams::maskFillColour`, mid-grey unless
  given) and `MaskFill::Noise` (`fillWithNoise`, random pixels). The noise comes from a
  generator of its own that starts from the same state each time: the same mask gives
  the same pixels, so an image is made again from its seed alone and the run's own
  draws are not shifted. The noise is in the pixels, before the VAE; noise put in the
  latent itself is another method, not built.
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
  60 px) gets few latent cells and comes out soft. For the faces of a finished image
  the detailer does it: the area alone at the model's size, then laid back
  (docs/10_pipeline/detailer.md). For an area painted by hand it is not built.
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
  and a line of help. With the brush on or something painted, a line "The painted area
  starts from" and four buttons on two rows, **The image**, **Its surroundings**, **A
  colour** and **Noise** (`maskFill`; it stays as set for the session and is not saved
  in presets). With **A colour**, a row with a swatch and a field of six hex digits
  (`fillColourField`, read when it loses the focus, on Enter or Tab and before a run;
  Escape forgets what was typed; anything but six digits keeps the colour). Under them a **Soft
  edge** slider (`maskFeather`): "Auto" at the left end, then 0 to 64 px; kept for the
  session like the fill. The primary button reads
  **Inpaint** when something is painted.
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

The record's `img2img` entry gets `"inpaint": true`, `"fill"` when the area did not
start from the source (`"surroundings"`, `"colour"` with `"fillColour": "rrggbb"`,
`"noise"`), and `"feather": N` when the soft edge was set; Info shows `SOURCE  <file>,
strength S, inpainted` (`inpainted over its surroundings`, `over a plain colour
(#rrggbb)`, `over noise`, `soft edge N px`), and Reuse notes that the source and the
mask are not restored. The mask is not saved.

## Headless

    ./image_generator --headless-generate --model DIR --prompt "..." --seed N \
        --init source.png --mask mask.png --strength 0.75 --out out.png

`--mask-fill surroundings` starts the painted area from the colours around it
(`original`, the default, is the source as it is); `--mask-fill colour` from mid-grey,
`--mask-fill colour:RRGGBB` from that colour, `--mask-fill noise` from random pixels. `--mask-feather N` sets the soft
edge in pixels at the size of the run (0 to 64; without it, the rule of the size).

Seen on the Linux CUDA build with `perfectdeliberate_v5SD15`, 512 px, 20 steps
(2026-12-04): a stone monument replaced by a barrel (21 % of the image, strength 0.9), a
helmet replaced by a bare head (1 %, strength 0.75). Not run: SDXL, Windows.

The fill from the surroundings, seen on one image (2026-12-05, same build and model): a
red barn, the mask over its window and its double door (10 % of the image), the prompt
`red wooden barn wall, planks, photo`.

- The default gives the same file as the build of before the fill (the mask is now
  prepared before the source is encoded: the order changed, not the values).
- Strength 0.75: with the default the window and the door come back at their places,
  redrawn; with the fill they do not: the model draws other openings elsewhere in the
  area (two small windows, an open door). So the fill does remove what was there, and
  the prompt alone did not keep the model from drawing a barn's doors.
- Strength 0.95: the two images are nearly the same. That close to full strength the
  source counts for little, with or without the fill.
- No seam at the edge of the area on any of the four.

One image, one model: not enough to say when the fill should be the default.

The colour and noise fills have not been seen on an image yet (`qa.md`). At strength 1
no fill matters: the source is not read.
