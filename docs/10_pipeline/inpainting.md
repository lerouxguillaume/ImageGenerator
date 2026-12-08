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
- **Latent mask** (`toLatent`): one cell per 8 x 8 pixels, graded (since 2026-12-06,
  after QA pass 16): 1 when a pixel of the cell is painted, 0 when the soft edge does
  not touch it, and in between the mean of the soft edge over the cell. The value is
  never a mix of two latents (a half-kept cell would be the average of two noisy
  latents, which blurs): it says for which part of the steps the cell is free, below.
  With a hard edge (`--mask-feather 0`) every cell is 0 or 1.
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
  step the cells still held are set to the source latent plus the start noise times
  the sigma the step ends at. A cell is held while its mask value is at most the part of
  the pass's steps still to run: a cell at 0 is the source to the end, a cell at 1 is
  never held, and a cell of the soft edge at 0.3 is held for the first 70 % of the steps
  and then drawn freely, from the source at that noise level, for the last 30 %. So the
  nearer a cell is to the kept image, the less it changes, and the soft edge is one
  picture that goes from the source to the new content. (Known elsewhere as soft
  inpainting or differential diffusion.) Before, the whole soft edge was redrawn freely
  and the paste back faded that redraw into the source: where the two differed, an
  object across the edge came out as a ghost (QA pass 16: 44 px of the source at the
  join of an extension). The start noise is the one the run began with, so a mask
  adds no random draw: the same seed gives the same image, and img2img without a mask is
  unchanged. An image with a soft edge made before this change is not made again
  identically from its data.
- **At the end** (`pasteBack`, an image post-processor): the decoded image is laid over
  the source through the soft mask. Outside the soft edge the saved pixels are the
  source's own, not a trip through the VAE.

## Extending the image (outpainting)

Built on 2026-12-06. The image gets a band on one or several sides and the run draws
it: the same inpainting run, on a larger canvas, with the band as the painted area.

**The rule** (`outpaint::plan`, `src/outpaint/OutpaintPlan.{hpp,cpp}`, domain-tested; no
image library and no model):

- The source is first taken to the size an Edit runs it at (`imagesize::forSource`).
- Each side asked is rounded to a multiple of 64; a side that was asked gets at least 64.
- The canvas stays within what the family takes (image_size.md: longest side, most
  pixels). What is added is reduced, 64 at a time from the largest side; the source
  never is. SD 1.5: 512 × 512 and 256 on the right is 768 × 512. SDXL: 1024 × 1024 and
  512 on the right is 1536 × 1024, the family's most pixels; a second 512 does not fit.

**In the pipeline** (`extendSources`, `src/sd/SdPipeline.cpp`, after the model's
description is read and before the size of the run is set):

- `GenerationParams::extend` (`outpaint::Sides`: left, top, right, bottom, in pixels).
- The source becomes the canvas: the source at its place, and the band given the colours
  of the image's edge spread outward (`fillFromSurroundings`). So the band has a start
  that belongs to the image whatever the fill: with `MaskFill::Original` the run starts
  from those colours; the three other fills replace them, in the band and in a painted
  area alike.
- The mask becomes white over the band. A mask that came with the source is kept, at its
  place: one run can extend and repaint.
- The size of the run is the canvas's. A size asked for (`--width` / `--height`) is not
  followed, with a warning.
- The soft edge, when none is asked, is `outpaint::featherRadius`: 48 px at 512, 64 px
  at 1024, wider than a painted area's (and it applies to a painted mask of the same
  run too).
- From there on nothing is special: the steps, the paste back and the hires rule are
  those of an inpainting run.

It stops with an error, before the model is loaded, when there is no source image, when
nothing can be added (the image is already as large as the family takes), and when the
model's UNet or VAE encoder has a fixed size (the canvas would be squashed to the
model's size). A run on an image in memory (the detailer) ignores `extend`.

**Headless:** `--extend left=256,right=128` on `--headless-generate` with `--init`
(`left`, `top`, `right`, `bottom`, each once, 0 to 2048; `headless::extendOf`).

**In the window:** a row "Extend the image" on the Edit card, under the mask buttons,
on a model that takes other sizes (`SettingsPanel::extendAvailable`).

- Four buttons, **Left**, **Top**, **Right**, **Bottom**, each on or off. The first one
  turned on raises the strength to 0.9 when it is lower (`outpaint::kStartStrength`).
- With a side on: a slider **Added on each side** (64 to 512 px by 64, the same on every
  chosen side: `extendAmount`), a line with the size before and after (`512 × 512 →
  768 × 512`, with "(the most this model takes)" when less than asked fits), a line of
  help ("The prompt says what goes in the added part"), then the fill buttons and the
  Soft edge slider of a painted mask, under "The added part starts from" (that line
  when a side is chosen and nothing is painted, the brush on or not; "The painted area
  starts from" as soon as something is painted).
- The primary button reads **Outpaint**; the SIZE card reads `768 × 512, the source
  image extended`; the progress bar spans the base pass only, as with a mask.
- The sides belong to the Edit source, like the mask: another source, or leaving Edit,
  clears them. They are not saved in presets. After a run the new image is selected and
  the sides stay on the source: Outpaint again is another try. To extend further, click
  Edit on the result.
- `jobbuilder::build` drops an extension without a source or on a model with a fixed
  size.

**Generation data:** the `img2img` entry gets `"extend": {"left", "top", "right",
"bottom"}`, as run (not as asked). Info shows `SOURCE  <file>, strength S, extended by
256 px on the right, inpainted`, the history the same words. `--from-image` gives the
extension again and does not ask for the recorded size.

**Seen** (2026-12-06, Linux CUDA, 20 steps, one seed each):

- SD 1.5 (`perfectdeliberate_v5SD15`), a cottage in a meadow, 512 × 512, 256 px on the
  right, the image's own prompt:
  - strength 0.75: a branch of leaves in the foreground over a blurred field (the
    smooth colours the band starts from come back as blur);
  - strength 0.9: the hills, the trees and the meadow continue; with the soft edge of a
    painted area (8 px) a faint vertical line in the grass at the join, with 48 px none;
  - strength 1.0, and noise at 0.9: a second cottage. The prompt names the cottage, so
    it is drawn again. With a prompt of the scene only (`green meadow, hills, trees,
    blue sky with clouds, photo`) the band is meadow and hills.
- SDXL (`juggernautXL_ragnarokBy`), a lighthouse on a coast, 1024 × 1024 to 1536 × 1024,
  strength 0.9, soft edge 64 px: the cliff, the rocks and the sky continue, no join to
  see; a faint second lighthouse (the prompt again). 188 s for the 18 steps, about 10 s
  per step, against 0.66 s for a plain run at that size (`backlog.md`).
- An extension made again with `--from-image` gives the same file, byte for byte.
- The window under a nested display, SD 1.5: the row, the slider, an Outpaint run of
  384 px on the right, its Info and its history.

Not seen: Windows, left / top / bottom alone on an image, several sides at once on
SDXL, an extension with a painted mask, with a LoRA, with a ControlNet.

## A new subject in an empty area

Tried on 2026-12-06 (wishlist no. 16), same SD 1.5 image: a rectangle of empty meadow
(20 % of the image), the prompt `a brown horse standing in a green meadow, photo`. A
horse is drawn with the default fill at strength 0.9, with noise at 0.9 and with noise
at 1.0: the fill made little difference. In all three it is cut at the edge of the
area (no head): the model places the horse for the whole image and only the painted
part is kept. Composing the subject inside the area is the "only the masked area" run
below, not built.

## What it does not do

- Hires fix is ignored on any Edit (logged; since 2026-12-06 an Edit without a mask
  too: `planHires`, and `jobbuilder::build` for the window). The mask has the size of the base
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
  in presets). With **Noise** and a strength under 0.90
  (`inpaint::kNoiseFillMinStrength`) a line says "Noise needs a strength of 0.90 or
  more": below it the random pixels stay in the result, as grain or as they are. With **A colour**, a row with a swatch and a field of six hex digits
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
