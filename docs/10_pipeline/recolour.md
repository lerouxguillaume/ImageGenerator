# Recolour

A painted area of an image given a new colour, its lighting kept: a coat made blue with
its folds and the tint of the light still on it. A pixel operation: CPU only, no model,
no generation. Built on 2026-12-06 (wishlist no. 18, `roadmap.md`).

## The rule (`src/recolour/Recolour.{hpp,cpp}`, domain-tested)

`recolour::apply(image, mask, w, h, channels, colour)`, in CIE L\*a\*b\* (lightness, and
two axes of colour; the conversion is in the same file, no image library):

- The mean colour of the area (where the mask is at least 0.5) becomes the target
  colour.
- Each pixel keeps its own difference from that mean, in lightness and in colour. The
  shadows, the highlights and the tint of the light are differences from the mean, so
  they stay, moved to the new colour.
- A result too vivid for a screen (a very dark, very saturated blue) is made less vivid
  until it can be shown, its lightness and hue kept. Cutting each channel at 0 or 255
  would change the lightness instead.
- Through the soft edge of the mask the new pixel and the old one are blended.

What follows from the rule: the whole area takes one colour. An area that holds two
things (a coat and the wall behind it) gets both recoloured, so the result is only as
good as the mask. A white or black area has little to keep and comes out flat.

## A file (`src/recolour/RecolourFile.{hpp,cpp}`)

`recolour::recolourFile(request)` reads the source, takes the mask from a file or from
memory (any size, resized to the image; white = recolour), gives it the soft edge of
inpainting (`inpaint::feather`, `featherRadiusFor`: by the size of the image unless set)
and writes a new PNG at the source's own size. Nothing painted is an error.

The new file carries the source's generation data plus a `recolour` entry (`source`:
file name, `colour`: six hex digits), as an upscale does. Info shows `COLOUR  an area
recoloured in #rrggbb` and `FROM  <source>`; the history of the image
(generation_data.md) counts it as a step.

## The window

On the EDITING SOURCE card, once something is painted: a line "Recolour the painted area
(no generation)", a swatch, a field of six hex digits (`recolourField`, handled like the
fill's colour field: read on Enter, Tab or when it loses the focus, Escape forgets) and a
**Recolour** button. The click starts a job (`ImageGeneratorController::launchRecolour`,
`GenerationService::runRecolour`): the painted area of the source, with the card's Soft
edge, in a new image of the output folder, which is then selected. The source and its
mask stay as they are: another colour, or Inpaint, can follow. The button does nothing
while another job runs. The colour is kept for the session, not saved in presets.

## Headless

    ./image_generator --headless-recolour --in x.png --mask m.png --colour RRGGBB --out y.png

`--mask-feather N` sets the soft edge in pixels (0 to 64).

## Seen

On Linux (2026-12-06): headless on one SD 1.5 image (a round area made blue, the fur's
shading kept), and in the window under the nested display (a painted band made green,
the new image selected, its Info and history). Not seen: an outfit in a strongly lit
scene, which is what the wishlist asked it for; Windows.
