# A prompt per region

Two subjects in one image, each in its place: the elf on the left, the wolf on the
right. With one prompt the traits of one go to the other, or one of the two is missing
(the comic-strip tests, `roadmap.md`). Here each region of the image has its own text.

State on 2026-12-08: built on the command line and in the window (the `REGIONS` card),
and kept in the generation data and in presets. The rules are in `domain_tests`; some
twenty images were made on SD 1.5 and two on SDXL (Linux CUDA), the card seen working
once in the window on Linux. Nothing was run on Windows. What was seen and what is left
to see are at the end.

## The method

No re-export and no change to the models: the UNet is run as it always is, more often.
At each step (`runCond`, `src/sd/SdUNet.cpp`):

1. the negative prompt's run, as without regions (none at guidance 1);
2. one run per region, on the **whole** latent, with that region's text;
3. one more run with the main prompt alone, only where it has a weight (below);
4. the results of 2 and 3 are mixed per latent cell by the weights of the pass, which add
   up to 1 in every cell. The mix takes the place of the conditional result: the CFG
   blend and the rescale (cfg_guidance.md) then apply as they do without regions.

The runs follow one another at batch 1, as the two of a plain step do: no more memory on
the card, more time. A step makes 2 runs without regions, 3 with two regions, 4 with two
regions and a base weight. A ControlNet runs inside each UNet run (controlnet.md), so it
is run as often.

A run without regions takes the path it always took: the same calls, the same log lines.

Known limit of the method: each region's run draws its subject over the whole image and
only the mix keeps it in its place. A subject can be cut at the border between two
regions, and the image can come apart into two pictures. The base weight is the usual
answer. The other known method masks the cross-attention inside the UNet: one run, but a
re-export of every model. Not built.

**LoRAs are not per region.** They are merged into the UNet's weights at load
(docs/30_lora/lora_overview.md): every LoRA of the run acts in every region. The
regions separate the trigger words, not the LoRAs.

## The rules (`src/region/RegionPlan.{hpp,cpp}`, domain-tested)

No image library and no model in this file.

- **A region** (`region::Region`): a rectangle in fractions of the image (0 = left / top,
  1 = right / bottom) and a text. Fractions, so that the base pass and the hires pass
  each make their weights at their own latent size.
- **What can be run** (`check`): 4 regions at most (`kMaxRegions`), each inside the image
  and at least 0.05 of it on each side, each with a text; a base weight from 0 to 0.9
  (`kMaxBase`). Anything else is an error before the model is loaded.
- **The text of a region** (`textOf`): the region's own text, then the main prompt, joined
  by a comma. So the main prompt says what is common (the place, the light, the style)
  and a region what is drawn there, which comes first. The negative prompt is one for
  the image.
- **The weights** (`weights`), one map per region and one for the main prompt alone, on
  the latent grid of the pass:
  - a region weighs 1 inside its rectangle and 0 outside, with a soft border centred on
    each edge: `softCells`, a sixteenth of the grid's shorter side (4 cells at 512 px,
    8 at 1024). An edge on the image's own border is not softened;
  - where regions overlap, each gets its share of the cell;
  - what no region covers goes to the main prompt alone;
  - the base weight is given to the main prompt alone in every cell, the regions sharing
    what is left.
  With base 0 and regions that cover the image the main prompt alone has no weight
  anywhere and its run is not made (`restUsed`).

## In the pipeline

- `GenerationParams::regions` and `regionBase`. A run on an image in memory (the
  detailer) ignores them. The numbers are rounded to four decimals before anything
  else (`region::rounded`): the run uses what the generation data keeps.
- `runPipelineImpl` (`SdPipeline.cpp`) checks them before the load and logs one
  `Region i: left 0 to 0.5, top 0 to 1: <text>` line each, then, after the text:
  `Regions: 2, the main prompt alone not run: 3 UNet runs per step`.
- **Text.** `planPrompts` cuts every text of the run (the two prompts and the regions')
  and gives them all the same number of chunks: the UNet step has one text shape. On
  SDXL each region has its own pooled vector; all are encoded before the text encoders
  leave the card. The kept text of the last run (pipeline_orchestration.md) has the
  regions' texts in its key and keeps what they gave: the same two prompts with other
  region texts are encoded again; other rectangles with the same texts are not.
- **Per pass.** `Conditioning` carries the encoded regions, the rectangles and the base;
  `setRegionWeights()` (`SdUNet.cpp`) makes the weights of a pass in its
  `PassGeometry`, for the base pass and for the hires pass (`SdHires.cpp`), next to
  `setControlImage()`.
- Inpainting and img2img are not concerned: they act on the latent after the step.
- In the log of a step: `main prompt: … ms` when it runs, `region i: … ms` each, then the
  `cond:` line with the total.

## Command line

On `--headless-generate` (and a line of `--headless-sequence`):

```
--prompt "forest clearing at dusk, storybook illustration" \
--region "0,0,0.5,1:an elf woman with silver hair, green cloak" \
--region "0.5,0,1,1:a grey wolf sitting" \
--region-base 0.2
```

- `--region "left,top,right,bottom:text"`, once per region (`headless::regionOf`). The
  text is everything after the first colon.
- `--region-base W`: the weight of `--prompt` alone over the whole image, 0 (default) to
  0.9 (`headless::regionBaseOf`). Needs a `--region`.

## Generation data

Since 2026-12-08 (docs/10_pipeline/generation_data.md): the record has `regions` (the
rectangles as run, the texts as given) and `regionBase`.

- **Info column and `--headless-info`**: one `REGION` row per region, under the prompt:
  where it is (`region::place`: `left half`, `right half`, `top half`, `bottom half`,
  `left third`, `middle third`, `right third`, `whole image`, else `25 to 75 % across,
  0 to 50 % down`), then its text. The weight of the prompt alone, when there is one,
  has a row of its own after them: `everywhere: the prompt alone at 0.2` (until
  2026-12-08 it was written on the first region's row, and the three columns read as
  percentages).
- **`--from-image`** takes the regions and the base of the image (`sd::applyRecord`).
  A `--region` on the command line replaces all of them; `--region-base` alone changes
  the base only.
- **Reuse** in the window: see "The window" below.
- An upscale, a detail and a recolour copy the record of their source, regions
  included.

Seen (SD 1.5, Linux CUDA): an image made with two regions at `0.4567891` and a base of
0.15, then made again with `--from-image` alone: the two files are the same bytes.

## The window: the `REGIONS` card

Under the `PROMPT` card, which stays the main prompt in either of its forms (Classic or
Blocks). A switch, `A text for each part of the image`; off, the card is that row.

- **Layout**: three buttons, `Left | Right`, `3 columns`, `Top | Bottom`: the image cut
  into two or three equal parts (`region::Layout`, `region::kLayouts`). No rectangles
  and no painted regions in the window.
- **A small picture of the image**, in the shape of the run's size, cut as the layout
  cuts it, each part with the first letter of its name; a part with a text is lit.
  Beside it: `3 passes per step instead of 2` (the negative prompt's pass, one per text,
  one for the prompt alone when a part is empty), or `No text yet: a run without
  regions`; and `An empty field: the prompt alone there`.
- **One field per part**, two lines, named `Left`, `Middle`, `Right`, `Top`, `Bottom`.
  They come after the prompt fields in the Tab order. When the layout changes the texts
  follow their part (`region::withLayout`, domain-tested): a layout of two parts shows
  the first and the last text, so `Right` stays the right text from three columns to
  two and back, and `Left | Right` becomes `Top | Bottom` as it is; the middle text is
  put aside, not shown, and comes back with three columns. (Until 2026-12-08 they were
  kept by position: the middle text came under `Right`.)
- **Token count** in the header, as the `PROMPT` card has its own: that of the longest
  region text with the prompt after it (`19 / 75 tokens with the prompt`, the chunks
  when there are several, red when the end is not read).

The rules are headless (`src/region/`, `domain_tests`):

- `region::Card` is what the card holds, a layout and its texts. `fromCard()` gives the
  regions: one per part with a text. A part left empty gives none, so its place goes to
  the main prompt alone; a card without any text is a plain run. `cardOf()` goes back
  from regions to the card when they are the parts of one layout.
- `jobbuilder::build` takes the card's regions when the switch is on and none when it is
  off; the weight of the prompt alone (`--region-base`) is not in the window and is 0.
- Each text is parsed and compiled like the prompt before the run
  (`compiledRegionCard`, `ImageGeneratorController.cpp`), so weights `(text:1.3)` are
  written one way.
- The card works with an Edit, a mask, an extension, a hires pass and a ControlNet:
  nothing is turned off for it.
- **Reuse** (`gallery::planReuse`, `ReusePlan::regions`): an image whose regions are the
  parts of a layout turns the card on with that layout and the texts; an image without
  regions turns it off. Regions that are no layout's parts (made from the command line)
  are not restored, and Reuse says `Made with 2 regions that are not a layout of the
  Regions card: not restored`; a weight of the prompt alone, `Regions: the weight of
  the prompt alone (0.2) is not restored`.
- **Presets** keep the card when it is on with a text (docs/80_presets/preset_overview.md);
  a preset without it turns the card off, the fields keeping what they held.
- The card starts off at each launch: nothing of it is in `config.json`.

Seen in the window (Linux, through Xephyr, SD 1.5 at 768 x 512): the card turned on, the
three layouts, two texts typed with Tab between them, the count and the passes; a
generation (the log has the two `Region` lines and `3 UNet runs per step`); Info with
its two `REGION` rows; Reuse giving the card back after it was turned off and put on
another layout; a preset saved and applied the same way.

## The detailer on such an image

A face is redrawn with the text of the region its centre is in, then the main prompt
(`region::regionAt`, `region::textOf`; `Detailer.cpp`): the smallest region when several
hold the point, the main prompt alone when none does. The redraw itself is one plain
run, not a run per region. The log says `Detail: face 1 is in the region left half:
redrawn with its text`. The regions come from the image's generation data, in the window
and with `--headless-detail`.

Seen once (SD 1.5, Linux CUDA, the elf and the knight with the pose ControlNet, 768 x
512): two faces found, each said to be in its half and redrawn with its text; the elf
keeps her silver hair and pointed ear, the knight his short dark hair.

## Not built

- In the window: the weight of the prompt alone, parts of unequal size, painted regions.
- A weight per region; a negative prompt per region.

## Seen (2026-12-08, Linux CUDA, SD 1.5)

`perfectdeliberate_v5SD15`, 768 x 512, 25 steps, CFG 7, the main prompt `forest clearing
at dusk, storybook illustration`, the left half `an elf woman with silver hair and a
green cloak`, the right half `a grey wolf sitting`. One image per seed.

- **A run without regions is unchanged**: the SD 1.5 goldens match exactly (`c1` to `c4`).
- **Time**: 133 ms per step plain, 199 ms with two regions, 262 ms with two regions and
  a base weight: 1.5 and 2 times, the count of UNet runs.
- **The plain prompt** ("… on the left, … on the right", seed 3): two elves and no wolf.
- **The border** between the two halves is not visible in any image: one forest, one
  light.
- **The subjects**, seeds 3 to 7 at base 0, with the two orders of a region's text:

  | Seed | Main prompt first | Region's text first (kept) |
  |---|---|---|
  | 3 | wolf on the right, no elf | wolf on the right, no elf |
  | 4 | elf on the left, two wolves on the right | elf on the left, wolf on the right |
  | 5 | elf on the left, wolf on the right | elf on the left, wolf on the right |
  | 6 | one figure: a wolf in the green cloak | elf and wolf, side by side at the middle |
  | 7 | a small elf against a large wolf, at the middle | elf left of the middle, a small animal at the middle |

  Both subjects apart in 3 of 5, then in 4 of 5: five seeds do not tell the two orders
  apart for sure. The region's text first is kept: it never did worse.
- **Base 0.2** (seed 3, main prompt first): the same image as base 0, still no elf.
- What goes wrong is the place more than the traits: with a subject on each side of the
  middle, the two are drawn close to the border, and at seed 3 the left half stays
  empty. No elf with a wolf's fur or wolf in elf's clothes with the region's text first.

### With a pose ControlNet

The same model, size and settings, `control_v11p_sd15_openpose` with `--control-pose` on
a photo of two people side by side (the knight of `scripts/golden/detect/` pasted
twice), seeds 3 to 5. The left half `an elf woman with long silver hair and a green
cloak`, the right half `a knight in black armor with a red cape, short dark hair`;
against the one prompt "<elf> on the left, <knight> on the right, <main prompt>".

| | One prompt | Two regions |
|---|---|---|
| The elf | in plate armour in all three, a red cape in one | green cloak and dress, silver hair, no armour, in all three |
| The knight | a long-haired woman in all three, with elf ears in two | a man with short dark hair, armour, red cape, no elf ears, in all three |
| Per step | 193 ms | 288 ms |

The pose puts each figure in its half and the regions give each its text: the traits
stay with their character in 3 of 3, where the one prompt mixes them in 3 of 3. No
visible border. Small misses with regions: the armour is steel and not black, and the
elf's dress has a red panel at one seed. A pose only describes people: the wolf cannot
be placed this way.

### SDXL, with a pose ControlNet

`juggernautXL_ragnarokBy`, 1216 x 832, 20 steps, CFG 6, `control_sdxl_openpose`, the
same photo and the same two texts, seed 3 only: one image each way.

| | One prompt | Two regions |
|---|---|---|
| The elf | silver hair and green cloak, with a black breastplate, a steel shoulder piece and arm pieces | silver hair, green cloak and dress, leather bracers, no armour |
| The knight | a man with short dark hair, dark armour, red cape | black armour and red cape, seen from behind with a helmet on |
| Per step | 0.54 s | 0.81 s |

SDXL mixes the two less than SD 1.5 with one prompt; the regions take away what was
left (the elf's armour). No visible border. The step is 1.5 times the plain one here too,
so nothing went past the card's memory with the full-size pose ControlNet run three
times a step. The knight from behind: one seed, not known whether it is chance.

## Seen on Windows (QA pass 20, 2026-12-08, exe `6931f6d`, 12 GB)

The texts of the sections above, the wolf as `a grey wolf sitting`; headless and from the
`REGIONS` card (`qa-report-20/report.md` on the share).

- **A run without regions is unchanged**: four images of QA pass 19 made again are the
  same files.
- **Time**: 1.5 times the plain step with two regions, on SD 1.5 (199 to 202 ms against
  133) and on SDXL at 1216 x 832 (530 to 534 ms against 353 to 355); the same with a
  pose ControlNet (SDXL 805 ms against 540, SD 1.5 295 against 195). Three regions, or
  two with a base weight: 267 ms on SD 1.5. No run out of memory.
- **Without a pose, both subjects each on its side**: SD 1.5, 3 of 5 with regions (the
  elf missing in two) against 1 of 5 with one prompt; SDXL (juggernautXL, the panel of
  the comic-strip tests), 3 of 3 against 1 of 3, the two near the middle and touching.
  No visible border.
- **With a pose** (elf and knight, three seeds each): the traits stay with their figure
  in 3 of 3 on SDXL and 3 of 3 on SD 1.5, and are mixed in all six with one prompt.
- **Three regions, and two with `--region-base 0.2`**, seed 1 only: the subjects are
  merged in both (a wolf-man in the knight's cape; a wolf with human legs), no elf.
- **With a hires pass** (SD 1.5, scale 1.5): the regions run in both passes, no border
  in the larger image.
- **From the card**: the same image as the headless run, pixel for pixel (SD 1.5, and
  with the pose ControlNet); Reuse, presets, Blocks, an Edit with a mask and the
  detailer behave as written above.
- What it found wrong is small and in `backlog.md` ("From QA pass 20"): the texts when
  the layout changes, the chosen layout button, two messages, two rows of
  `--headless-info`.

## Seen (2026-12-08, Linux CUDA): more seeds, three regions, a depth or an edge ControlNet

67 images, one per seed, counted by eye. The texts of the sections above (the elf, the
wolf as `a grey wolf sitting`, the knight), no negative prompt. The images and their
contact sheets are not in the repo (`~/sd_models/experiments/regions_2026-12-08/`, the
sheets also in `region-experiments/` on the share).

### SD 1.5 without a ControlNet

`perfectdeliberate_v5SD15`, 768 x 512, 25 steps, CFG 7.

| Regions | Base | Seeds | Seen |
|---|---|---|---|
| elf left half, wolf right half | 0 | 1 to 7 | both subjects in 5 of 7, each clearly on its side in 3; no elf at seeds 1 and 3 |
| the same | 0.2 | 1 to 5 | nearly the same images as base 0: both in 3 of 5 |
| the same | 0.4 | 1 to 5 | worse: both in 2 of 5, the wolf small or half hidden |
| elf at 0 to 0.4, wolf at 0.6 to 1 | 0 | 1 to 5 | both in 1 of 5, well apart in that one; a man with a wolf's head at another seed, no elf in three |
| elf, knight, wolf in thirds | 0 | 1 to 5 | all three in 0 of 5: the elf never appears and the left third stays empty; a wolf in the knight's cape in two |
| the same thirds at 1024 x 576 | 0 | 1 to 5 | all three in 1 of 5, in their order in that one |

- Seeds 3 to 7 of the first row are the images of the table further up.
- The base weight does not bring a missing subject back, and at 0.4 it loses one more.
- Regions that do not touch do not place better: the band between them is not what
  keeps the subjects at the middle.
- Three regions fail at both sizes: the thirds being narrow (256 px at 768) is not the
  whole cause.
- A wolf with human legs, or a man with a wolf's head, comes back in every row. Not
  looked into ("sitting" read as a person's pose is a guess).
- Per step: 0.20 s with two regions, 0.26 s with three or with two and a base, 0.45 s
  with three at 1024 x 576.

### SD 1.5 with a depth or an edge ControlNet

The control image is the image of seed 5 above (the elf on the left, a standing wolf on
the right), given with `--control-depth` (`control_v11f1p_sd15_depth`) or
`--control-canny` (`control_v11p_sd15_canny`). Seeds 3 to 7; seed 5 is the source's own.

| | Text | Seen |
|---|---|---|
| depth, strength 1 | one prompt ("elf on the left, wolf on the right, ...") | elf and wolf in their place in 5 of 5; the wolf wears a green scarf in one |
| depth, strength 1 | two regions | in their place in 5 of 5, nothing of one on the other |
| depth, strength 0.5 | two regions | the same, 5 of 5 |
| canny, strength 1 | two regions | the same, 5 of 5 |

- The picture places what the regions alone do not: seed 3, which has no elf without
  it, has both with it.
- The picture wins over the text: the wolf stands, as in the source, though its text
  says `sitting`. With the same depth and other texts (the knight on the left, `a white
  tiger sitting` on the right, seeds 3 to 5, regions or one prompt): a white tiger in
  6 of 6, standing, some with a wolf's muzzle; the knight is a figure in a red hooded
  cloak, no armour, in 6 of 6. The depth of a cloaked figure gives a cloaked figure.
- The depth or the edges of a finished image fix the whole scene, the trees included:
  the seeds differ by the light and little else, at strength 0.5 too.
- Per step: 0.29 s with two regions and either ControlNet, 0.20 s with one prompt.

### SDXL with the mid-size depth ControlNet

`juggernautXL_ragnarokBy`, 1216 x 832, 20 steps, CFG 6, seeds 1 to 3,
`control_sdxl_depth_mid` with the depth of the seed 2 image of the first row.

| | Seen |
|---|---|
| two regions alone | both in 2 of 3, touching at the middle; at seed 3 the elf and a tail |
| two regions and the depth | both in 3 of 3, where the source has them, nothing of one on the other |
| one prompt and the depth | both in 3 of 3; the wolf has long silver hair in two |

- The regions keep what the depth alone does not: the traits of one subject off the
  other (SD 1.5 one image of five, SDXL two of three).
- The source had the two at the middle, so this shows a layout kept, not two subjects
  moved apart.
- Per step: 0.54 s with two regions, 0.63 s with the depth too, 0.43 s with one prompt
  and the depth. The card peaked at 12.1 GB with the depth, no step slower.

## Read (2026-12-08): what others found on this method

From web search summaries; the papers themselves were not opened, and each number comes
from its paper's own setup.

- The method here (the predicted noise mixed per latent cell, one UNet run per region)
  is MultiDiffusion's, and the "Latent" mode of the A1111 Regional Prompter.
- It places little. On COCO 2014 (mAP at IoU 0.3, arXiv 2304.03373, table 3):
  MultiDiffusion 22.3, Stable Diffusion with no control 19.2, GLIGEN (trained with
  boxes) 62.8.
- A missing or fused subject is a known failure of the layout methods that train
  nothing (LoCo, arXiv 2311.12342); one report shows MultiDiffusion letting one
  subject take the whole image. The same as the missing elf and the wolf with human
  legs above.
- MultiDiffusion's authors added a "bootstrapping" phase for it (arXiv 2302.08113,
  section 4.2): in the first 20 % of the steps each region's run sees its subject on a
  plain background, so the subject starts inside its mask. Not built here. No
  measurement of what it gains was found.
- The attention layers mix features across the image, so traits pass between subjects
  that look alike whatever the regions (ECCV 2024, paper 02245).
- The Regional Prompter's README names its attention mode as the one to use normally,
  and its latent mode as slower and of use to keep LoRAs apart.
- Not found: a count of how often a subject is missing with three regions.

So what the regions can be said to do: keep the traits of one subject off the other.
Not: place the subjects. The run above says the same.

## To see

- The bootstrapping phase of MultiDiffusion (above): no re-export, a change to what
  each region's run is given in the first steps.
- A subject drawn in its place in a second run: the scene first, then an Edit with a
  mask where the subject goes and its text as the prompt. The mask gives the place and
  the rest of the image is not redrawn. Not run; what is not known is how often a
  model that is not an inpainting model draws a whole subject in an empty area. Its
  fallback: the subject of another image laid there roughly, then redrawn (the app
  has nothing to cut a subject out of its background).
- A rough picture made by hand as the control image (grey shapes where each subject
  goes) instead of the depth of a finished image: whether it places the subjects and
  leaves their shape, their pose and the rest of the scene to the text (`roadmap.md`,
  "A prompt per region: what is left").
- Why a subject is missing or merged with regions alone (the elf with three regions,
  the wolf with human legs): not looked into.
