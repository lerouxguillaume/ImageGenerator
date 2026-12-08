# Generation data in the PNG

Each image generated in the app carries what produced it, as text chunks inside the PNG.
The file is the only record: there is no database and no side file, so the data survives
a copy, a move or a rename. Code: `src/gallery/ImageMetadata.{hpp,cpp}` (headless,
covered by `domain_tests`).

State on 2026-12-04: the data is **written**, **shown** (the Info column of the result
panel) and **reusable** (the Reuse button); both are described in
docs/70_ui/ui_architecture.md.

---

# What is written

Two chunks, placed right after the PNG header chunk:

| Keyword | Content |
|---|---|
| `image_generator` | The app's own record, JSON, with a `version` (1). The one the app reads. |
| `parameters` | The same settings as the text the common Stable Diffusion tools write and read. |

A chunk is `tEXt` when its text is pure ASCII and an uncompressed `iTXt` (UTF-8)
otherwise, so an accented prompt is kept as typed.

The record (`gallery::GenerationRecord`):

- `prompt`: the prompt as typed, as `Prompt` DSL JSON (same shape as in `presets.json`),
  before the model's quality boosters are added. A prompt written in blocks also has its
  `blocks` (docs/85_prompt/prompt_dsl.md); Reuse then gives the blocks back
  (`ReusePlan::inBlocks`), and the Info column shows the prompt as one text.
- `compiled.positive` / `compiled.negative`: the strings given to the text encoders
  (boosters included).
- `model.id` (stable id), `model.name` (display name at the time), `model.type`
  (`sd15` / `sdxl`).
- `seed`: the seed of this image (image `i` of a batch has `seed + i`).
- `sampler`, `schedule`: the ids of docs/10_pipeline/scheduler.md (`dpmpp_2m`,
  `karras`). Absent in an image made before 2026-12-05, which reads as those two.
- `steps`, `cfg`, `negativeCfg` (0 = same as `cfg`), `cfgRescale`, `width`, `height`
  (size of the base pass).
- `loras`: file name (no directory) and strength of each.
- `hires`, only when a hires pass ran: `mode`, `scale`, `strength`, `steps`
  (0 = same as `steps`), `width` / `height` of the saved image. `mode` is `pixel`,
  `latent` or `upscaler`; with `upscaler`, also `upscaler` (id) and `upscalerName`.
- `img2img`, only when the image was made from another: `source` (file name),
  `strength`, and `inpaint: true` when only a painted area was regenerated
  (inpainting.md; the mask is not saved), then with `fill` when the area did not start
  from the source (`fillColour` beside it for a plain colour), `feather` (pixels)
  when the soft edge was set and `mask` (file name) when the mask came from a file.
  `extend` (`left`, `top`, `right`, `bottom`, in pixels) when the source was extended
  first (inpainting.md, "Extending the image"): `width` / `height` are then those of
  the extended image.
- `regions`, only when the run had a prompt per region (regional_prompt.md): one entry
  per region with `left`, `top`, `right`, `bottom` (fractions of the image, four
  decimals, as run) and `text` (as given: `prompt` and `compiled.positive` are the main
  prompt). `regionBase` beside it when the main prompt alone had a weight. In the Info
  column: one `REGION` row each, `left half: <text>`. In the `parameters` text:
  `Regions: <count>` only, no other tool makes them again. Reuse turns the `REGIONS` card on with
  them when they are the parts of one of its layouts, and says so when they are not
  (regional_prompt.md, "The window").
- `recolour`, only on a file made by Recolour (recolour.md): `source` (file name) and
  `colour` (six hex digits); the rest is the source's data, copied.
- `controlnet`, only when a ControlNet was used: `model` (its folder name), `name` (as
  shown at the time), `source` (file name of the image given), `strength` (as run,
  0 to 2), and when the edges of the image were detected `preprocess: "canny"` with
  the two thresholds `cannyLow` / `cannyHigh`, or when its pose was detected
  `preprocess: "pose"` with `detector` (the detector's id; `poseDetector` in images of
  the first hours of 2026-12-05, still read) and `poseHands: true` when the hands were
  drawn, or when its depth was estimated `preprocess: "depth"` with `detector` and
  `depthCrop: true` (a photo of another shape was cut to the run's; absent in images of
  before 2026-12-08, made with black bars and run again that way) (all absent when the image was
  given as a control image; in the code they are one `controlnet::ImageSpec`,
  read and written in `src/controlnet/ControlJson.cpp`). In the Info column: the row `CONTROL`
  (`<name>, strength 1, depth of photo.png, cut to the image's shape` with `depthCrop`). In the
  `parameters` text: `ControlNet: <name>, ControlNet strength: <s>`. Reuse turns the
  card on with it when the ControlNet is installed and the image is found
  (docs/10_pipeline/controlnet.md, "The window").
- `upscale`, only on a file made by the Upscale button: `model` (upscaler id), `name`,
  `scale` as applied, `source` (file name), `width` / `height` of the saved image.
  Everything else in such a file is the data of the source image, copied as it was
  (docs/10_pipeline/upscaler.md).

The values are the ones the pipeline used, not the ones asked for: a size reverted to
the model's own, the SDXL hires scale after its clamp, no `hires` block when hires was
ignored, no `img2img` block when the model has no VAE encoder.

There is no timestamp in the data (the file name and the file time carry it): the same
inputs give the same bytes.

The `parameters` text has the compiled prompt with each LoRA appended as
`<lora:name:strength>`, a `Negative prompt:` line, then
`Steps, Sampler (as other tools name it: DPM++ 2M Karras, Euler a), CFG scale, Seed, Size, Model, …`. It has no model
hash, so a tool that identifies models by hash shows the settings but not the model.

---

# Where it is written

- The caller sets `GenerationParams::source` (`gallery::GenerationSource`: typed prompt,
  model id, model name). `jobbuilder::build()` does, for `ImageGeneratorController::launchGeneration`.
- `runPipeline()` builds one record per image in its loop (`buildRecord()`) and
  `saveImage()` inserts the chunks into the buffer `cv::imencode` returned, before the file is written. The file is written as `<name>.png.tmp` and then renamed (`gallery::writeImageFile`, also used by the upscaler and the detailer), so a full disk or a crash leaves no half-written image in the gallery.
- **No `source`, no chunk.** The headless run sets one (the prompt given, the model's
  folder name as id and name) unless `--no-generation-data` is passed. The golden
  harness passes it, so its files stay byte-identical
  (docs/90_debug/golden_harness.md).
- A failure to insert the data is logged (`[WARN] Generation data not written`) and the
  image is saved without it; it never fails a generation.

---

# Reading

`gallery::readRecord(file)` returns the record of a file written by this app, and
`gallery::readPngText(file, keyword)` any text chunk. Both read the file chunk by chunk
and stop at the image data: the picture is not decoded. They return nothing for a file
without the data (images made before 2026-12-04, `.jpg` files, images from other tools),
for a damaged chunk (CRC) and for a compressed text chunk. The JSON read is lenient: a
missing or wrong-typed field keeps its default.

`gallery::summarize(record, modelInstalled)` (`src/gallery/RecordSummary.{hpp,cpp}`,
headless, in `domain_tests`) turns a record into the label / value rows the Info column
draws: the prompt as typed (recompiled from the DSL, so without the boosters; the compiled
strings when the record has no typed prompt), the model's saved name with
"(not installed)" when its id is not in the model list, and only the rows that apply.

`gallery::planReuse(record, models, currentModel, loraFiles)` (same files, same tests)
decides the parts of Reuse that depend on what is installed now: the prompt texts, the
model to select (the record's id, else the current one), the LoRAs to tick (matched on
the file name) and one sentence per thing that could not be restored.

## The history of an image (since 2026-12-06)

`gallery::history(file)` (`src/gallery/RecordHistory.{hpp,cpp}`, headless, in
`domain_tests`) follows the sources back: the image, the image it was made from (an
Edit, an inpainting run, an upscale, a detail), the one that one was made from, to an
image made from the prompt alone. One step per file: its name and how it was made
(`inpainted over noise, strength 0.75, soft edge 25 px, mask m.png, seed 42`, `upscaled
×2`, `2 faces redrawn, strength 0.5`, `from the prompt, seed 41`).

- The sources are recorded by file name only, so they are looked for in the image's own
  folder. A source that was renamed, moved or deleted ends the history with `not in
  this folder`; a file without data with `no generation data`.
- An upscale, a detail and a recolour copy the data of their source and add their own
  entry, so one record can hold an Edit and several of them. The last one done is the
  step: the one whose source already carries the others as they are in the image.
- Two files that name each other, and a chain of more than 32 steps, stop.
- The mask of an inpainting run is recorded by its file name (`img2img.mask`) when it
  came from a file (`--mask`); a mask painted in the window has no file and no name.

Where it shows: the Info column adds a `HISTORY` row and one row per step under the
other rows, for an image that was made from another (`gallery::historyRows`, set in
`selectGalleryImage`); nothing for an image made from the prompt. Headless:
`--headless-info FILE` prints the rows of the Info column, and with `--chain` the
history.
