# QA

Things that are built but that nobody has seen working yet: what to do, and what should
happen. An item is removed once it has been checked; what a check finds wrong goes to
`backlog.md`. Planned features are in `roadmap.md`.

"Window" means the app's own window, on Linux (`./build-cuda/image_generator`) or on
Windows. "Windows" means it has to be seen there.

QA pass 14 (2026-12-04, exe `e439f72`, report `qa-report-14/report.md` on the share)
checked everything this file held that day.

On 2026-12-05 everything this file held that Linux can do was run on the Linux CUDA build
(`3eae7ab`), headless and in the window (nested display). The items that passed are
removed; what was found wrong is in `backlog.md`. What is below was not run, was run in
part, or has to be seen on Windows. The three first sections were written for Windows
and are kept whole: on Linux they pass, in the window too (the detailer on SD 1.5 and
SDXL with a cancel, pose and depth on SD 1.5).

## Detailer (2026-12-05)

Checked on Linux (CUDA; headless on SD 1.5 and SDXL, the window under Xephyr on SD 1.5).
Not seen on Windows. Needs `detectors/dwpose/` with its two `.onnx` files next to the
exe. docs/10_pipeline/detailer.md

1. Generate a wide shot with two or three people (faces of 20 to 60 px), SD 1.5. Click
   **Detail**. Expected: "Looking for faces...", then "Redrawing face 1 / N..." with
   the steps of each; a new image is selected; the faces are readable and nothing else
   in the image has changed (compare with the source, next in the gallery). Info on
   the new image: `DETAIL  N faces redrawn, strength 0.5` and `FROM  <source>`.
2. The same with an SDXL model. Expected: the same; note the time per face and whether
   the live preview shows the face forming (not seen on Linux: SD 1.5 is too fast).
3. The same on an image made with a LoRA, and on an image that is not square.
   Expected: the redrawn faces keep the style of the image; no seam.
4. Select a model, then an image made with another installed model, Detail.
   Expected: it runs with the image's model, not the selected one.
5. Detail on a landscape. Expected: no new file; the landscape is shown again under
   "Nothing to detail / No face was found in this image."
6. Detail on a close portrait. Expected: "Nothing to detail", "large enough already".
7. An image not made in the app (or a `.jpg`). Expected: Detail is greyed, with the note
   "Detail needs an image made in the app".
8. Cancel during a detail. Expected: no new file, the source is shown again, no banner.
9. Headless: `--headless-detail --in <image made in the app> --out d.png --boxes b.png`.
   Expected: exit code 0, `d.png` written, `b.png` shows a green box on each face.
   On a landscape: exit code 2 and no file.
10. Detail on a drawn (anime) image with a small face. Expected: note whether the face
    is found; at 0.5 the face should be a drawn face, not a smear.

## Pose ControlNet (2026-12-05)

Checked on Linux (CUDA, SD 1.5 and SDXL; the window under Xephyr on SD 1.5). Not seen on
Windows. Needs `detectors/dwpose/` with its two `.onnx` files next to the exe, and a
pose ControlNet imported (`control_v11p_sd15_openpose`, or the SDXL one).

1. Windows: start the app. Expected in the log: `Detectors: 2 in detectors` (pose and
   depth; 1 when only this one is installed).
2. CONTROLNET card on, `Type` on the pose ControlNet, a photo of one person.
   Expected: the button says "Photo: detect the pose"; "Detecting pose..." for about a
   second, during which the window still answers; then the skeleton on black. A click
   on the button gives "Already a control image" and the photo, another click the
   pose again. Edges are not offered.
3. `Type` back to a canny ControlNet. Expected: "Photo: detect its edges" and the edges.
4. Generate with the pose (SD 1.5, then SDXL). Expected: "Detecting pose..." before
   "Loading model...", the image follows the pose; Info says `pose of <file>`. Reuse on
   that image, Generate: the same image.
5. A photo with nobody in it (a landscape). Expected: "No pose found in this image" on
   the card; Generate fails at once with "No pose found in the control image".
6. SDXL with the pose ControlNet, four runs in a row. Expected: about the time per step
   of the canny one; note any run that is three times slower (the card's memory is
   near its limit with the full-size ControlNet).

## Depth ControlNet (2026-12-05)

Checked on Linux (CUDA, SD 1.5 and SDXL; the window under Xephyr on SD 1.5). Not seen on
Windows. Needs `detectors/depth_anything_v2_small/` with its `.onnx` file next to the
exe, and a depth ControlNet imported (`control_v11f1p_sd15_depth`, or
`control_sdxl_depth_mid` for SDXL).

1. Windows: start the app. Expected in the log: `Detectors: 2 in detectors`.
2. CONTROLNET card on, `Type` on the depth ControlNet, any photo. Expected: the button
   says "Photo: estimate its depth"; "Estimating depth..." for a moment, then a grey
   image, white for what is near. A click gives "Already a control image", another
   the depth again. Edges and pose are not offered.
3. `Type` to the pose ControlNet and back. Expected: the button follows ("detect the
   pose", then "estimate its depth") and the preview with it.
4. Generate with the depth (SD 1.5, then SDXL). Expected: "Estimating depth..." before
   "Loading model...", the image keeps the shapes of the photo; Info says
   `depth of <file>`. Reuse on that image, Generate: the same image.
5. An image made with a pose before this build: Reuse. Expected: the card comes back
   with the pose and its detector, no note about a detector.

## SDXL: the text encoders leave the card in every run (2026-12-05)

Seen on Linux in the window: the three runs of item 1 (the lines of the log, decode in
0.4 to 0.5 s; the second prompt loads the encoders again in 5.5 s, 10 s with a LoRA), a
LoRA with two prompts, SD 1.5. The meter read 11.9 GB during the steps there, not 8.

1. Windows, an SDXL model, no ControlNet: Generate, then Generate again with the same
   prompt and another seed, then with another prompt.
   Expected: first run, the log has `Text encoders released (their room on the card
   goes to the steps and the decode)`, the meter reads about 8 GB during the steps and
   `VAE decode done` is under 2 s (it was 7 s). Second run: `Text: the same prompts as
   the last run, not encoded again`, no `Loading text_encoder`. Third run: `Loading
   text_encoder again...` then `Text encoders loaded again in`, and the image follows
   the new prompt.
2. QA pass 14's sequence on SDXL (ControlNet, + LoRA, Edit, inpaint, hires at 1.1).
   Expected: to note, the time per step of each pass. On Linux the mid ControlNet with
   hires 1.1 repeated four times in a fresh app stays at 2.0 s per step of the hires
   pass (`backlog.md`, High); the sequence itself was not run again.

## Inpainting: the painted area can start from its surroundings (2026-12-05)

Seen on Linux: headless on four images (SD 1.5 and SDXL), and in the window on SD 1.5
the row, the lit button, an inpainting run and its record.

1. Window: Edit an image, Paint mask, with hires on (the hires note shows), with the
   brush on and off.
   Expected: the row "The painted area starts from" overlaps nothing in each case.
   Clear mask with the brush off: the row goes away.

## Wishlist, the easy ones (2026-12-06)

From the comic-strip wishlist (`roadmap.md`). Each item was built with its tests; on
Linux the window was looked at under the nested display. The card was in use on Windows
that day (5 of 12 GB), so no image was generated: the runs below are owed on Linux too.

### Extending an image (outpainting, 2026-12-06)

Seen on Linux (CUDA): headless on SD 1.5 (512 × 512 and 256 px on the right, five
settings) and once on SDXL (1024 × 1024 to 1536 × 1024, right but at 10 s per step:
`backlog.md`); the window under the nested display on SD 1.5 (the row, the slider, one
Outpaint run, Info). Not seen on Windows. docs/10_pipeline/inpainting.md, "Extending
the image"

1. Window, SD 1.5: Edit an image, click **Right** under "Extend the image". Expected:
   the strength goes to 0.90, a slider "Added on each side" at 256 px, a line `512 × 512
   → 768 × 512`, the SIZE card reads "the source image extended", the button reads
   **Outpaint**. Write a prompt of what should be in the new part, Outpaint. Expected:
   a 768 × 512 image, the source unchanged in its left part, no line at the join. Info:
   `extended by 256 px on the right, inpainted`.
2. The same with **Left**, with **Top**, with **Bottom**, then with two sides at once.
   Expected: the source sits at the right place in the new image each time.
3. The same on SDXL, 1024 × 1024 and 512 px on one side. Expected: a 1536 × 1024 image.
   Note the time per step (10 s on Linux). With the slider at 512 and two sides on, the
   line says "(the most this model takes)" and shows 1536 × 1024.
4. Outpaint again without changing anything. Expected: another try from the same
   source. Click Edit on a result: the four buttons are off again.
5. Paint a mask and choose a side, Outpaint. Expected: the band is drawn and the painted
   area redrawn, in one image.
6. A model exported at a fixed size, Edit. Expected: no "Extend the image" row.
7. Headless: `--init x.png --extend left=256,right=128 --strength 0.9`. Expected: the log
   says `Outpainting: ... extended to ...`. Then `--from-image` on the result with
   `--init x.png`: the same file. `--extend` without `--init`, and on an SDXL image of
   1536 × 1024: an error that says why, before the model is loaded.
8. With hires on and a side chosen: the card notes that hires is not applied to an
   extension, and its rows overlap nothing.

### The soft edge of the painted area can be set

Seen: the slider on the Edit card ("Auto", then pixels), the domain tests.
docs/10_pipeline/inpainting.md

1. Headless, the same inpainting run three times: without the flag, `--mask-feather 0`,
   `--mask-feather 32`. Expected: without the flag the file is the same as before this
   change; with 0 the join is a line; with 32 the join is wider and softer, and the log
   says "soft edge 32 px".
2. Window: Edit an image, Paint mask, paint, move **Soft edge** to about 25 px, Inpaint.
   Expected: Info on the new image says `inpainted, soft edge 25 px`. With the slider at
   "Auto": nothing about the edge in Info.
3. Window: with hires on and the brush on, the card's rows overlap nothing.

### The painted area can start from a colour or from noise

Seen: the four buttons, the swatch and the hex field (a typed colour, letters that are
not hex refused), the domain tests. No image yet. docs/10_pipeline/inpainting.md

1. Headless, one source and one mask, strength 0.75 and 0.95, four runs each:
   `--mask-fill original`, `surroundings`, `colour:RRGGBB` (a colour close to what is
   wanted there), `noise`. Expected: with a colour the new content takes that colour's
   tone; with noise the area gets new, busy content and nothing of what was there. To
   judge: whether noise puts a new subject in an empty area (wishlist no. 16), and
   whether noise leaves grain in the result.
2. The noise run twice with the same seed. Expected: the same file.
3. Window: Paint mask, **A colour**, type a colour, Inpaint; then **Noise**, Inpaint.
   Expected: Info says `inpainted over a plain colour (#rrggbb)`, then `inpainted over
   noise`. `--from-image` on each gives the same fill back.
4. Window: with the colour field focused, Escape leaves the field and nothing else;
   Ctrl+Enter starts the run with the colour typed.

### Contact sheet

Seen on Linux: headless on 5 images, in the window three marked images made into a
sheet, and a batch of 3 with the switch on. docs/10_pipeline/contact_sheet.md

1. Windows: Images at 4, the **Contact sheet** switch on, Generate. Expected: four
   images and `img_<t>_sheet.png` in the gallery, each label with its seed.
2. Windows: Grid view, Ctrl+click three images, **Sheet (3)**. Expected: the marks show
   1, 2, 3 in the order clicked; the new `sheet_<t>.png` is selected, in that order;
   the marks are gone.
3. A batch cancelled after its second image, switch on. Expected: no sheet.
4. Mark two images, delete one of them. Expected: the header says **Sheet (1)**, greyed.
5. A sheet of 16 SDXL images. Expected: the window stays responsive while it is made;
   note the time.
6. Windows, an output folder with an accent in its path. Expected: the sheet is written.

### The history of an image

Seen on Linux: `--headless-info --chain` on an image made from the prompt and on a file
without data; the domain tests for the chains. No chain of real images yet.
docs/10_pipeline/generation_data.md

1. Window: generate an image, Edit it and Inpaint, Upscale the result, Detail the
   upscale. Select the last one, Info. Expected: under the rows, `HISTORY` and four
   steps, the last image first, each with how it was made; the first image's own Info
   has no `HISTORY`.
2. Delete the second image of that chain, select the last one again. Expected: the
   history stops at the deleted file with "not in this folder".
3. Headless: an inpainting run with `--mask m.png`, then `--headless-info out.png
   --chain`. Expected: the step says `mask m.png`.
4. A long history (6 steps or more) in the Info column. Expected: the wheel scrolls it.

### Recolour

Seen on Linux: headless on one image, and in the window a painted band recoloured, the
new image selected, its Info and history. docs/10_pipeline/recolour.md

1. An image with an outfit in a strongly lit scene (firelight, a sunset). Edit, Paint
   mask over the outfit only, a dark blue, **Recolour**. Expected: the outfit is blue,
   its folds and the warm light on it are still there; the rest is untouched; no line
   at the edge of the area. To judge: whether this replaces the three inpainting tries
   of the wishlist (no. 18).
2. The same with the mask spilling onto the background. Expected: the background under
   the mask is recoloured too (the rule takes the whole area).
3. Recolour twice with two colours, without touching the mask. Expected: two new
   images, both made from the source.
4. Recolour, then Upscale the result, Info. Expected: `COLOUR`, `UPSCALE`, and a history
   of three steps.
5. Windows: the Recolour row, a typed colour, the run.

## Decisions after QA pass 14 (2026-12-05)

Seen on Linux in the window: the `×` on the image, the LoRA list by family, the caption
without its file name.

1. LoRA folder on the share (Windows). To note: the time the app takes to start or to
   come back from Settings (each file's header is read once).
2. Open Info on an image with a long prompt (over six lines in the column), then on one
   with a short prompt.
   Expected: the long prompt is shown whole; the wheel over the column scrolls it and a
   thin bar on its right shows the position; the text is sharp while scrolled. With a
   short prompt nothing scrolls and there is no bar. Another image selected: the column
   is back at its top. (The wheel over the gallery strip scrolls the strip: seen.)
3. Make the window as narrow as it goes with an image selected.
   Expected: the caption drops the position after the file name (`512 × 512`). On Linux
   the window stops at 700 px, where the caption still reads `512 × 768 · 3 of 37`.
4. Start an import (a ControlNet file is the short one).
   Expected: while it runs, Close is greyed and a line left of the buttons says "The
   dialog stays open during an import. Cancel to stop it."; Cancel works. Once it is
   done, failed or cancelled, Close is back and the line is gone.
5. Import a ControlNet file that is already imported; the same with a model.
   Expected: the dialog ends on `Import complete: <id> (replaced the existing one)`.
   A first import ends on `Import complete: <id>`.

Items 4 and 5 were not run on Linux: the app has no import environment there.

## Image sizes (2026-12-05)

Seen on Linux in the window: everything on SD 1.5, and on SDXL the change of model and
two sizes (832 × 1216, 1344 × 768). Not seen: Windows, a model exported at a fixed size.

1. SDXL in the window: Generate at 1024 × 1024, 1216 × 832 and 768 × 1344.
   Expected: images of that size at about the time per step of the square. To note: the
   time per step and the decode time at a typed 1536 × 1024 (0.66 s and 10 s on Linux,
   headless).
2. Edit on a hires image (768 × 768 on SD 1.5).
   Expected: the SIZE card reads `768 × 768, from the source image` and the result is
   768 × 768.

## Samplers and schedules (2026-12-05)

Seen on Linux: the six pairs in the window on SD 1.5 and headless on SDXL, Info, Reuse,
presets, Euler a with hires / Edit / mask / ControlNet headless on SD 1.5.

1. SDXL in the window: `Euler a` and `Normal`, Generate; then Reuse on that image.
   Expected: a clean image; the two buttons are lit after the Reuse.

## Few-step models and LoRAs (2026-12-05)

Seen on Linux: every item headless (SD 1.5 and SDXL), and in the window the CFG slider,
Info, Reuse, the LCM LoRA and the Lightning LoRA. Two results are in `backlog.md`
(Lightning with a mask, Lightning with a ControlNet).

1. `dreamshaperXL_lightningDPMSDE` in the window: Euler, SGM uniform, 6 steps, CFG 1.
   Expected: a clean image (headless: 0.18 s per step against 0.36 at CFG 2).
2. A few-step LoRA beside a style LoRA (the headless command takes one LoRA only).
   Expected: an image; say how it looks.

## Window fixes and two decisions (2026-12-06)

Built without a GPU. Seen in the window on Linux that day (nested display, no
generation) and removed from this list: the photo button following the ControlNet (at
the first display and across a change of model family), the sliders taken by the outer
half of their handle, the gallery read again after the menu, the SOURCE row whole, the
arrow of the compiled-prompt line, a preset without a ControlNet turning the card off,
and the black bars in the card's preview for edges and for "Already a control image"
(a square image with the SDXL 3:2 size). What is left needs a run, or a detector.
docs/10_pipeline/controlnet.md

1. A square photo on the CONTROLNET card with the Wide size (768 x 512), then Portrait;
   edges, pose, depth, and "Already a control image". Generate.
   Expected: the preview shows the photo in its own shape, centred, with black bars
   left and right (above and below in Portrait), for a pose too (depth was seen on
   Linux, SD 1.5 at 768 x 512; a pose was not: no photo of a person at hand). The
   generation follows it: the
   subject keeps its proportions, the bars are free areas. A photo of the run's shape:
   no bar, the same image as before this change (the goldens of the harness say so).
   Headless: `--control-image` with a photo of another shape.
2. The same with hires: the second pass keeps the bars at the same place.
3. Cancel a generation several times, during the steps.
   Expected in the log, every time: `Denoising cancelled: N of M steps of this pass
   done`, also when `Generation cancelled mid-step (ORT terminated)` follows it.
4. After a preset or Reuse that selects a ControlNet of another kind: the photo button
   names that kind. (Same code as the change of model, which was seen.)
5. Windows: the eight changes were seen on Linux only; the import dialog's checklist
   marks with the new Linux font were not looked at.

## The window no longer waits (2026-12-06)

Audit R1, R2, R3. Seen in the window on Linux (nested display): the window goes on
drawing and answering with the image chooser of the CONTROLNET card open; a 4096 px
image selected after another one (the picture before stays, the caption says `…` for
the size, then the picture is swapped), an Edit clicked during that time (held), Edit
once it is shown, quick selections back and forth, deselect. Not seen: what is below.

1. Windows: "Choose image" on the CONTROLNET card, Browse in the import dialog and the
   folder buttons of the settings window, each during a generation. (The three dialogs
   were also rewritten that day, `src/platform/FileDialogs.cpp`, compiled for Windows
   but never run: the import one is now wide like the others. To note: the filter
   shown ("Images", "Safetensors files", "All files"), the title, the folder each opens
   in (the import one: the folder of the file chosen before), a path with an accent.)
   The app itself starting at all says the executable folder is found
   (`src/platform/ExecutablePath.cpp`, also rewritten).
   Expected: the dialog opens; behind it the progress and the live preview go on. The
   file or folder chosen lands in its field. A second click with the dialog open does
   nothing. The dialogs now open from another thread: to note, a dialog that opens
   behind the window.
2. Close the app with one of those dialogs open.
   Expected: the app closes at once (it waited for the dialog before). On Linux the
   chooser stays open after it.
3. With an LLM folder set: open Settings while the LLM is loading at start, give
   another LLM folder, Save. Again with the field emptied.
   Expected: the window does not freeze; the log has `LLM load dropped: the folder
   changed while it was loading`, then the second folder is loaded (the Enhance bar
   comes when it is ready); with the field emptied, no Enhance bar. (No LLM folder on
   the Linux box: never run.)
4. The arrow keys through a gallery that holds 4x upscales of SDXL images.
   Expected: no hitch on each key; the picture follows a moment later. Delete on such
   an image, and "Paint mask" on an editing source right after selecting it: as before.
5. After a generation, a delete and a change of model: the image shown stays without
   a flicker (it is no longer decoded again).

## Import: what is left on disk is put right (2026-12-06)

Built without a GPU and without the window: the rules are in the domain tests, nothing
below was seen. Windows (the import environment is there).
docs/55_import/import_pipeline.md

1. Import a model, close the app, remove its entry from `models/imported/registry.json`
   by hand, start the app, import the same file again.
   Expected: the dialog ends in a second or two on `Import complete: <id> (already
   exported, added to the model list)`, no Python step runs, and the model is in the
   list. To note: how the five steps of the dialog look (they should all read as done).
   The same file imported once more: a normal re-import.
2. Close the app, replace the content of `registry.json` by `{ cut`, start the app.
   Expected in the log: one error line naming `registry.json.corrupt`, then one
   `the model list was lost; <id> is registered again from its folder` line per model;
   the models are in the list. `registry.json.corrupt` holds `{ cut`.
3. Close the app, rename a model's folder `<id>` to `<id>.old`, start the app.
   Expected in the log: `the model <id> was left in <id>.old by a replacement that did
   not end; put back`; the model is in the list and generates.
4. A folder `test.staging` with any file in it, in the ControlNet folder, then start.
   Expected: it is still there (it has no `import_source.json`).
5. Start the import of a model, Cancel while "Export ONNX" runs, and at once import the
   same file again.
   Expected: "Cancelled." within a second or two; no `python.exe` of the import is left
   in the task manager; the second import resumes ("Unfinished export of this same file
   detected") and ends normally. (The export now waits for the Python process before it
   says Cancelled; on Linux this is tested with a stand-in process only.)

## Lint fixes in the pipeline (2026-12-06)

Built without a GPU: about forty small edits asked by `clang-tidy`, checked by the
build, the domain tests and the lint run only. No value is meant to change. Linux with
the GPU (`build-cuda/`), then Windows.
docs/00_overview/build_system.md, "Static analysis and formatting"

1. The golden harness, SD 1.5 and SDXL (docs/90_debug/golden_harness.md).
   Expected: every case matches. (Touched: the SDXL joining of the two text embeddings
   in `SdTextEncoder.cpp`, the size of the buffer of an encoded image in `SdVae.cpp`.)
2. A generation with a ControlNet, SD 1.5.
   Expected: the image follows the control image as before. (The shape of the control
   image's tensor is computed in 64 bits in `SdControlNet.cpp`.)
3. A generation with hires on, mode Latent, then mode Upscaler if the model has it.
   Expected: generates as before. (`runHiresPass` takes the base latent by reference.)
4. The Upscale button on a finished image.
   Expected: a clean image, no seam between tiles. (The tile offsets and the final
   rounding to 8 bits in `Upscaler.cpp`; the rounding is now `lround`, so a pixel can
   differ by one level from an upscale made before.)
5. An error on purpose (a model folder renamed, then Generate).
   Expected: the error message shows in the result panel as before. (The error
   callbacks take their text by reference.)
6. Windows: start the cross-built exe, generate once.
   Expected: starts and generates. (`third_party/` is now a SYSTEM include; the
   Windows build was compiled, not run.)

## Robustness fixes made without a GPU (2026-12-06)

Built without a GPU (`9609cfc`, `5edbe1d`, `340e53c`): checked by the build, the domain
tests and the lint run only. The app was not started and no image was generated. Linux
with the GPU first, then Windows (the Windows branches of the log's crash line and of
the import's output reader have not been compiled).
audit.md, R4, R6, R7, I1, F4

1. The golden harness, SD 1.5 and SDXL, then one LoRA case.
   Expected: every case matches. (Images are now written as `<name>.png.tmp` and
   renamed; a LoRA's float32 tensors are read straight into place.)
2. Generate, Upscale, Detail in the window.
   Expected: each image appears in the gallery as before, and no `.tmp` file stays in
   the output folder.
3. Start the app, close it, read `Image_generator.log`.
   Expected: the log holds this start only, not the one before. (The log is now emptied,
   then opened to append.)
4. Headless: `--init-image` on a model whose folder has no `vae_encoder.onnx`.
   Expected: the error "This model cannot redraw an image: it has no VAE encoder", at
   once, and exit code 1; before, the run made an image from the prompt alone.
5. Start a second instance while the first one runs an import, then let the import end.
   Expected: the import ends normally; the second instance's log says "another instance
   is running; what earlier imports left is not touched".
6. Windows: an import from start to end, and one cancelled.
   Expected: the progress lines come one by one as before. (The output of the Python
   process is read in blocks of 4 KB.)

## The job of a generation is built by a headless function (2026-12-06)

Built without a GPU: `launchGeneration` now hands the panels' settings to
`jobbuilder::build()`, whose rules are in `domain_tests`. The wiring in the window was
not run. Nothing is meant to change. Linux with the GPU, then Windows.
docs/70_ui/ui_architecture.md, "The job is built by a headless function"

1. Generate twice with the seed unlocked, then lock the seed and generate twice.
   Expected: unlocked, the field shows a new seed after each run; locked, the same
   seed and the same image. Type `-5` in the field (it locks), Generate: a new seed is
   drawn, shown, and the lock is off.
2. Choose a named size other than the model's own (Portrait), Generate; then Edit that
   image and run the Edit.
   Expected: the first image has the size chosen; the Edit has the size of its source.
3. Tick a LoRA with a strength other than 1, Generate.
   Expected: Info shows the LoRA with that strength, and the image shows its effect.
4. Edit an image, paint a mask, run; then clear the Edit source and Generate.
   Expected: the first run redraws the painted area only; the second is a plain
   generation (no mask is used).
5. Hires on, each mode the model offers (Latent, Pixel, Upscaler), one run each; with
   Upscaler, also the answers "Upscaler on the processor" and "Use Pixel this time" if
   the question shows.
   Expected: Info shows the mode that ran; "Use Pixel this time" gives `pixel`.
6. A ControlNet on the card with an image, Generate; then a pose detector as the method.
   Expected: as before (the detector folder reaches the run).
7. Settings, Save, then read `config.json`.
   Expected: `"version": 1` is in it and every setting is kept.

## Left from QA pass 14

1. Paint a mask by hand on a 1024 px image (SDXL).
   Expected: the ring and the stroke follow the hand without lag. (The pass painted
   with synthetic mouse moves only; those were fluid.)
2. The mouse wheel over a long prompt field, in Classic and in a block, by hand.
   Expected: the text scrolls. (The wheel events of the QA tool moved nothing, in the
   settings panel either, so this says nothing about the app.)
3. Windows: a model in a folder whose path has an accent.
   Expected: the log has `UNet text length : free`; a long prompt generates.
4. A DirectML build, if one is still made: generate on SD 1.5, then with
   `--controlnet <folder> --control-image <edges.png>`.
   Expected: generates. (The CPU fallback of the UNet takes the same input list as the
   GPU run, and the ControlNet's session uses the UNet's options; both paths were
   compiled, never run.)
