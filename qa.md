# QA

Things that are built but that nobody has seen working yet: what to do, and what should
happen. An item is removed once it has been checked; what a check finds wrong goes to
`backlog.md`. Planned features are in `roadmap.md`.

"Window" means the app's own window, on Linux (`./build-cuda/image_generator`) or on
Windows. "Windows" means it has to be seen there.

QA pass 14 (2026-12-04, exe `e439f72`, report `qa-report-14/report.md` on the share)
checked everything this file held that day. What it found wrong is in `backlog.md`;
what it could not check is below.

## Fixes after QA pass 14 (2026-12-05)

Written on 2026-12-05; the domain test of the first one is written too. Not seen in the
window.

1. Select an image, Edit, Paint mask, open Info, make the window narrow (about
   1000 px) so that the Info column covers the right part of the image. Start a stroke
   on the visible part, drag it across the column and back, then close Info.
   Expected: nothing is painted on the part the column covered, not even the half of
   the brush that passes its edge. The same with the right button: nothing is erased
   there. In a wide window a stroke still stops at the edge of the image.
2. An SDXL model with the CONTROLNET card on: cancel during the steps, read the log.
   Expected: `Generation cancelled mid-step (ORT terminated).` followed by
   `=== Pipeline cancelled after ... ===`.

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

## Small fixes from the backlog (2026-12-05)

Built on Linux (`build/`), domain tests pass. Not seen in the window.

1. Edit an image at strength 0.75, 25 steps; then the same with a mask painted.
   Expected: the overlay counts `Step 0 ... 19 / 19` and the bar is full when
   "Decoding image..." shows. A plain generation still counts to 25; hires still
   counts both passes.
2. Apply a preset whose ControlNet photo is missing (the bar says `Preset: ControlNet
   image not found: ...`), put the photo back, apply the preset again.
   Expected: the note is gone. Applying any other preset also removes it.
3. Hires on: drag `Hires scale` over its whole range (SDXL, then SD 1.5); then Reuse on
   an image made at a scale between two steps (headless `--hires-scale 1.125`).
   Expected: the label goes by steps of 0.1 from `1.0×` to the maximum (`1.5×` on SDXL,
   `2.0×` on SD 1.5), and the right end gives the maximum. After the Reuse the label
   reads `1.125×`, not `1.1×`.
4. Click once on the track of each slider of the settings panel, away from the handle.
   Expected: the slider goes to the click at once; dragging from there still works.
5. ControlNet card on with `Control strength` at 0, Generate (SD 1.5, then SDXL).
   Expected: the plain image; the log has `ControlNet: strength 0, not run` and no
   `Loading controlnet`; the time per step is that of a plain run. Info still shows the
   `CONTROL` row with strength 0. Back at strength 1 the image follows the photo again.

6. Type a prompt of more than 225 tokens.
   Expected: the card reads, in red, `N tokens: the end of the prompt is not read`
   (no count of the lost tokens; the log still gives it).

## Low items of QA pass 14 (2026-12-05, second batch)

Built on Linux (`build/`), domain tests pass. Not seen in the window.

1. Classic field: type `(castle:1.25), (tower:1.05), (moat:1.3), (wall:0.85)`.
   Expected: the chips read `castle 1.25×`, `tower 1.05×`, `moat 1.3×`, `wall 0.85×`
   (they read `1.2×` and `1×` for the two first).
2. Import a ControlNet file that is already imported; the same with a model.
   Expected: the dialog ends on `Import complete: <id> (replaced the existing one)`.
   A first import ends on `Import complete: <id>`.
3. Cancel during the hires pass, note the step the window shows, read the log.
   Expected: `Denoising cancelled: N of M steps of this pass done`, where N is the
   window's step minus the steps of the first pass. Cancelled in the first pass of a
   plain run: N is the window's step.

## Inpainting: the painted area can start from its surroundings (2026-12-05)

Built on Linux (`build/` and `build-cuda/`), domain tests pass. Seen on one SD 1.5
image on Linux CUDA (docs/10_pipeline/inpainting.md, "Headless"): the default gives the
same file as before, and at 0.75 the fill keeps the old window and door from coming
back. Not seen: the window, SDXL, Windows, other images.

1. Headless, an image with a clear object and a prompt that does not name it: `--init
   src.png --mask mask.png --strength 0.75`, then the same with `--mask-fill
   surroundings`, at strength 0.75 and 0.95. Several images: one is all that was seen.
   Expected: the log has `Inpainting: the painted area starts from the colours around
   it`; the object does not come back, where it does (its shape, its colour) with the
   default; the new content sits in the light and colours of the place. To note: seams
   at the edge of the area, a flat or blurred look inside it.
2. Window: Edit an image, Paint mask.
   Expected: under the mask buttons, "The painted area starts from" with **The image**
   (lit) and **Its surroundings**; a click moves the light; the card grows by that
   row and nothing overlaps, with the brush on and off, with and without the hires
   note. Inpaint with **Its surroundings**: Info shows `inpainted over its
   surroundings`. Clear mask with the brush off: the row goes away.
3. `--mask-fill noise`.
   Expected: stops with `--mask-fill: original or surroundings, not noise`.

## SDXL: the text encoders leave the card in every run (2026-12-05)

Built on Linux CUDA; the SD 1.5 and SDXL goldens match, timings in
docs/00_overview/gpu_memory.md. Not seen in the window, not run on Windows.

1. Windows, an SDXL model, no ControlNet: Generate, then Generate again with the same
   prompt and another seed, then with another prompt.
   Expected: first run, the log has `Text encoders released (their room on the card
   goes to the steps and the decode)`, the meter reads about 8 GB during the steps and
   `VAE decode done` is under 2 s (it was 7 s). Second run: `Text: the same prompts as
   the last run, not encoded again`, no `Loading text_encoder`. Third run: `Loading
   text_encoder again...` then `Text encoders loaded again in` (2 to 4 s), and the
   image follows the new prompt.
2. The same model with a LoRA: two runs with two prompts.
   Expected: the second image has the LoRA's style as much as the first (the encoders
   are loaded again with the LoRA).
3. SDXL with the mid ControlNet and hires at 1.1, the same prompt, Generate four times
   in a row; then QA pass 14's sequence (ControlNet, + LoRA, Edit, inpaint, hires).
   Expected: to note, the time per step of each hires pass. Before: 0.60, 1.10, 1.43,
   1.74 s on Linux, 12.1 s at the end of the sequence on Windows. The text encoders
   are no longer loaded between runs with the same prompt.
4. SD 1.5: two runs with the same prompt.
   Expected: the second has the `not encoded again` line and no `released` line; the
   images are as before.

## Headless: flag names, a run from an image (2026-12-05)

Built on Linux (`build/`), domain tests pass. Seen on the CPU build without a model:
the settings are read from an image and the messages below. On Linux CUDA, an image
made headless on SD 1.5 (LoRA, hires) comes back as the same file with `--from-image`,
and `--seed +1` gives the next seed. Left: an image made in the window, and Windows.

1. `--headless-upscale --input a.png --output b.png`, then the same with `--in` /
   `--out`; `--headless-generate ... --output c.png`.
   Expected: all three work. `--out x --output y` together stops with `--out and
   --output are the same flag: give one of them`.
2. `--headless-generate --from-image <an image made in the window, no LoRA>
   --output again.png`, model installed.
   Expected: the log has `from-image: settings of ... (seed N)`, and `again.png` is
   the same picture as the image (same pixels; the files differ by their data only if
   the model's name does). With a LoRA in `loras/`: the same.
3. The same with `--seed +1`, then with `--steps 10`.
   Expected: the image of the next seed; then the same seed at 10 steps. Info on the
   new images shows the prompt as it was typed, not the compiled one.
4. `--from-image` of an Edit without `--init`; of an image with a ControlNet without
   `--control-image`; of an image whose model is not installed, without `--model`.
   Expected: each stops at once with a line that names the file or the flag to give.

## Decisions after QA pass 14 (2026-12-05)

Guillaume's choices on the items of pass 14 that needed one. Not seen in the window.

1. Edit an image, paint a mask, click the `×` on the image; then select the source
   again. The same by clicking the selected thumbnail a second time.
   Expected: the image is unselected and nothing else: the EDITING SOURCE card stays,
   the primary button still reads "Inpaint", and the mask is back on the source when
   it is selected again. The `×` of the EDITING SOURCE card still leaves Edit.
2. LoRA folder with SD 1.5 and SDXL files. Open the LoRA list on an SD 1.5 model, tick
   one, switch to an SDXL model, open the list, switch back.
   Expected: each list shows only the LoRAs of the model's family (a file whose family
   cannot be read shows in both); after the switch the button reads `LoRA (0)` and the
   tick is gone for good. With no LoRA of the family: "No LoRA for SDXL in LoRA dir".
   Reuse and presets still tick their LoRAs. To note: the time the app takes to start
   or to come back from Settings with the LoRA folder on the share (each file's header
   is read once).
3. Open Info on an image with a long prompt (over six lines in the column), then on one
   with a short prompt.
   Expected: the long prompt is shown whole; the wheel over the column scrolls it and a
   thin bar on its right shows the position; the text is sharp while scrolled. With a
   short prompt nothing scrolls and there is no bar. Another image selected: the column
   is back at its top. The wheel over the gallery strip still scrolls the strip.
4. Make the window as narrow as it goes with an image selected.
   Expected: the caption under the image is not cut: it drops the file name first
   (`512 × 512 · 1 of 47`), then the position (`512 × 512`).
5. Start an import (a ControlNet file is the short one).
   Expected: while it runs, Close is greyed and a line left of the buttons says "The
   dialog stays open during an import. Cancel to stop it."; Cancel works. Once it is
   done, failed or cancelled, Close is back and the line is gone.

## Image sizes (2026-12-05)

Built on Linux (`build/` and `build-cuda/`), domain tests pass, the SD 1.5 and SDXL
goldens match. Seen on Linux CUDA: the sizes of docs/10_pipeline/image_size.md,
"Measured", headless; in the window on SD 1.5 the buttons, a typed size, the change of
model, the Edit line, one portrait image and Reuse. Not seen: SDXL in the window,
Windows, a model exported at a fixed size.

1. SIZE card, an SD 1.5 model: click each of the five buttons.
   Expected: the fields read 512 × 512, 512 × 768, 768 × 512, 448 × 768, 768 × 448, the
   name on the right follows (Square, Portrait, Landscape, Tall, Wide) and the button
   is lit. Generate at each: the image has that size (the caption under it), and the
   time per step is close to the square's.
2. Type 600 in the width, Tab, 500 in the height, Enter.
   Expected: the fields read 576 × 512 and the name is `Custom`. Typed 5000 × 5000:
   1024 × 1024. A width emptied then Enter: the old width is back. Escape while typing:
   the old values are back. A size typed, then a click on Generate without Enter: the
   run has the typed size.
3. Portrait chosen on SD 1.5, switch to an SDXL model, and back.
   Expected: 832 × 1216, Portrait; then 512 × 768. A custom size is kept as it is.
4. SDXL: Generate at each of the five sizes.
   Expected: images of 1024 × 1024, 832 × 1216, 1216 × 832, 768 × 1344, 1344 × 768, at
   about the time per step of the square. To note: the time per step and the decode
   time at a typed 1536 × 1024 (0.66 s and 10 s on Linux).
5. Edit on a portrait image; then on a hires image (768 × 768 on SD 1.5).
   Expected: the SIZE card is one line, `512 × 768, from the source image`; the result
   is a 512 × 768 image, not a squashed square. The hires image comes back at
   768 × 768. Paint a mask on the portrait and inpaint: the same size, the part outside
   the mask unchanged.
6. Reuse on a portrait image; apply a preset saved with a wide size.
   Expected: the SIZE card shows the image's size, the preset's size.
7. ControlNet card on with a photo, then the size changed to Wide.
   Expected: the preview of the card takes the new shape; the image follows the
   control image.
8. Hires on with Portrait (SD 1.5, then SDXL), scale 1.25 then 1.5.
   Expected: to note for each whether it ends, the time per step of the second pass and
   the decode time. On Linux, SD 1.5 at 1.5 runs out of GPU memory after about 100 s
   (`backlog.md`); at 1.25 it ends in 60 s.
9. Headless: `--width 600 --height 500`.
   Expected: the log has `Size 600x500 asked: run at 576x512 ...` and the file is
   576 × 512.

## Live preview (2026-12-05)

Built on Linux (`build/` and `build-cuda/`), domain tests pass, the SD 1.5 goldens
match. Seen in the window on Linux on SD 1.5 and SDXL, one plain run each
(docs/10_pipeline/live_preview.md). Not seen: what is below, and Windows.

1. Generate (SD 1.5, then SDXL).
   Expected: nothing but the progress box in the middle while the model loads; from
   the first step a blurred picture above the box, which is then at the bottom of the
   panel; the picture sharpens step by step and has the composition and about the
   colours of the final image. The time per step is that of before.
2. Hires on.
   Expected: the preview goes on during the second pass, larger in cells (sharper);
   the last frame of the first pass stays while the image is enlarged.
3. Images at 3.
   Expected: each image starts without the last frame of the one before.
4. Cancel during the steps, then Generate again.
   Expected: the old frame is not shown at the start of the new run.
5. Edit an image at strength 0.5; then with a mask painted.
   Expected: the preview starts close to the source and moves away from it; with a
   mask the whole image is shown, the part outside the mask looking like the source.
6. A portrait and a wide size, and a narrow window.
   Expected: the preview keeps the shape of the image and is not cut; the progress box
   does not cover it.

## Samplers and schedules (2026-12-05)

Built on Linux (`build/` and `build-cuda/`), domain tests pass, the SD 1.5 goldens
match. Seen on Linux CUDA on SD 1.5 (docs/10_pipeline/scheduler.md, "Checked"): the six
pairs headless, Euler against diffusers, and in the window the two rows, Reuse and one
Euler a image. Not seen: what is below, and Windows.

1. SAMPLING card: click each of `DPM++ 2M`, `Euler`, `Euler a`, then `Karras` and
   `Normal`, and Generate with the same locked seed each time (SD 1.5, then SDXL).
   Expected: the button clicked is lit; six clean images per model; DPM++ 2M and Euler
   give the same composition, Euler a another one; the time per step does not change.
   With DPM++ 2M and Karras the image is the one of the build before for that seed.
2. Info on an image of each: the `SAMPLER` row reads `DPM++ 2M Karras`, `Euler`,
   `Euler a Karras`... Info on an image made before this build: `DPM++ 2M Karras`.
3. Reuse on an Euler a image, Generate.
   Expected: Euler a and its schedule are lit, and the image is the same.
4. Save a preset with Euler and Normal, change both, apply the preset.
   Expected: Euler and Normal are lit again. A preset saved before this build applies
   DPM++ 2M and Karras.
5. Euler a with hires on; with an Edit at strength 0.5; with a mask painted; with the
   ControlNet card on.
   Expected: each ends with a clean image; the inpainted one keeps the part outside
   the mask.
6. Headless: `--sampler euler_a --schedule normal`; then `--sampler heun`.
   Expected: the log has `Sampler: Euler a`; the second stops with `--sampler:
   dpmpp_2m, euler or euler_a, not heun`.

## Few-step models and LoRAs (2026-12-05)

Built on Linux, domain tests pass, both goldens match. Seen on Linux CUDA
(docs/10_pipeline/scheduler.md, "Few-step models and LoRAs"): the LCM LoRA on SD 1.5,
the Lightning 4-step LoRA on `juggernautXL_ragnarokBy`, the Lightning checkpoint; in
the window, the buttons, Reuse and the slider. Not seen: what is below, and Windows.
The two LoRA files are in `~/sd_models/lora/` on the Linux box (`lcm_lora_sd15`,
`sdxl_lightning_4step_lora`); they have to be copied to the app's LoRA folder.

1. `dreamshaperXL_lightningDPMSDE`: Euler, SGM uniform, 6 steps, CFG slider at 1.
   Expected: the slider reads `1.0, no negative prompt`; a clean image; the steps take
   about half the time per step of the same run at CFG 2; the log has
   `(cond only: guidance 1)`. A word in the negative prompt changes nothing.
2. An SDXL model with the Lightning 4-step LoRA ticked at 1.0: Euler, SGM uniform,
   4 steps, CFG 1. Then an SD 1.5 model with the LCM LoRA: LCM, SGM uniform, 6 steps,
   CFG 1.
   Expected: a clean image each, in a fraction of the usual time.
3. CFG slider: drag slowly from the left.
   Expected: 1.0, 1.1, 1.2 ... up to 3.0, then 3.5, 4.0 ...
4. The few-step LoRA beside a style LoRA; with hires on; with an Edit; with a mask;
   with the ControlNet card on.
   Expected: each ends with an image; say how each looks (none was tried).
5. LCM picked on a model with no few-step LoRA.
   Expected: a blurred image and no error (known; nothing warns).
6. Info and Reuse on a few-step image.
   Expected: `SAMPLER` reads `LCM SGM Uniform` or `Euler SGM Uniform`; Reuse lights
   both buttons, sets CFG 1 and ticks the LoRA.

## Left from QA pass 14

1. Paint a mask by hand on a 1024 px image (SDXL).
   Expected: the ring and the stroke follow the hand without lag. (The pass painted
   with synthetic mouse moves only; those were fluid.)
2. The mouse wheel over a long prompt field, in Classic and in a block, by hand.
   Expected: the text scrolls. (The wheel events of the QA tool moved nothing, in the
   settings panel either, so this says nothing about the app.)
3. Windows: a model in a folder whose path has an accent.
   Expected: the log has `UNet text length : free`; a long prompt generates.
4. With the app open on the generator, copy a ControlNet folder into `controlnets/` by
   hand.
   Expected: to note whether the card lists it without a restart (the folder is seen
   when it appears; a folder still being copied at that moment may need a restart).
5. A DirectML build, if one is still made: generate on SD 1.5, then with
   `--controlnet <folder> --control-image <edges.png>`.
   Expected: generates. (The CPU fallback of the UNet takes the same input list as the
   GPU run, and the ControlNet's session uses the UNet's options; both paths were
   compiled, never run.)
