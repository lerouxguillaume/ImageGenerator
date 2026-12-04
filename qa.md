# QA

Things that are built but that nobody has seen working yet: what to do, and what should
happen. An item is removed once it has been checked; what a check finds wrong goes to
`backlog.md`. Planned features are in `roadmap.md`.

"Window" means the app's own window, on Linux (`./build-cuda/image_generator`) or on
Windows. "Windows" means it has to be seen there.

## Fixes after QA pass 13 (2026-12-04)

The report is `qa-report-13/report.md` on the share (exe `500a9f8`): 50 PASS, 2 FAIL
(B2, D3). These fixes are built but not seen in the window yet.

1. Make the window as narrow as it goes (716 px) with an image selected.
   Expected: the action bar has two rows of smaller buttons (Edit, Delete, Info, then
   Reuse, Upscale, ×4), all inside the bar and all clickable; the gallery strip and the
   image sit above it. In a wide window the bar is one row, as before.
2. Open Info on images whose model or LoRA name has an underscore
   (`perfectdeliberate_v5SD15`, `goblin_v0.1a`), and move through several images.
   Expected: the underscore shows on every row. (The cause was a guess: text drawn
   between two pixels. If it still fails, note the row and the window size.)
3. Type `(castle:1.3)` in a prompt, generate, open Info, then Reuse.
   Expected: `(castle:1.3)` everywhere (column, prompt field, the `parameters` text of
   the PNG), not `1.30`. `(castle:1.25)` stays `1.25`.
4. Open Info on an image made with hires mode Upscaler, on an upscaled image and on an
   image made with Edit.
   Expected: the HIRES, UPSCALE and SOURCE values use a second line when they are long;
   the hires strength, the upscaler's full name and the source's strength can be read.
5. `image_generator --headless-upscale --in A.png --out B.png`, without `--upscaler`,
   with no model loaded.
   Expected: the log names Real-ESRGAN x4plus (`realesrgan_x4plus`), and has no "SD
   model released for the upscale" line.
6. Cancel a generation, read the log.
   Expected: `=== Pipeline cancelled after ... ===`, not "Pipeline complete".

## Inpainting (2026-12-04)

docs/10_pipeline/inpainting.md. Checked so far, headless on the Linux CUDA build, SD 1.5
only: two masks drawn outside the app (a monument replaced by a barrel, a helmet by a
bare head), pixels outside the mask unchanged. In the window, on Linux in a nested
display driven by a script (SD 1.5, one image): steps 1 to 4 below went as expected,
except that nobody has looked at the result of step 4 closely, and painting was done by
synthetic mouse moves, not by hand. Not seen: steps 5 to 9, SDXL, Windows.

1. Select an image, click **Edit**.
   Expected: the EDITING SOURCE card has, under the strength slider, **Paint mask** and
   **Clear mask** (greyed). The primary button reads "Edit Image".
2. Click **Paint mask**.
   Expected: the button is lit, the strength goes to 0.75 if it was lower, a Brush slider
   and "Left drag paints, right drag erases" appear. Over the image a white ring follows
   the pointer; the slider changes its size.
3. Drag with the left button on the image, then with the right button over part of it.
   Expected: a translucent red area follows the brush without holes, the right button
   removes it. The primary button reads "Inpaint", Clear mask is no longer greyed. The
   `×` on the image and the buttons of the action bar still work.
4. Paint an object, write what should replace it in the prompt, click **Inpaint**.
   Expected: the overlay as for a generation; the new image is selected, the painted
   area is replaced, the rest is the same image to the pixel, no visible line at the
   join. Info on it: `SOURCE  <file>, strength 0.75, inpainted`.
5. Select the source again in the gallery.
   Expected: the mask is still on it; Inpaint again gives another version of the area.
   On any other image the mask is not drawn and the help line says "Select the source
   image to paint".
6. Click **Clear mask**; then paint again, and click **Edit** on another image.
   Expected: the mask goes and the button reads "Edit Image"; with a new source the mask
   is gone and the brush is off.
7. Turn hires on with a mask painted, Inpaint.
   Expected: the card says "Hires fix is not applied with a mask"; the image has the
   size of the model, the progress bar fills once.
8. Open Info with the brush on, in a wide then in a narrow window.
   Expected: painting works on the visible part of the image and never under the column.
9. Click Inpaint and try to paint while the run is going.
   Expected: nothing is painted during a run.
10. An SDXL model: steps 1 to 4. Windows: steps 1 to 4.
    Expected: the same. To note: whether painting stays fluid on a 1024 px image.

## Prompt in blocks (2026-12-04)

docs/85_prompt/prompt_dsl.md, docs/70_ui/ui_architecture.md. Checked so far, in the
window on Linux in a nested display driven by a script (SD 1.5): the card in both forms,
the token count and its red state, the six fields filled with Tab / Shift+Tab, the wheel
in a long field, a generation (identical to the pixel to the Classic image with the same
words and seed), Info, Reuse of a Blocks image and of a Classic image, the switch both
ways with and without an edit, a preset saved in Blocks, the form kept across a restart,
the compiled line with boosters. Not seen: the steps below.

1. In Blocks, click the **Blocks** / **Classic** buttons right after typing a long text.
   Expected: one click is enough. (In the scripted check one click on Blocks, sent right
   after a typed text, did nothing; the next ones all worked. Probably the synthetic
   input; to confirm by hand.)
2. In a block field: double-click a word, select with the mouse, Ctrl+Z, copy and paste.
   Expected: as in the classic field.
3. Apply a preset saved before this feature, in Blocks.
   Expected: the card goes to Classic with the preset's text. (Covered by the domain
   tests only.)
4. With an LLM loaded, in Blocks.
   Expected: Enhance is greyed, with "Enhance works on a Classic prompt"; in Classic it
   works as before.
5. An SDXL model: type in Blocks, generate, Info, Reuse.
   Expected: as on SD 1.5; no compiled line under Style.
6. Windows: the card in both forms, a generation from Blocks, Info, Reuse, a preset.
   Expected: the same as on Linux.

## Long prompts (2026-12-04)

docs/10_pipeline/pipeline_orchestration.md, docs/20_models/model_loading.md. Checked so
far, headless on the Linux CUDA build: the domain tests (cut rules, `BREAK`, weights
across a cut, blocks packed into chunks, the freeing of the UNet's text length); the
SD 1.5 goldens, the LoRA one included (exact); one SD 1.5 and one SDXL image with a 105-token prompt whose last
subject, past token 90, is in the image. Not seen: the steps below.

1. A LoRA ticked and a prompt over 75 tokens, SD 1.5 then SDXL.
   Expected: the LoRA shows in the image; the log has `Loading unet (text length
   freed, ControlNet inputs added)` on SD 1.5 and `(text length freed)` on SDXL. (With a short prompt the SD 1.5 LoRA golden matches exactly; a LoRA with a
   long prompt, and any SDXL LoRA, have not been run since the change.)
2. In the window, type past 75 tokens, then past 225.
   Expected: the card goes from `N / 75 tokens` to `N tokens, 2 chunks`, then to red
   `N tokens: the last M are not read`. Generating works in each case.
3. In Blocks, fill the fields until the count passes 75; generate; open Info.
   Expected: the compiled line (SD 1.5) shows `BREAK` between two blocks, not inside
   one; Info shows the prompt without `BREAK`; Reuse gives the fields back.
4. Type `a knight BREAK a castle at night` in Classic.
   Expected: `N tokens, 2 chunks`; the image has both.
5. A long negative prompt (over 75 tokens) with a short prompt.
   Expected: generates; the log says `Negative prompt is N tokens: 2 chunks`.
6. Hires on, img2img and inpainting, each with a prompt over 75 tokens.
   Expected: as with a short prompt.
7. Time per step with a 2-chunk and a 3-chunk prompt against a short one, SD 1.5 and
   SDXL.
   Expected: about the same; to note if not.
8. Windows: the log line `UNet text length : free` for each model on the share (the
   older SDXL exports were not looked at), one long prompt on SD 1.5 and on SDXL, and a
   model in a folder whose path has an accent.
   Expected: `free` everywhere; a model that says `77 (one chunk)` still generates, cut
   at 75.

## Generation code reshaped (2026-12-04)

Four commits that move code and change no image (`src/portraits` to `src/sd`, the run
and pass state out of the cached model, `runPipeline` split, one input list for the
UNet). On Linux CUDA the goldens are exact on SD 1.5 and SDXL after each, hires and
cancel in the hires pass included; the Windows exe compiles. Not seen: anything running
on Windows, and the export scripts split the same day on an SDXL import.

1. Windows: generate on SD 1.5 and on SDXL, then with a LoRA, img2img, inpainting, and
   hires in each of its three modes.
   Expected: as before the change; with the same seed and settings, the same image as
   the exe `500a9f8` gave.
2. Windows: cancel during the hires pass, then generate again without hires.
   Expected: the second image is normal, at the base size.
3. Windows: Enhance, then generate; import a model while another is loaded.
   Expected: as before (the image model is released for the LLM and for the import).
4. A DirectML build, if one is still made: generate on SD 1.5.
   Expected: generates. (The CPU fallback of the UNet now takes the same input list as
   the GPU run; that path was compiled, never run.)
5. Windows: import one SDXL checkpoint.
   Expected: about the usual time, the model generates. (The split of the export
   scripts was proven byte-identical on an SD 1.5 import only; an SDXL import cannot
   run on the Linux box.)

## ControlNet, headless (2026-12-04)

Built and checked on Linux CUDA with SD 1.5 and the canny ControlNet
(docs/10_pipeline/controlnet.md). Not seen: Windows.
A ControlNet folder has to be copied to the Windows machine first (from the Linux box:
`~/sd_models/controlnet/control_v11p_sd15_canny/`, 690 MB), with an edge image (white
lines on black).

1. Windows, every SD 1.5 model on the share: generate without ControlNet.
   Expected: as before; the log has `Loading unet (text length freed, ControlNet inputs
   added)` and `UNet ControlNet  : 12 + 1 inputs`. A model whose log says `no inputs`
   still generates: to note, with its name.
2. Windows, headless: `--headless-generate --model <SD 1.5 model> --prompt "a house in a
   meadow" --controlnet <folder> --control-image <edges.png> --out <file>`.
   Expected: the image follows the lines of the edge image. With `--control-strength 0`
   the image is the one made without the three flags.
3. The same with `--hires`, with `--init <image> --strength 0.7`, and with a LoRA.
   Expected: generates, still following the lines. Hires may be slow (backlog.md).
4. The same with an SDXL model.
   Expected: refused at once with `ControlNet is not available for SDXL models yet.`
6. Windows, headless: item 2 with a photo as `--control-image` and `--control-canny`.
   Expected: the image keeps the outlines of the photo. `--headless-canny --in <photo>
   --out <file>` writes the edge image alone (white lines on black).
5. A DirectML build, if one is still made: item 2.
   Expected: generates. (Never run: the ControlNet's session uses the UNet's options.)

## ControlNet in the window (2026-12-04)

The CONTROLNET card of the settings panel, under HIRES FIX
(docs/10_pipeline/controlnet.md, "The window"). Checked on Linux CUDA with SD 1.5.
Not seen: Windows, and the file dialog on either system. Before: copy the ControlNet
folder into `controlnets/` next to the exe (a folder to create), so that it is
`controlnets/control_v11p_sd15_canny/controlnet.json`.

1. An SD 1.5 model, no `controlnets/` folder.
   Expected: the card shows the switch greyed out with "none installed"; a click does
   nothing.
2. With the folder: turn the switch on, select a photo in the gallery, `Use selected`.
   Expected: the file name in the card's header, and under `Edge detail` the edges of
   the photo, white on black. Moving `Edge detail` changes the number of lines.
3. `Choose image...`, pick a photo from another folder.
   Expected: a file dialog opens; the preview shows the edges of that photo. After the
   dialog the app still saves images and presets in the usual places.
4. Generate with a prompt that names another subject.
   Expected: the image keeps the outlines of the photo. Info shows a `CONTROL` row
   (`canny, strength 1, edges of <file>`). `Control strength` at 0 gives an image that
   ignores the photo.
5. Turn off "Detect the edges", with an edge image (white lines on black) as the image.
   Expected: the preview is the image itself; the generated image follows its lines.
6. Select an SDXL model with the switch on.
   Expected: the card shows the switch off with "not for SDXL yet"; Generate makes a
   plain image. Back on the SD 1.5 model, the card is as it was.
7. Change `Edge detail` and `Control strength`, select an image made with the
   ControlNet in step 4, Reuse, Generate.
   Expected: the card comes back on that image's photo, detail and strength; the new
   image is the same as the one reused. Reuse on an image made without ControlNet
   turns the switch off.
8. Reuse on an image whose photo was chosen from another folder, after `×` on the card.
   Expected: the switch is off and the note says `ControlNet image not found: <file>`.
9. Close the app with the card on and an image chosen, start it again.
   Expected: the card is as it was left (switch, image, preview, sliders).
10. With the card on and a photo chosen, Presets > Save As. Change the photo and the
    sliders, then apply that preset.
    Expected: the card comes back on the preset's photo, switch and sliders.
11. Apply a preset saved earlier (or saved with the card off) while the card is on.
    Expected: the card does not change.
12. Apply the preset of step 10 after deleting or moving its photo.
    Expected: the switch is off and the action bar says `Preset: ControlNet image not
    found: <file>`.

## ControlNet imported from the window (2026-12-04)

docs/55_import/import_pipeline.md, "A ControlNet file". Checked so far: the domain tests
(the file recognised in both layouts, the family read from it, the id, the staging
rules, staging folders not listed) and the script tests; the real file
`control_v11p_sd15_canny_fp16.safetensors` is read as "ControlNet, SD 1.5, F16" with
the id `control_v11p_sd15_canny`; the script alone (`import_model.py --kind
controlnet`, Linux) imports that file in 48 s with a peak of 7 GB of memory and leaves
`controlnet.onnx`, its 722 MB `.data` and `controlnet.json` (sd15, 12). Nothing has been
seen in the window, on Linux or on Windows: the dialog, the move out of the staging
folder and the card have not been run.

1. Menu > Import Model, Browse, pick `control_v11p_sd15_canny_fp16.safetensors`, Import.
   Expected: the Arch row reads `ControlNet  ·  SD 1.5  ·  F16   (auto-detected)`; the
   list has four steps (no "Verify inference"); the bar moves during "Export ONNX"
   without `(1/1)`; the end is "Done" in green with `Import complete:
   control_v11p_sd15_canny`. To note: the time it takes.
2. Look at the ControlNet folder (`controlnets/` next to the app).
   Expected: `control_v11p_sd15_canny/` with `controlnet.onnx`, `controlnet.onnx.data`,
   `controlnet.json`; no `.staging` folder left. `models/imported/registry.json` has no
   new entry and the model list is unchanged.
3. Go to the generator without restarting, select an SD 1.5 model.
   Expected: the CONTROLNET card offers `canny`; a generation with a control image
   follows it (as in "ControlNet in the window").
4. Import the same file again, with the card on that ControlNet; once with a
   generation running.
   Expected: the log says the ControlNet exists and is replaced when the export is
   complete; the replacement waits for the generation; afterwards the card still has
   `canny` selected and a generation works.
5. Cancel an import during "Export ONNX", then import the file again.
   Expected: "Cancelled", nothing new in the card; the second import ends as in step 1.
   After a restart of the app there is no `.staging` folder in `controlnets/`.
6. Import an SDXL ControlNet file, if one is at hand.
   Expected: "Failed" at "Analyze file" at once, with "This ControlNet is for SDXL.
   Only SD 1.5 ControlNets can be imported for now."
7. With the app open on the generator, copy a ControlNet folder into `controlnets/` by
   hand.
   Expected: to note whether the card lists it without a restart (the folder is seen
   when it appears; a folder still being copied at that moment may need a restart).

## ControlNet on SDXL (2026-12-04, evening)

docs/10_pipeline/controlnet.md, "SDXL". Checked so far, headless on the Linux CUDA
build with `juggernautXL_ragnarokBy` and the two canny ControlNets of the diffusers team
(mid-size and full-size): the export of both, the SDXL goldens (exact), an image that
follows the drawn house with each, strength 0, a second run in the same process with a
LoRA, hires at 1.125, one image against PyTorch. Not seen: anything in the window, the
import through the dialog, Windows. This build is not on the share: QA pass 14 runs on
the exe `a7e5250`, where SDXL is still refused.

1. Import `control_sdxl_canny_mid_fp16.safetensors` from the Import dialog.
   Expected: the Arch row reads `ControlNet  ·  SDXL  ·  F16`; "Done" after about half a
   minute; `controlnets/control_sdxl_canny_mid/` with `controlnet.json` of type `sdxl`.
   The full-size file: the same in about two minutes, with about 12 GB of memory used
   by the import while it runs.
2. Select an SDXL model, then an SD 1.5 model, with an SDXL and an SD 1.5 ControlNet
   installed.
   Expected: the `Type` of the card lists only the ControlNets of the model's family
   (`canny_mid` on SDXL, `canny` on SD 1.5); going back and forth keeps the choice made
   for each family. With none installed for SDXL: the switch is greyed with "none
   installed for SDXL".
3. On the SDXL model: a photo with "Detect the edges", Generate.
   Expected: the preview is made at 1024 px; the image keeps the photo's outlines; the
   log has `Text encoders released for this run`, then `Loading controlnet`. Info shows
   the `CONTROL` row.
4. Generate again with the card on, then with the card off, then with another prompt.
   Expected: each run works; the log of the second has `ControlNet released`, then
   `Text encoders loaded again in ... ms` (about 3 s) before the text is encoded. To
   note: the time from the click to the first step, against a plain SDXL run.
5. The same with a LoRA ticked, with Edit (img2img), with a mask (inpainting), and with
   hires at 1.125.
   Expected: generates; the LoRA shows in the image.
6. The full-size ControlNet on the SDXL model, watching the GPU meter.
   Expected: generates. To note: the time per step (0.56 s on Linux; several seconds
   would mean the card overflows) and the highest figure of the meter.
7. Windows: steps 1 to 6.
   Expected: the same. The card has less room there than on Linux: the time per step
   with each ControlNet is the figure to bring back.
8. An SDXL model imported long ago (a static export), with the card on.
   Expected: either it works, or the run fails with "This model cannot take a
   ControlNet: ... Import the model again." To note which, and the log line
   `UNet ControlNet  : ...` of that model.
