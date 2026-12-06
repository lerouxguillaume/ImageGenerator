# QA

Things that are built but that nobody has seen working yet: what to do, and what should
happen. An item is removed once it has been checked; what a check finds wrong goes to
`backlog.md`. Planned features are in `roadmap.md`.

"Window" means the app's own window, on Linux (`./build-cuda/image_generator`) or on
Windows. "Windows" means it has to be seen there.

QA pass 16 (2026-12-06, exe `d9dd39e`, report `qa-report-16/report.md` on the share)
ran everything this file held that day, on Windows, headless and in the window. What
passed is removed; what it found wrong is in `backlog.md`. What is below is what the
pass could not run, what is left to the hand, and the fixes written after it.

## Fixes after QA pass 16 (2026-12-06)

Built on Linux without a GPU: the build and the domain tests only. Not seen in the
window, not built for Windows.

1. Edit an image, Paint mask, paint, type a colour, click **Recolour**, and touch nothing
   else.
   Expected: the run starts at the click (`Recolour requested: ...` in the log at that
   second) and the new image is selected. (In pass 16 it only started at the next click
   on a thumbnail: the click was read after an event of the result panel.)
2. Windows, output folder left at `assets/generated`: start a generation, click "Other
   image..." on the CONTROLNET card and leave the dialog open, in another folder, until
   the image is done. Then the same with a batch of 4.
   Expected: every image is written and shown; no "Could not write the image file". The
   log's `Image saved:` line has the whole path, from the drive. (The output folder is
   now taken from the executable's folder, not from the working directory, which that
   dialog moves while it is open.)
3. After that: the gallery, Delete on an image, Reuse on an image made with a ControlNet
   whose image is in the output folder, a contact sheet, Upscale, Detail.
   Expected: as before (they all take the output folder through the same rule).
4. Settings: the output folder field still shows what was typed (`assets/generated`),
   and `config.json` keeps it as typed.

### The second batch (same evening)

Built on Linux: the build and the domain tests only. No image was generated and the
window was not opened; nothing was built for Windows.

5. The soft edge is now graded (docs/10_pipeline/inpainting.md, "During the steps"): a
   cell of the soft edge is held on the source for a part of the steps that depends on
   how near it is to the kept image. Every inpainting and every extension changes.
   Linux with the GPU first, headless, the pass 16 cases with their seeds (`qa-report-16`,
   B1, B5, B6, D2, D5):
   - an extension of 256 px on SD 1.5, each side, and 512 px on SDXL. Expected: no
     ghosted or cut object where the new part meets the source (the vase of B1 right,
     the books of D2), no line at the join, and less than before of the source changed
     near the join. To judge: whether the new part still continues the scene, or stops
     short at the join;
   - an extension with a painted mask in the same run (D5). Expected: no line of tone
     in the wall at the join;
   - a painted mask, `--mask-feather` 0, none, 32. Expected: with 0 the same file as
     before this change (a hard edge has no graded cell: to confirm by comparing with
     `B5` of the pass); with 32 a join without a ghost or a square patch;
   - the four fills at 0.75 and 0.95 (B6). To note: whether the subject is still cut by
     the straight edges of the mask;
   - an inpainting with the Lightning LoRA and with DPM++ 2M, Euler a (the cells are
     freed at different steps: every sampler has to take it). Expected: a clean join;
   - the same run twice. Expected: the same file.
6. Edit with hires on (the K4 case: a 768 px source on SD 1.5, hires 1.5).
   Expected: the card says "Hires fix is not applied to an Edit"; the result is 768 px;
   the log has no `Hires fix:` line; the progress bar ends at the end of the one pass;
   Info shows no hires. Then leave Edit and Generate: hires runs again as set. Headless:
   `--init x.png --hires` logs `Hires fix is not applied to an Edit` and makes one pass.
7. The Steps slider goes from 1 to 50.
   Expected: the Lightning LoRA at 4 steps gives a clean image; a preset or a Reuse with
   25 steps puts the handle where it was before (the middle).
8. Windows: with "Other image..." open in another folder, save a preset, open Settings
   and Save, start a generation with a LoRA ticked and a ControlNet on.
   Expected: `presets.json` and `config.json` are written next to the exe (none appears
   in the folder the dialog shows), and the generation finds its LoRA, ControlNet and
   detector. `config.json` keeps the folders as typed (`loras`, not a whole path). The
   LoRA list, the upscaler, the ControlNets and the detectors are found at start as
   before (`LoRA`, `Upscaler:`, `ControlNet:`, `Detectors:` lines of the log).
9. Windows: each of the three choosers ("Other image...", the folder buttons of
   Settings, Browse of the import dialog).
   Expected: the chooser opens above the app; a click on the app does nothing and the
   chooser stays in front; the progress and the live preview go on behind it; once it
   is closed the app takes clicks again and is in front. To note: anything odd when
   the chooser is closed (the app left behind another window, a click that is lost).
10. Windows: an import from start to end, one that fails or is cancelled.
    Expected: a green tick on each done step, a blue triangle on the running one, a red
    cross on a failed one, a dash on a cancelled one; small ticks on the lines under
    "Verify inference". No empty box.
11. Windows: close the app, replace `registry.json` by `{ cut`, start.
    Expected: as in pass 16, and one more line in the log: `the folder
    animagineXLV31_v31 is not registered again ... import its file again to list it`.
    (Put `registry.json` back afterwards.)

### The third batch (same evening, small faults of the pass)

Built on Linux: the build and the domain tests only; the window was not opened.

12. A batch of 4 with the Contact sheet switch on.
    Expected: at the end the sheet is the image selected. A batch cancelled after its
    second image: no sheet, an image of the batch (or the newest) is selected.
13. Grid view, Detail on a landscape (or any run that fails).
    Expected: the banner ("Nothing to detail ...") shows over the bottom of the grid,
    and goes when another image is selected.
14. The window at its narrowest, an image selected, in the strip and in the grid.
    Expected: the header shows the count (`1 / 221`, or `221 images`) and the button,
    not "GALLERY" written under them; at a normal width "GALLERY" is back.
15. With the app open, copy a `.png` into the output folder by hand; then delete it
    there; then a `--headless-generate` into that folder from another terminal.
    Expected: the gallery follows within a second or two each time, with no click. The
    selection does not move when a file is added (with nothing selected the newest is
    selected: to note, whether that is wanted). During a generation nothing moves until
    its end. To note on Windows with the output folder on the share: whether the
    folder's time changes there (if not, the gallery waits as before).
16. Edit, Paint mask, **Noise**, strength at 0.75.
    Expected: a line "Noise needs a strength of 0.90 or more" under the fill buttons,
    nothing overlapping; at 0.90 it goes. The same with a side to extend.
17. Upscale at x2 with the x4 model.
    Expected in the log: `Upscale done: ... the model's x4 → ...` then `Upscale: reduced
    to x2 as asked, 1536x1024`. Info on the result: `SIZE  768 × 512, as generated` and
    the `UPSCALE` row with the file's size.
18. Windows: start an import, Cancel during "Export ONNX", import the same file again.
    Expected: `Import: Unfinished export of this same file detected - resuming ...` in
    `Image_generator.log`, and the same sentence under the second header of
    `export.log`.
19. Headless: `--controlnet <a pose ControlNet> --control-image photo.png` without
    `--control-pose`; the same with a depth ControlNet.
    Expected: a `warning:` line on the console and a WARN line in the log that names
    the flag to add; the run goes on. With the flag, or with a canny ControlNet: no
    such line.

## Not run in QA pass 16

1. Hires on, mode Upscaler, with the card too full for the upscaler beside the model
   (the question never showed in the pass): the answers "Upscaler on the processor" and
   "Use Pixel this time".
   Expected: Info shows the mode that ran; "Use Pixel this time" gives `pixel`.
2. A preset saved with a ControlNet of another kind than the one on the card (a pose
   while the card is on canny): choose it.
   Expected: the photo button names that kind. (Reuse does: seen in the pass.)
3. A square photo on the CONTROLNET card with the 3:2 size, then 2:3, for **edges** and
   for **depth** (a pose and "Already a control image" were seen).
   Expected: the preview shows the photo in its own shape, centred, with black bars;
   the generation keeps the subject's proportions.
4. The same with hires on.
   Expected: the second pass keeps the bars at the same place.
5. "Browse" of the import dialog during a generation cannot be reached (the way back to
   the menu is closed during a run): nothing to check, kept here so it is not asked
   again.

## To judge by eye (pass 16 made the images)

The pass answered what it could measure; these two were questions of taste.
`qa-report-16/img/`

1. `sheet_B6.jpg`: whether the noise fill puts a new subject in an empty area well
   enough (wishlist no. 16). The pass found a visible grain at 0.75 and the subject cut
   by the mask's straight edges at 0.95 (`backlog.md`).
2. `F_app_sheet.png`: whether Recolour replaces the three inpainting tries of the
   wishlist (no. 18). The pass found the folds and the light kept, the colour lighter
   than typed.

## Left to the hand

1. Paint a mask by hand on a 1024 px image (SDXL).
   Expected: the ring and the stroke follow the hand without lag. (The passes painted
   with synthetic mouse moves only; those were fluid.)
2. The mouse wheel over a long prompt field, in Classic and in a block, by hand.
   Expected: the text scrolls. (The wheel events of the QA tool reach nothing in the
   app; in pass 16 the wheel by hand did scroll the Info column.)
