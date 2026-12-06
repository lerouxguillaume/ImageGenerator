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
