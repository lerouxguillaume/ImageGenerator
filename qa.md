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

## Left from QA pass 14

1. Paint a mask by hand on a 1024 px image (SDXL).
   Expected: the ring and the stroke follow the hand without lag. (The pass painted
   with synthetic mouse moves only; those were fluid.)
2. The mouse wheel over a long prompt field, in Classic and in a block, by hand.
   Expected: the text scrolls. (The wheel events of the QA tool moved nothing, in the
   settings panel either, so this says nothing about the app.)
3. Windows: a model in a folder whose path has an accent.
   Expected: the log has `UNet text length : free`; a long prompt generates.
4. Import a ControlNet file again while a generation runs with that ControlNet.
   Expected: the log says the ControlNet exists and is replaced when the export is
   complete; the replacement waits for the generation; afterwards the card still has
   it selected and a generation works. (Not run: the import dialog cannot be left
   while an import runs, see `backlog.md`. The re-import alone ends "Done", but the
   "exists / replaced" message was never seen.)
5. With the app open on the generator, copy a ControlNet folder into `controlnets/` by
   hand.
   Expected: to note whether the card lists it without a restart (the folder is seen
   when it appears; a folder still being copied at that moment may need a restart).
6. A DirectML build, if one is still made: generate on SD 1.5, then with
   `--controlnet <folder> --control-image <edges.png>`.
   Expected: generates. (The CPU fallback of the UNet takes the same input list as the
   GPU run, and the ControlNet's session uses the UNet's options; both paths were
   compiled, never run.)
