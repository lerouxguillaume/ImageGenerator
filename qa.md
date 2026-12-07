# QA

Things that are built but that nobody has seen working yet: what to do, and what should
happen. An item is removed once it has been checked; what a check finds wrong goes to
`backlog.md`. Planned features are in `roadmap.md`.

"Window" means the app's own window, on Linux (`./build-cuda/image_generator`) or on
Windows. "Windows" means it has to be seen there.

QA pass 17 (2026-12-06, exe `0b7c5d0`, report `qa-report-17/report.md` on the share)
ran everything this file held that day, on Windows, headless and in the window. What
passed is removed; what it found wrong is in `backlog.md`. What is below is what the
pass could not run and what is left to the eye and to the hand.

## Fixes after QA pass 17 (2026-12-06)

Built on Linux: the build and the domain tests only; the window was not opened and
nothing was built for Windows.

1. SD 1.5, HIRES FIX on, Edit an image at strength 0.5, 25 steps, run. The same with a
   painted mask, and with a side to extend.
   Expected: the bar counts the one pass (`Step 7 / 13`) and is full when "Decoding
   image..." shows. (In pass 17 a plain Edit counted `/ 26` and stopped at half.) Then
   leave Edit and Generate: `Hi-res refine — step 25 / 38` as before.
2. A batch of 4 at 50 steps, Contact sheet on or off, with the sheet of an earlier batch
   selected: cancel during the third image.
   Expected: the second image of this batch is selected (the last one written), no
   sheet. Cancelled during the first image: the selection does not move.
3. HIRES FIX on, a 12 GB card. SD 1.5 at 2:3 and scale 1.5; SDXL at 1024 × 1024 and
   scale 1.1, 1.125, 1.2, 1.5.
   Expected: the warning line (`768 × 1152: slow, may run out of memory`) is orange,
   clearly not the grey of `Second pass: ...`. On SDXL: `Second pass: 1152 × 1152` in
   grey at 1.1 and 1.125, the orange warning from 1.2 (`1216 × 1216: ...`) to 1.5
   (`1536 × 1536: ...`).
4. Close the app, copy `registry.json` and `registry.json.bak`, replace the content of
   `registry.json` by `{ cut`, start (the rebuild writes the list again).
   Expected: `registry.json.bak` is still the good list of before, never `{ cut`;
   `registry.json.corrupt` holds `{ cut`. The same rule serves `config.json` and
   `presets.json` (Settings, Save, after the file was cut by hand). Put the files back.
5. Windows: the sequence of pass 17's J1. SDXL with the Lightning LoRA, hires 1.5 in
   Upscaler mode (out of memory in the second pass), then hires 1.1 in Pixel mode, then
   hires off.
   Expected: after the failed run the log has `Out of GPU memory: the loaded model is
   released, the next run loads it again`, and the GPU meter goes down within a second
   or two. The next run logs `cache miss — loading models`, takes its 15 to 35 s of
   loading, and ends with an image; the one after is a cache hit at its usual speed.
   No `CUBLAS_STATUS_NOT_INITIALIZED`. If a run still cannot start, the banner reads
   "The graphics card is full and the run could not start. Close the app and start it
   again; ..." and not ONNX Runtime's text with the machine's name.
6. The same after an out-of-memory error on SD 1.5 (2:3 at hires 1.5, or canny at
   768 × 512 with hires 1.2), and during a Detail of several faces if one can be made
   to fail.
   Expected: the same line, and the next run works without a restart.

7. Hires on an image that is not square, at a scale that does not keep its shape:
   SD 1.5 at 3:2 (768 × 512) and 2:3 with scale 1.2, in Pixel, Latent and Upscaler
   mode; the same seed without hires beside each.
   Expected: 896 × 640 (640 × 896), and nothing is squashed: a face or a circle has
   the proportions of the image without hires; about 4 % of the picture is missing at
   the left and at the right (top and bottom in 2:3), the same amount on each side.
   In Latent mode no line or band at the two cut edges. At 1.25 and 1.5 (960 × 640,
   1152 × 768) nothing is cut.
8. The same with a canny ControlNet, where the run ends (SD 1.5, 768 × 512, hires 1.2 in
   Latent mode; in Pixel mode it ran out of memory in pass 17).
   Expected: the outlines of the second pass sit on the image's, no doubled edge.
9. Square hires runs as before: the golden harness (`hires-repro`, and the goldens)
   on Linux, or pass 17's A2 again on Windows.
   Expected: the same bytes as before this change.

10. One memory pool for all the sessions of a model (2026-12-07; measured headless on
   Linux only, `backlog.md` High item). On Windows, in the window, a fresh app:
   `juggernautXL_ragnarokBy`, the pass 14 sequence (ControlNet, the same + LoRA, an
   Edit, an inpainting run, then the mid canny ControlNet with hires 1.1).
   Expected: the log has `CUDA: one memory pool shared by the sessions`; no run slower
   than its first time; the hires pass of the last run near 0.6 s per step (4.4 s in
   pass 16), decodes at 1024 px about 2 s or less (5 to 10 s before).
11. The same app, after 10: a run at a typed 1536 × 1024, then three plain 1024 runs.
   Expected: the large run about 1.3 s per step (QA pass 16: 0.68 s per step but a
   10.3 s decode, and every 1024 decode at 6.7 to 8 s after it); the 1024 decodes
   after it about 2 to 3 s.
12. The cases the measurement did not cover, each once: hires in Upscaler mode and in
   Pixel mode on SDXL, a LoRA run, SDXL Detail, an upscale, a change of model and back.
   Expected: no error, no step or decode slower than in pass 17; after the change of
   model the log has the pool line again and the card goes down before the new load.
13. After an out-of-memory error (the J1 sequence of pass 17: SDXL + Lightning LoRA,
   hires 1.5 in Upscaler mode), the next plain 1024 run.
   Expected: the model loaded again and the run works (check 5), the pool line again
   in the log.

## Not run in QA pass 17

1. A square photo on the CONTROLNET card with the 3:2 size and hires on (SD 1.5, canny,
   scale 1.2): the run went out of memory at the decode, in the window and headless
   (`backlog.md`, High), so no image was made.
   Expected: the second pass keeps the subject at the same place and with the same
   proportions as the first. To run again at a size that ends (hires 1.2 on 512 × 512
   with a 2:3 photo, or once the memory work is done).
2. "Browse" of the import dialog during a generation cannot be reached (the way back to
   the menu is closed during a run): nothing to check, kept here so it is not asked
   again.

## To judge by eye (the passes made the images)

These are questions of taste, not checks.

1. `qa-report-16/img/sheet_B6.jpg`: whether the noise fill puts a new subject in an
   empty area well enough (wishlist no. 16). Pass 16 found a visible grain at 0.75 and
   the subject cut by the mask's straight edges at 0.95 (`backlog.md`).
2. `qa-report-16/img/F_app_sheet.png`: whether Recolour replaces the three inpainting
   tries of the wishlist (no. 18). Pass 16 found the folds and the light kept, the
   colour lighter than typed.
3. `qa-report-17/img/`: the extensions (`B1_sbs.png`, `E1_sbs_lr.png`, `E1_sbs_tb.png`)
   and the painted masks (`A3_edge_zoom.png`, `B4_join_zoom.png`, `E3_zoom.png`) with
   the graded soft edge: whether the extensions are good enough as they are, and how
   bad the painted masks look (`backlog.md`, "The graded soft edge", has a decision
   waiting).

## Left to the hand

1. Paint a mask by hand on a 1024 px image (SDXL).
   Expected: the ring and the stroke follow the hand without lag. (The passes painted
   with synthetic mouse moves only; those were fluid.)
2. The mouse wheel over a long prompt field, in Classic and in a block, by hand.
   Expected: the text scrolls. (The wheel events of the QA tool reach nothing in the
   app; in pass 16 the wheel by hand did scroll the Info column.)
3. The mouse wheel over a long Info column, by hand, at a normal width and at the
   narrowest and lowest window.
   Expected: the rows scroll and do not pass over the `INFO` header; at the narrowest
   window every row can be reached (pass 17 saw them cut after STEPS there, without a
   wheel to try).
