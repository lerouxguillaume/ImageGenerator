# QA

Things that are built but that nobody has seen working yet: what to do, and what should
happen. An item is removed once it has been checked; what a check finds wrong goes to
`backlog.md`. Planned features are in `roadmap.md`.

"Window" means the app's own window, on Linux (`./build-cuda/image_generator`) or on
Windows. "Windows" means it has to be seen there.

QA pass 21 (2026-12-08, exe `28bdcd4` of branch `regional-prompt`, report
`qa-report-21/report.md` on the share) checked the fixes written after pass 20 and five
old sightings on Windows, headless and in the window. The fixes passed and are removed;
an image without a new option is the same file as in passes 19 and 20 (7 of 7). None of
the five sightings was seen again and their items left `backlog.md` (the start of the
app was not tried after a reboot of the computer). What it found wrong is in
`backlog.md`, "From QA pass 21", with the `Edge detail` label of pass 20, seen again.

## Left from QA pass 20

1. An image made before 2026-12-08 with a depth ControlNet and a photo of another shape
   than the run (black bars), run again with `--from-image` and no other flag.
   Expected: the same file as then, with its bars. Not run in passes 20 and 21: the
   reports of passes 17 and 18 keep only square depth images, so such an image has to
   be found or made with an older exe. (The rule is in the domain tests.)

## Written after QA pass 21 (Windows)

Built on Linux only (the Windows part of item 1's code has not been compiled yet); not
in a Windows exe.

1. Start the app (it opens maximized), open the Generate screen, close it. Then start
   it again, un-maximize the window, drag a border to another size, maximize it again.
   Expected: the log has a `Window sizes:` line at the start and one more at each
   change, with `SFML`, `view`, `viewport`, `client area`, `window`, `work area`, `dpi`
   and `maximized` or `not maximized`.
   To report: every such line, copied whole; and for the maximized window, from a
   full-size capture of the screen, the first and the last screen row the app draws
   on (pass 21: rows 23 to 1028, with three dark rows under them). The fix of the row
   of pixels lost at three heights of the window (`backlog.md`, the `Edge detail`
   item) depends on which of these sizes differ.

2. CONTROLNET card on an SD 1.5 model at 768 × 512, a square image, the button on
   "Already a control image", the Type on the canny ControlNet; then click Type until
   the depth ControlNet, and on until canny is back. Do not choose another image.
   Expected: with canny the preview is the whole image with black bars; with depth
   it changes at once to the image cut to the run's shape, no bars; back on canny the
   bars are back. Generate with depth right after the change: no flat band in the
   image. (In pass 21 the preview kept its bars under the depth ControlNet until
   another image was chosen.)

3. SIZE card on an SDXL model at 1024 × 1024: click the width field, type 1536, press
   Tab (the height field has the focus, 1024 in it); look at the card; press Enter.
   Then click the width field, type 1216, Tab, type 832, look, press Escape.
   Expected: before Enter the name reads `Custom` and no ratio button is lit, and the
   same after Enter; with 1216 × 832 typed the name reads `Landscape` and `3:2` is lit
   before any Enter, and after Escape the card is back to 1536 × 1024 `Custom`. (In
   pass 21 the name read `Square` beside a typed 1536 × 1024 until the field was
   left.)

4. PROMPT card in Classic on an SD 1.5 model: type `a knight standing in a castle
   hall, (castle:1.3), night`; then the same on an SDXL model.
   Expected: each chip under the field has its whole label inside its box, with the
   same space on the right as on the left, the long one and `castle 1.3×` included;
   the same on both models. (In passes 14 and 21 the box of a chip on SD 1.5 ended
   inside its label: `a knight standing in a castle ha` in the box, `ll` outside.)

## Not reachable

1. "Browse" of the import dialog during a generation cannot be reached (the way back to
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
