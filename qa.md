# QA

Things that are built but that nobody has seen working yet: what to do, and what should
happen. An item is removed once it has been checked; what a check finds wrong goes to
`backlog.md`. Planned features are in `roadmap.md`.

"Window" means the app's own window, on Linux (`./build-cuda/image_generator`) or on
Windows. "Windows" means it has to be seen there.

QA pass 19 (2026-12-07, exe `7aebc69`, report `qa-report-19/report.md` on the share)
checked the fixes after pass 18 on Windows: the end of a headless run and of the app,
the backup of a broken file, the rebuilt model list, the app after an out-of-memory
error (SDXL; SD 1.5 could not be made to run out of memory). All passed and are
removed. What is below is what no pass can run and what is left to the eye and to the
hand.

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
