# QA

Things that are built but that nobody has seen working yet: what to do, and what should
happen. An item is removed once it has been checked; what a check finds wrong goes to
`backlog.md`. Planned features are in `roadmap.md`.

"Window" means the app's own window, on Linux (`./build-cuda/image_generator`) or on
Windows. "Windows" means it has to be seen there.

QA pass 18 (2026-12-07, exe `3af1dbd`, report `qa-report-18/report.md` on the share)
ran everything this file held that day, on Windows, headless and in the window. What
passed is removed; what it found wrong is in `backlog.md`. What is below is what the
pass could not run and what is left to the eye and to the hand.

## After an out-of-memory error (fix after QA pass 17, not seen)

QA pass 18 could not produce an out-of-memory error on Windows: the runs that failed in
pass 17 now end (slowly, the driver moves the overflow to system memory), even with
another program holding 11.5 GB of the card. So the line below and the reload after it
were never seen.

1. A run that fails with "out of memory" (how to produce one on Windows is not known),
   then a plain run in the same app.
   Expected: the log has `Out of GPU memory: the loaded model is released, the next run
   loads it again`, and the GPU meter goes down within a second or two. The next run
   logs `cache miss — loading models`, takes its 15 to 35 s of loading, ends with an
   image and has `CUDA: one memory pool shared by the sessions` again; the one after is
   a cache hit at its usual speed. No `CUBLAS_STATUS_NOT_INITIALIZED`. If a run still
   cannot start, the banner reads "The graphics card is full and the run could not
   start. Close the app and start it again; ..." and not ONNX Runtime's text with the
   machine's name.

## The end of a run and of the app (fix after QA pass 18, seen headless only)

1. Headless runs on Windows: the exit code and the end of the log.
   Expected: exit 0; the log ends with `ModelManager: releasing 1 cached model(s) on
   request.` and no `[CRASH]` line (pass 18: `[CRASH] SIGSEGV` and exit 1 on every run).
2. In the window: generate with an SD 1.5 model, change to an SDXL model and generate,
   change back, then close the app with its `×`.
   Expected: the log has no `[CRASH]` line; no `image_generator.exe` left in the task
   list.

## The backup of a broken file (fix after QA pass 18, domain tests only)

1. Close the app, copy `config.json` and `config.json.bak`, replace the content of
   `config.json` by `{ cut`, start, open Generate, open Settings and Save, generate once.
   Expected: `config.json.bak` is still the good copy of before (the LoRA folder, the
   LLM, the last model), never the defaults; `config.json.corrupt` holds `{ cut`. The
   same for `presets.json` (save two presets) and `registry.json` (the rebuild, then an
   import or a deleted model). Put the files back.

## A rebuilt model list (fix after QA pass 18, domain tests only)

1. Close the app, copy `models/imported/registry.json`, replace its content by `{ cut`,
   start, open Generate.
   Expected: `NoobAI-XL-v1.1` and `animagine-xl-4.0-opt` (imported from the command
   line) are back in the model list with a "registered again" line each, and generate;
   `animagineXLV31_v31` too if its `model.json` has its `capabilities` block, otherwise
   one warning line names it. No folder with a `model.json` is left out without a line.
   Put the file back.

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
