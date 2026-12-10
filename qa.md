# QA

Things that are built but that nobody has seen working yet: what to do, and what should
happen. An item is removed once it has been checked; what a check finds wrong goes to
`backlog.md`. Planned features are in `roadmap.md`.

This file does not grow with the passes. A pass gets no paragraph here: what it checked
and measured is its report (`qa-report-<n>/report.md` on the share) and the commit that
follows it (`git log --grep "QA pass"`). The paragraphs of passes 23 to 33 are this
file at `e3b5a5d`.

"Window" means the app's own window, on Linux (`./build-cuda/image_generator`) or on
Windows. "Windows" means it has to be seen there.

## Written after QA passes 28 and 29 (Windows)

1. The row's text when an install fails after its check passed (the network cut
   during the download of the CUDA torch, for instance: the pass has to find a way).
   Expected: `change to CUDA not finished`, then `Package installation failed (see
   python_env_setup.log). The next import finishes it.` whole on the row's two lines
   (pass 28 saw the older text, with the log's full path, cut to `The next ...`).

## Written after QA pass 33 (Windows; written 2026-12-10, not built for Windows)

Built on Linux, `ctest` only: nothing of this was seen in a window, and no command of
it was run. The dataset, the model and the packages are those of pass 33.

1. The sheet's page of one LoRA while the Trigger word field of the training page
   holds the word of another (a short training under another name and trigger word
   first, as E2 of pass 33; then the first name typed, `Sheet...`).
   Expected: the proposed prompt starts with the trigger word of the LoRA whose files
   the page shows, not with the field's; seed 777. A prompt typed by hand is kept on
   the same LoRA's page, as before.
2. The app started for the first time after the deploy, the Python packages in the
   CUDA state before it.
   Expected: Settings says `CUDA (imports are checked on the card)` and the training
   page has no `Cannot start` for the packages: no install is asked (pass 33 had to
   run one because a comment of the pins file had changed). `.setup_complete` may keep
   its `requirements-fnv1a:` line until the next install, which writes `pins-fnv1a:`.
3. `--headless-train --check-only` with `--dataset`, `--model`, `--trigger` and a
   `--name` that is in the LoRA folder of Settings, without `--lora-dir` and without
   `--checkpoint` (the model's original file chosen once with `Choose...` in the
   window, or known from its import).
   Expected: the first lines are `Settings: ...\config.json` and `LoRA folder: ` with
   the folder of Settings; `Model: ... from` the original file; the `WARNING` of the
   name already there. `config.json` is the same file afterwards (hash).
4. The same with `--config` naming a copy of `config.json` whose `loraBaseDir` is
   another folder, then naming a file that is not there, then a file that is not JSON.
   Expected: the copy's folder on the `LoRA folder:` line; then `no such file` and
   `the settings cannot be read`, exit code 1 both times, nothing written.
5. A dataset opened on the Train screen whose folder's name is a LoRA of the LoRA
   folder (or has a `<name>_epochs\` folder there), `Train...`.
   Expected: the Name field proposes `<name>_2` (`_3` when `_2` is taken too), and the
   right side has no line about a name already there. A dataset whose name is free
   proposes the name itself.
6. The training page with a name typed that has a LoRA, files of its training and a
   sheet; then one with a LoRA and no `_epochs` folder (a LoRA from elsewhere).
   Expected: `A LoRA named "..." is already there: it will be replaced, and the files
   of its training and their sheet removed.`, whole; then the line ending at `it will
   be replaced.` A click on `Start the training`: the button turns red and reads
   `Click again to replace "..."`, nothing starts. A click anywhere else, or a
   character typed in a field: the button is `Start the training` again. Two clicks
   in a row start the training.
7. `--headless-train` (not `--check-only`) with a `--name` that is taken, `--length 10`.
   Expected: the `WARNING` line, then `CANNOT START: The name "..." is taken, and
   nothing is replaced unless --replace is given.`, exit code 1, no file changed. With
   `--replace`: it runs to `headless-train OK`.
8. A training under a name that has the ten files of a whole run, stopped after its
   first `Saved:` line (from the window with Stop, and from the command line with
   `--replace` and Ctrl+C).
   Expected: `<name>_epochs\` holds the first file of this run, `images.txt` and
   `train.log`, and none of the files of the run before; the sheet of before is gone;
   `<name>.safetensors` of the LoRA folder is the same file as before (hash). The
   sheet's page of that name shows one file.
9. The LoRA list open with a words box, then a click on the model button.
   Expected: the list and the box close and the model menu is whole, nothing over it.
   With the menu open, a click on `LoRA (n)` closes the menu.
10. `HIRES FIX` on, mode `Upscaler`, with `Real-ESRGAN general x4 v3 (compact)` chosen.
    Expected: `with Real-ESRGAN general x4 v3 (compact) (chosen at Upscale)`, whole,
    with a margin before the card's right edge.
11. An upscaler chosen in the list, the app closed with its X, started again.
    Expected: the list has it lit (pass 33 ended the app with Stop-Process there).

## Left from QA pass 33

1. The window made narrow, so that the action bar's buttons go on two rows (not in the
   pass).
   Expected: `Upscale`, the scale button and `v` stay together; the list of the
   upscalers stays inside the panel.

## Left from QA pass 20

1. An image made before 2026-12-08 with a depth ControlNet and a photo of another shape
   than the run (black bars), run again with `--from-image` and no other flag.
   Expected: the same file as then, with its bars. Not run in passes 20 and 21: the
   reports of passes 17 and 18 keep only square depth images, so such an image has to
   be found or made with an older exe. (The rule is in the domain tests.)

## Left from QA pass 25

1. The recovery after an out-of-memory error on ONNX Runtime 1.32.0, as in pass 19
   (SDXL, the driver's Sysmem Fallback off by the user's hand): the next plain run
   after the error.
   Expected: it runs at its normal speed. (Not run in pass 25: the driver setting was
   declined. Pass 19 saw it on 1.24.4.)

## Not reachable

1. "Browse" of the import dialog during a generation cannot be reached (the way back to
   the menu is closed during a run): nothing to check, kept here so it is not asked
   again.
2. The text shown when no supported Python is found (`Install Python 3.11 or 3.12 …`):
   the test computer has one, so it is seen only if the app can be made not to find it.

## To judge by eye (the passes made the images)

This is a question of taste, not a check.

1. `qa-report-16/img/F_app_sheet.png`: whether Recolour replaces the three inpainting
   tries of the wishlist (no. 18). Pass 16 found the folds and the light kept, the
   colour lighter than typed.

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
4. The mouse wheel over the open words box of a LoRA, by hand.
   Expected: nothing scrolls under it (the list, the rail).
