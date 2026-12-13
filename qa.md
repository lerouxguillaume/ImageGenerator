# QA

Things that are built but that nobody has seen working yet: what to do, and what should
happen. An item is removed once it has been checked; what a check finds wrong goes to
`backlog.md`. Planned features are in `roadmap.md`.

This file does not grow with the passes. A pass gets no paragraph here: what it checked
and measured is its report (`qa-report-<n>/report.md` on the share) and the commit that
follows it (`git log --grep "QA pass"`). The paragraphs of passes 23 to 33 are this
file at `e3b5a5d`; the checks pass 34 ran are this file at `11bb38f`,
those of pass 35 (both runs) this file at `e0b9390`, those of pass 36 this file at
`01bed87`, those of pass 37 this file at `41e4869`.

"Window" means the app's own window, on Linux (`./build-cuda/image_generator`) or on
Windows. "Windows" means it has to be seen there.

## Written after QA passes 28 and 29 (Windows)

1. The row's text when an install fails after its check passed (the network cut
   during the download of the CUDA torch, for instance: the pass has to find a way).
   Expected: `change to CUDA not finished`, then `Package installation failed (see
   python_env_setup.log). The next import finishes it.` whole on the row's two lines
   (pass 28 saw the older text, with the log's full path, cut to `The next ...`).

## Left from QA pass 34 (Windows, build `11bb38f`)

The pass ran the checks of the trainings' list, of the command line as commands and of
what was written after pass 33; these are the ones it did not run.

1. The training page of a dataset with more trainings than fit.
   Expected: `n more below (the wheel)` and the wheel, by hand, moves the rows (the
   pass never had more than three rows).
2. `train list --dataset DIR` and the training page, for a dataset that has a training
   made before the record (no `run.json`, its `train.log` naming that folder), and with
   a `<name>_epochs\` folder without a log in the LoRA folder.
   Expected: the first under `Trainings of this dataset`, with the images, the length
   and the day of its log and no model; the second under the trainings whose dataset
   is not known. (The pass used a copy of the dataset: every earlier training named
   another folder, and none was without a log.)

## A LoRA given by its path (written 2026-12-10)

A checkpoint over 2 GB given to `--lora-file` is named as a checkpoint (QA pass 36,
B1). Left, not run by the pass:

1. Windows: the same checkpoint `.safetensors` over 2 GB copied into the LoRA folder.
   Expected: it is in no list, and `list loras` names it as not listed, with `a
   Checkpoint, not a LoRA`.

## An image made by another tool (written 2026-12-10)

On Linux: the domain tests (this app's own text read back, an A1111 text written by
hand from the format), `info` and `--from-image` on a hand-made PNG, Info and Reuse in
the window on it. Never on a real file from another tool.

1. Windows: a PNG made by another tool whose `parameters` text is the A1111 form (the
   prompt, `Negative prompt:`, then `Steps: ..., Sampler: ...`), copied into the output
   folder, then selected; Info, then Reuse; then `info` on it.
   Expected: Info starts with `MADE BY another tool`, the prompt has no `<lora:...>`
   tag, the LoRAs are LORA rows, the model is the name the other tool gives with
   "(as the other tool names it)"; Reuse fills the prompts, steps, CFG and seed, keeps
   the model selected, and the line under the buttons names what it did not take;
   Detail is greyed with "Detail needs an image made in the app". `info` prints the
   same. (QA pass 35b had a Civitai PNG whose `parameters` holds JSON: `No generation
   data in this file`, which is the roadmap's "more sources". A file in the A1111 form
   has still not been seen.)

## Failures said in the app's words: what is left (written 2026-12-11)

The rest of audit R17. Changed for the user: an out-of-memory error during an upscale
or a detail has its own words; an image saved without its generation data is said; the
"Preset not saved" banner waits for the end of a generation. Not changed for the
user: the other failure texts (they are now sorted in the code into the user's doing,
a mistake of the code, and a model that misbehaves), the import's messages when a new
export cannot be moved in. Ran on Linux: the domain and runtime tests, golden `verify`
exact 6/6 on SD 1.5 and SDXL with their LoRA (CUDA build). Not run: the
window, Windows, a real out-of-memory error in an upscale or a detail, an image saved
without its data (no way was found to make one on purpose: check 2 says what to
report if one is seen).

1. An out-of-memory error during an **Upscale** and during a **Detail**, if one can be
   made (another program holding most of the card).
   Expected: "Out of GPU memory during the upscale. Close other programs that use the
   card and try again." / "Out of GPU memory during the detail pass. ...", not a text
   that speaks of hires, and not the runtime's own words. The next generation works.
   To report if it cannot be made: nothing.
2. To report whenever seen: a banner "Saved without its generation data", or a line
   `note: ... was saved without its generation data` on the terminal, with the log's
   "Generation data not written (...)" line.

## After QA pass 36 (written 2026-12-12)

Two log lines the pass found wrong, changed on Linux, that need the Settings and Train
screens of `main`'s window (the two others were seen by pass 37).

1. Windows: an output folder typed in Settings as `C:/<folder>/out`, Save, a restart.
   Expected: the log's `Config loaded: outputDir=C:\<folder>\out`, with backslashes
   (`config.json` keeps the folder as typed). The pass read `C:/...` there.
2. The window, a model loaded by a generation, then the Train page opened.
   Expected: the log's `Image model unloaded for the Train page (loaded again by the
   next generation)`; it said `for a LoRA training`, with no training started.

## After QA pass 37 (branch `qt`, written 2026-12-13)

What the pass found wrong on the test page and the frame, changed on Linux. The app
folder is `image-generation-qt`; the page is `window --debug-components`.

1. The keyboard: Tab from a field of several lines, forward and back; Enter on a
   button, a chip and a segment; Tab to the cross of a notice, then Space.
   Expected: Tab leaves the field and types nothing; Enter does what Space does; the
   cross has the ring and closes its notice.
2. The controls not offered, under the mouse; `--debug-press components.off@2000`.
   Expected: no change of shade, no tip on the bin; no outline and no tag on the
   button, and the log's `WARN` line.
3. A click on an empty place of the page, then on a button, while the keyboard is in a
   field; then a letter typed.
   Expected: the field's border is no longer blue and the letter goes nowhere.
4. By hand: the first slider dragged with the mouse going up and down.
   Expected: the page does not move.
5. `--debug-press components.icon@2000`.
   Expected: the outline whole at the left of the first column.
6. A one-line field entered with Tab and left with Tab, nothing typed.
   Expected: the `Given:` line does not change.
7. The frame: Cancel clicked while the card says `Decoding image...` (a try or two).
   Expected: the new image is shown, the log ends with `Pipeline complete`. A Cancel
   during the steps still keeps the image of before and writes no file. The card
   never shows a part-filled bar at `Step 0`.
8. The log's `Window: plugins read from` line.
   Expected: backslashes.
9. To look at: the slider field's name (`Hires ...`), seen with coloured fringes for
   an instant when the assistant empties the field (pass 37, J5); cause not found.

## The top bar of the Qt window (branch `qt`, written 2026-12-13)

On Linux, under Xephyr: the bar in the frame, the four meters of the test page, the
tip under the mouse. Not seen: the bar moving or changing colour while the window is
open (the card's figures did not move during the looks).

1. Windows, the frame: the mouse on `GPU` at the right of the top bar; then a
   generation with an SDXL model, the bar watched.
   Expected: the tip `Graphics memory: X of 12.0 GB` under the bar, whole inside the
   window, its figures those of the Task Manager's dedicated memory (to 0.1 GB); the
   bar grows as the model loads, without a jump, orange from 75 % and red from 90 %,
   and comes back when the window is closed and opened again.
2. The test page: the four meters under `Memory meter`.
   Expected: green at half, orange at four fifths, red nearly full, and the last one
   dim and empty with the tip `Graphics memory: not detected`.
3. Windows, the frame, Activity (the button at the right of the meter; the hand
   presses it as `frame.activity`). With an output folder that cannot be written to
   in `config.json`: Generate, the notice closed by its cross, then the button.
   Expected: a red `1` on the button's corner with the notice; the panel has the
   failure with its text and the time of day, and the count is gone once the panel
   was opened; the same failure made again brings the red `1` back and the panel has
   two entries, the latest first.
4. The panel closed four ways: its cross, its button, Escape, a click on the image.
   Expected: each closes it, and the click on the image does nothing else.
5. A real generation with the panel open, then closed.
   Expected: a blue `1` on the button while it runs; in the panel `Generating` with
   the words of the progress card (`Step 7 / 25`), which follow it; the entry leaves
   when the run ends, and a finished run adds none.
6. The test page maximized (its fourth column is past 1440 px): the two buttons with
   a count, the three cards, the panel with entries and the one with `Nothing yet`,
   the assistant's head; under the first column, the title of a screen.
7. The frame, the icon bar: each entry clicked, and by the keyboard (Tab, then Enter).
   Expected: Train, Library, Models and Settings show their title alone (`Train a
   LoRA`, `Library`, `Models`, `Settings`) and their entry is lit; back on Create the
   texts typed before are there, with their undo. The log has `Window: screen Train`.
8. A generation started, then Library while it runs, then Create.
   Expected: the run goes on (Activity has it, with its blue `1`); back on Create the
   progress card is there, and the image at its end. A failure made while another
   screen is shown has its notice at the bottom right of that screen.
9. Assistant in the icon bar, twice; then opened and hidden by the arrow of its panel
   (the hand: `nav.assistant`, `assistant.hide`).
   Expected: a panel with `Assistant` and an arrow, nothing under them, between the
   icon bar and the page, which gets narrower; the entry is lit while it is open,
   beside the entry of the screen shown.
10. The window made narrower than 1280 px with the assistant open, on Create.
    Expected: the panel lies over the image, with a shadow, and the prompt panel keeps
    its width; wider again, it is beside the image.

## The list command (written 2026-12-11)

"Before the port" 8, first part: `list WHAT` prints what is installed. Ran on Linux
(CPU build, a scratch app folder): the six lists (2 models and one whose folder is
missing, 4 LoRAs with their words, 7 ControlNets, 3 upscalers with the one in use, 2
detectors, 1 preset), `--json FILE` for each, `list things` (refused with the six
names, exit code 1), `help list`. Not run: Windows, the real app folder, an empty
folder, a model list that cannot be read.

1. Windows: `list models` on a copy of the app folder with no `registry.json`.
   Expected: `models: 0`, `list OK`.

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
3. A click on `LoRA (n)` while the model menu is open: the open menu lies over the
   button, so the click picks a model (pass 34).
4. An out-of-memory error made on purpose with hires (SDXL, in the window and with
   `generate`), to read the banner, the recovery and the log's line for the test of
   `sd::classifyOrtFailure`: the app's own limits prevent it. The slider stops before
   the size that does not fit, and `--hires-scale 2` on 1536 x 1024 is brought down to
   1.22 and ends well (pass 35b, K6). The path is run by `runtime_tests` (`testCardFull`,
   a toy UNet that asks for a tensor nothing holds). A real error's lines go into the
   test the day a log has one.

## To judge by eye (the passes made the images)

This is a question of taste, not a check.

1. `qa-report-16/img/F_app_sheet.png`: whether Recolour replaces the three inpainting
   tries of the wishlist (no. 18). Pass 16 found the folds and the light kept, the
   colour lighter than typed.
