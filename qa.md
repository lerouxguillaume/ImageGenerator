# QA

Things that are built but that nobody has seen working yet: what to do, and what should
happen. An item is removed once it has been checked; what a check finds wrong goes to
`backlog.md`. Planned features are in `roadmap.md`.

This file does not grow with the passes. A pass gets no paragraph here: what it checked
and measured is its report (`qa-report-<n>/report.md` on the share) and the commit that
follows it (`git log --grep "QA pass"`). The paragraphs of passes 23 to 33 are this
file at `e3b5a5d`; the checks pass 34 ran are this file at `11bb38f`,
those of pass 35 (both runs) this file at `e0b9390`, those of pass 36 this file at
`01bed87`, those of pass 37 this file at `41e4869`, those of pass 38 this file at
`74f8e9d`.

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

## After QA pass 38 (branch `qt`, written 2026-12-13)

What the pass found wrong in the frame, changed on Linux. The app folder is
`image-generation-qt`.

1. `window --debug-press frame.activity@2000`.
   Expected: the "Assistant" tag whole, under the button (it has no room above); on
   an entry of the icon bar it is above, as before.
2. A failure's notice and its card in Activity.
   Expected: the red mark reads as `!`, a line and a dot apart from it.
3. A click in the prompt field's margin (its last pixels at the bottom, or beside
   the text), then a letter typed; then a click in the middle of a text of two lines.
   Expected: the border goes blue and the letter is at the text's end; the click in
   the text puts the cursor where it was made.
4. The mouse on the Activity button, a click, the mouse left on it; then away and back.
   Expected: no `Activity` tip over the open panel; the tip is back once the mouse
   has left and come again.
5. A second generation, the image area watched as the new image replaces the old one.
   Expected: no empty frame between the two.
6. The meter after the window is closed and opened again with a model's run before
   (not asked by pass 38).
   Expected: the tip's figure is the card's at that moment.

## The command layer (branch `qt`, written 2026-12-13)

Every button of the window now runs a command, and the assistant's press runs the same
one. The log's `Command:` lines say each run and who asked.

1. Each button by the mouse: the six entries of the icon bar, the arrow that hides the
   assistant, Activity (its button, its cross, Escape, a click on the page), a notice's
   cross, Generate, Cancel. Expected: each does what it did in pass 38, and the log has
   one `Command: <id> (user)` line per click.
2. `window --debug-press create.generate@6000`, and a click on Train before the 6 s.
   Expected: Create comes back by itself, Generate is shown pressed and tagged, the
   run starts; `Command: create.generate (assistant)` in the log, and at the run's end
   `Command: the job of create.generate is done`.
3. Generate while a run goes on. Expected: the button is faint and answers nothing,
   by the mouse and by Enter.
4. `window --debug-press create.cancel@2000` with nothing running. Expected: nothing
   is pressed; the log has `Command: create.cancel (assistant) refused: Nothing is
   running.`
5. An image file dropped on the image area by hand. Expected: it is shown, as before;
   the log has `Command: create.image (user):` and its path.
6. `window --debug-components --debug-press components.chip@2000`. Expected: the chip
   is pressed and turns on, as before (a sample has no command).
7. Ctrl+K, and a click on "Search or run a command" in the top bar. Expected: the page
   dims and a card opens near the top with a field and nine commands, the first one
   current, "Cancel the generation" faint with "Nothing is running." at its right; a
   mouse that lies on a row and does not move leaves the first row current.
8. In the search: `lib` typed, then Enter. Expected: one row, "Open the Library"; Enter
   shows the Library and closes the search; the log has `Command: nav.library
   (palette)`. Then the arrows, the mouse on a row and a click on it, Enter on the
   faint row (nothing happens), `zzz` ("No command for that").
9. The search closed by Escape and by a click outside its card. Expected: closed each
   time, and the keyboard back where it was (a text typed in the prompt, Ctrl+K,
   Escape, a letter typed: it goes in the prompt). Tab with the search open: the
   keyboard stays in its field. Escape was missed once on Linux under simulated keys
   and not seen again in five tries: to report if seen.
10. Ctrl+Enter with the keyboard in the prompt field, and from the Library screen.
    Expected: the run starts each time, no line is added to the prompt, Create is
    shown first from the Library; Generate reads "Generate  Ctrl ↵" and the "↵" is
    drawn (not a box). Ctrl+Enter with the search open: nothing starts.
11. The window made narrow. Expected: the search button of the top bar gets narrower,
    then leaves; Ctrl+K still opens the search, whose card stays inside the window.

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
