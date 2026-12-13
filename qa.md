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
`74f8e9d`, those of pass 39 this file at `c0de95b`.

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

## After QA pass 39 (branch `qt`, written 2026-12-13)

What the pass found, changed on Linux. The app folder is `image-generation-qt`.

1. `window --debug-press frame.activity@2000`, on Create.
   Expected: the "Assistant" tag whole under the Activity button, over the prompt
   panel (the pass saw its top edge alone); with the search open, the top bar is
   dimmed as the page is.
2. The search open, the mouse moved onto a row and left there, then the arrows.
   Expected: the arrows move the current row, and Enter runs the row they are on,
   not the one under the mouse; a mouse that moves again takes the current row.
3. The window just opened, nothing typed; then a letter typed in the prompt field;
   then the field emptied (spaces alone too), with a negative prompt typed.
   Expected: Generate is faint and answers nothing, by the mouse, Enter and
   Ctrl+Enter, and its row of the search is faint with "Type a prompt first."; the
   letter brings it back. `window --debug-press create.generate@2000` with no prompt:
   the log has `Command: create.generate (assistant) refused: Type a prompt first.`
4. An image file dropped by hand.
   Expected: the log's `Command: create.image (user):` line has the file's path as
   `--debug-drop` writes it (`C:\...`), not a `file:///` address.
5. To report if seen: Ctrl + the number pad's Enter starting no run (the pass saw it
   once; it worked when tried again by hand), with NumLock's state.
6. The meter after the window is closed and opened again with a model's run before
   (not asked by passes 38 and 39).
   Expected: the tip's figure is the card's at that moment.

## The import lock and the instance claim (branch `qt`, written 2026-12-13)

Part A of the log's design (`roadmap.md`), seen on Linux with a lock held by another
process; on Windows the lock is a named mutex, not seen yet. The app folder is
`image-generation-qt`.

1. An `import` of a checkpoint started, and while it exports, a second `import`
   (any file) from another console.
   Expected: the second ends at once with `import FAILED: Another import is running
   in another Image Generator (a window or a command): wait for it to end.`, and the
   first goes on to its end.
2. While the first import of 1 exports (a re-import of a model already in the list,
   so that it writes `<id>.staging`), a `generate` from another console.
   Expected: the `generate`'s log has `Import: an import is running; what earlier
   imports left is not touched`, the staging folder is still there, and the
   re-import ends with its model replaced.
3. The window open, then a `generate` from a console.
   Expected: each has its own file in `logs\`, and the command's third line says
   another Image Generator of this folder is running.

## The logs folder (branch `qt`, written 2026-12-13)

Parts B to D of the log's design (`roadmap.md`), seen on Linux. The app folder is
`image-generation-qt`; on its first start the old `Image_generator.log` and
`Image_generator.<pid>.log` files of the folder are removed.

1. The window opened and closed, then a `generate`, then `help` and `--version`.
   Expected: two files in `logs\` (`..._window_<pid>.log`, `..._generate_<pid>.log`),
   the second line of each naming the build; the command's last console line is
   `Log: <its path>`; `help` and `--version` add none.
2. A file of `logs\` opened in Notepad while the window runs, then a command.
   Expected: the window's file is not removed, accents and dashes read right.
3. To see once if it can be had: a run past 20 MB (a long session of generations).
   Expected: `<same name>.tail.log` beside it, which starts with the name of the
   first file; on Windows, when the tail is emptied it goes on writing (the emptying
   of a file the app holds open is not seen on Windows yet).
4. 35 or more commands in a row (`generate` of one step).
   Expected: 30 runs left in `logs\` at the start of the next one, the newest kept.

## A crash on Windows (branch `qt`, written 2026-12-13)

Part E of the log's design, seen on Linux only (`[CRASH] SIGSEGV`, exit code 1).

1. `window --debug-crash-after 3000`, the window started by hand or through WMI.
   Expected: no dialog; exit code -1073741819; the run's log ends with
   `[CRASH] exception 0xC0000005 (access violation, writing 0x0) in
   image_generator.exe+0x..., thread N; minidump <run>.dmp`, and that `.dmp` is
   beside it (a few MB).
2. A generation on the card, then the log read.
   Expected: no `Crash trace: the crash filter had been replaced` line; if there is
   one, report it with the line before it (a library loaded during the run).
3. After any crash with no `[CRASH]` line: the event log's entry, with
   `Get-WinEvent -FilterHashtable @{LogName='Application'; Id=1000} -MaxEvents 5 | Format-List`.
   Its code and module say what Windows ended (a heap corruption 0xC0000374 has no
   line of ours). A full dump of such a crash needs Windows Error Reporting's
   LocalDumps key on the machine (administrator): not set, to decide by Guillaume.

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
