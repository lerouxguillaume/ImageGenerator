# QA

Things that are built but that nobody has seen working yet: what to do, and what should
happen. An item is removed once it has been checked; what a check finds wrong goes to
`backlog.md`. Planned features are in `roadmap.md`.

This file does not grow with the passes. A pass gets no paragraph here: what it checked
and measured is its report (`qa-report-<n>/report.md` on the share) and the commit that
follows it (`git log --grep "QA pass"`). The paragraphs of passes 23 to 33 are this
file at `e3b5a5d`; the checks pass 34 ran are this file at `11bb38f`,
those of pass 35 (both runs) this file at `e0b9390`, those of pass 36 this file at
`01bed87`.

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

Three lines the pass found wrong, changed on Linux; they show on Windows only, or
only in a console. Not built for Windows.

1. Windows: an output folder typed in Settings as `C:/<folder>/out`, Save, a restart.
   Expected: the log's `Config loaded: outputDir=C:\<folder>\out`, with backslashes
   (`config.json` keeps the folder as typed). The pass read `C:/...` there.
2. The window, a model loaded by a generation, then the Train page opened.
   Expected: the log's `Image model unloaded for the Train page (loaded again by the
   next generation)`; it said `for a LoRA training`, with no training started.
3. Windows: `import` of a checkpoint that is already in the list, Ctrl+C during the
   UNet step.
   Expected: `Cancelled.` and `Import: removed the unfinished re-import <id>.staging`,
   and no `Export log:` line (it named a file of the folder just removed). An import
   that fails still prints `Export log:`, and the file is there: to report if one is
   seen.
4. Windows, with the relative folders of the default settings: `list upscalers`.
   Expected: no path with a forward slash (the other lists and the window's lines
   were read in the pass).

## The Qt window's design system (branch `qt`, written 2026-12-13)

Step 1 of `roadmap_ui.md`, seen on Linux under Xephyr with a simulated pointer and
keys; nothing of it on Windows. The app folder is `image-generation-qt`. The page of
the components is `image_generator.exe window --debug-components`; the flags that
press and type by themselves are in `docs/golden_harness.md`.

1. Windows: the page opened.
   Expected: the log's `Window: text in Inter, 4 weights loaded` and no `WARN` line of
   Qt about a module, a font or a page; the text in Inter, the same letters as the
   Linux picture; every icon of the grid drawn, with round ends; the shadows of the
   notices and the open menu soft, not a hard rectangle.
2. The buttons, with the mouse: each look (plain, primary, danger, ghost) under the
   mouse, held down, and the row that is not offered.
   Expected: a lighter shade under the mouse and a darker one held down; a hand for a
   pointer; the row not offered faint, with no change under the mouse and no hand.
3. The keyboard: Tab from the first button through the page, Shift+Tab back, Space
   and Enter on a button, a chip and a segment.
   Expected: a ring a little off the control the keyboard is on, none after a click;
   the controls not offered are passed over; Space and Enter do what a click does; a
   slider's track is passed over and its field is not.
4. An icon button: the mouse held still on each of the first three.
   Expected: its tip after a moment (about 0.4 s), above the first, below the second,
   at the right of the third; gone when the mouse leaves.
5. The field of one line: a text typed and Enter; more typed and Escape; a text typed
   and Tab.
   Expected: `Given: <text>` under the fields after Enter and after Tab; Escape puts
   back the text given last. With an accent and by the IME's keys (é, ñ): as typed.
6. The first slider (1 to 4 by 0.25): a click on the track, a drag; in its field
   `1.125`, `9`, `abc`, `2,5`, then `77` and Escape.
   Expected: the drag stops on quarters; `1.125` is taken as it is; `9` becomes `4`;
   `abc` puts the value of before back; `2,5` becomes `2.5`; Escape puts `2.5` back;
   `Edited: <value>` follows each change and nothing else.
7. The menu: its chip clicked; a row chosen by a click; opened again, the arrows and
   Enter; opened again, Escape; opened again, a click elsewhere.
   Expected: it opens above the chip, whole, the chosen row in the accent's colour;
   the arrows start from that row; the chip takes the name of the row chosen; Escape
   and the click elsewhere close it and choose nothing.
8. The hand, one run each: `--debug-press components.primary@1500`, `components.icon`,
   `components.chip`, `components.segment.1`; `--debug-type "components.line=red
   fox@600"`, `"components.slider=3.25@600"`; `--debug-press components.opener@600`
   with, in a second run, the row pressed while the menu is open if a way is found
   (one press per run: to report if none).
   Expected: the control outlined and tagged "Assistant", it shrinks and comes back
   while a ring leaves it, then it does what a click does (the chip is on, the second
   segment chosen, the menu open); a field glows and is tagged while its text fills,
   and its text is given at the end (`Given: red fox`, `Edited: 3.25`);
   `components.off` answers nothing and the log has the `WARN` line.
9. The frame (`window`, a model in the list): the icon bar; a generation, looked at
   while it loads and while it counts steps; Cancel during the steps; a generation
   with an output folder that cannot be written to.
   Expected: the icons and labels of the bar, Create marked; the progress card at the
   bottom of the image, its bar full and breathing during the load, then filling
   with the steps; Cancel stops the run and no file is written; the failure is one
   card at the bottom right of the image, above the progress card's line, red, which
   stays until its cross is clicked.
10. The frame: an image file dropped on the image area with the mouse; a file that is
    not an image.
    Expected: the border lit while the file is held over the area; the image shown;
    for the other a notice, and nothing shown. (Not tried on Linux: Xephyr has no
    drop.)
11. By eye, to report with a picture: the "Assistant" tag at 10 px and the text of
    the chips and segments at 12 px (the prototype had 10.5 and 12.5); the tag above
    Generate, which covers the end of the model's name during a press; the alert mark
    of an error notice; whether a page of this size is sharp on a screen scaled to
    125 % or 150 %.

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
