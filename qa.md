# QA

Things that are built but that nobody has seen working yet: what to do, and what should
happen. An item is removed once it has been checked; what a check finds wrong goes to
`backlog.md`. Planned features are in `roadmap.md`.

"Window" means the app's own window, on Linux (`./build-cuda/image_generator`) or on
Windows. "Windows" means it has to be seen there.

QA pass 23 (2026-12-08, exe `7619970` of `main`, report `qa-report-23/report.md` on the
share) checked on Windows what was written after pass 22: the rail staying still when
the preview of a control image is made again, `--debug-frames` and F12, and a model
file known by its SHA-256 (another date, a copy under another name, a record of
before, the script's export, a ControlNet by script). All passed and are removed;
seven images of pass 21 made again are the same files (7 of 7). The saved frames show
that the rows of pixels lost in the maximized window are lost after the app (the
`Edge detail` item of `backlog.md`); the driver's present method was not tried and is
not in the scope. What the pass found is in `backlog.md`, "From QA pass 23".

QA pass 24 (2026-12-08, exe `7a6766e`, report `qa-report-24/report.md`) stopped at its
first check: the CUDA 12 package of ONNX Runtime 1.32.0 did not load on the test
computer's CUDA 12.4 and every model ran on the processor
(docs/00_overview/build_system.md). It saw an unknown command-line flag refused on
Windows (removed from here) and no connection during one SD 1.5 run on the processor.
The build then went to CUDA 13.

QA pass 25 (2026-12-08, exe `1d56a6a`, report `qa-report-25/report.md`; CUDA 13.5 and
cuDNN 9.29 on the test computer) ran that pass again on the card. All passed and are
removed: the three sessions on CUDA at 81.7 ms a step for SD 1.5, the seven images of
pass 21 the same pictures (mean difference 0.35 to 0.93 on 255) and the same files
when made twice, the steps as fast as in pass 23 and the models loaded about twice as
fast, the peaks of the card 4557 and 11837 MiB, every thing that runs a model, the
LLM, an import and its model, no connection headless or in the window, and the
reading of the file shown as `Reading the model file… n %` (it starts at once, so
`Analyzing file…` is never seen, and the last value seen is 94 %). The loud fallback
to the processor was seen by accident. Not run: the recovery after an out-of-memory
error (below). Its one finding, an SDXL image on the processor that did not follow the
prompt, was the pass's own script: the prompt had lost its quotes and the run used its
first word, `a` (the run's log). What it showed is that a word belonging to no flag was
passed over without a message.

QA pass 26 (2026-12-08, exe `7f121ef`, report `qa-report-26/report.md`) checked what
was written after pass 25. All passed and are removed: a word that belongs to no flag
is refused in about 0.1 s with its message, before anything is loaded, in a sequence
file too; with the LLM library 0.20.0 Enhance answers twice with a generation between,
and the app opens no connection from its start to its end (159 samples, the LLM
loaded, a minute idle) and keeps no file; with OpenCV 4.14.0 the 22 images of pass 25
made again are the same files, byte for byte (the seven of pass 21, hires in both
modes, an Edit, an extension, the ControlNets, the detectors' drawings, an upscale,
Detail, an SDXL image), a JPEG and a PNG with transparency are read. Nothing went to
`backlog.md`. Seen and left as it is: a headless run without `--guidance` runs at 8,
the window at 7 (not decided).

QA pass 27 (2026-12-08, exe `d075d4b`, report `qa-report-27/report.md`) checked the
Python packages of an import (torch 2.15.0, diffusers 0.43.0, transformers 5.27.0,
onnxruntime 1.32.0 and the others of `scripts/requirements_import.txt`). All passed and
are removed: the first import in the dialog brings the environment to the new set by
itself (an upgrade in place, about 1:34, the setup log ending without an error); a
re-import of an SD 1.5 file (3:34 with the setup), of an SDXL file (4:06) and of a
ControlNet (0:38) end as before; every weight file is the same file as the one it
replaced, the text encoders' of both families too, and only the `.onnx` graphs,
`export.log` and `import_source.json` differ; nine images made before and after (five
SD 1.5, four SDXL: plain, a LoRA, a ControlNet, a long prompt, hires) are the same
files and the `layer(s) patched` counts are the same; no connection to Microsoft
during the setup, the exports and the verifications, none at all from the app (the
ControlNet export goes to huggingface.co for its config; the first 74 s of the setup
were not watched: on Windows the environment's `python.exe` starts the base Python as
its child, and that child is the one to watch). A headless run without `--guidance`
runs at 7 and gives the same file as with `--guidance 7`. Not tried: the text shown
when no supported Python is found (below). Nothing went to `backlog.md`.

QA pass 28 (2026-12-09, exe `2b9f262`, report `qa-report-28/report.md`) was the first
look at the "Python packages" row of the Settings window. It stopped at its first
change: the pass started the app with the path of a certificate file that was no
longer on the share, pip could reach nothing, and `Back to light` uninstalled torch
and `onnxruntime-gpu` before failing on the install. Seen before that: the state files
and packages of the CUDA state, the row and its button fitting in the maximized and
the restored window, the same row after Cancel and reopen. The environment was put
back with `--headless-python-env cuda` the same day. The whole pass was run again as
pass 29.

QA pass 29 (2026-12-09, exe `efabde3`, report `qa-report-29/report.md`) ran pass 28
again, started without the certificate variables, with the check made before a
change uninstalls. All that ran passed and is removed: with pip able to reach nothing
a change ends in about 5 s on `Nothing was changed: …`, from the row and headless, with
the files, their dates and the packages as before and no `uninstall` in the log; the
dry runs come before the first uninstall, take 5 to 7 s and download descriptions
only; a change to light takes about 48 s and one to CUDA 58 to 83 s, the files and
packages agreeing with the row; a Cancel and a closed app during the uninstall leave a
`not finished` row that the next click repairs; an import waits for a change (24 s)
and goes on by itself; an import in the CUDA state checks the UNet on the card
(`CUDAExecutionProvider`, 1:32); the row fits in its five states, maximized and not.
Not run: an install that fails after its check passed (the network was not cut; check
1 below). Its one finding: pip left four `~` folders of 3.5 GB in `site-packages`
after two changes that ended well; a setup now deletes them (check 2 below). During an
import the Generate screen cannot be reached, so a change cannot be asked then.

## Written after QA passes 28 and 29 (Windows)

1. The row's text when an install fails after its check passed (the network cut
   during the download of the CUDA torch, for instance: the pass has to find a way).
   Expected: `change to CUDA not finished`, then `Package installation failed (see
   python_env_setup.log). The next import finishes it.` whole on the row's two lines
   (pass 28 saw the older text, with the log's full path, cut to `The next ...`).

## Training a LoRA from the command line (Windows; `--headless-train`, written 2026-12-09)

QA pass 30 passed the plain `--check-only` (23 of 23, exit code 0, nothing made) and
the ten-step run (`--length 10`: ten files, the LoRA folder's copy the same bytes);
a dataset folder with an accent was read by `--check-only` there too. What is left
follows; docs/30_lora/lora_training.md has the command and what it prints. The dataset: a folder with the 23 images of the training
of 2026-12-09 and their `.txt` captions; the model: the Animagine XL 4.0 of the list;
the Python packages in the CUDA state.

1. `--check-only` with one caption file renamed away, one more image of 200 x 200 pixels
   with a caption, and a `--name` already in the LoRA folder.
   Expected: three `WARNING` lines (no caption, under 256 pixels, a LoRA of that name),
   each naming its file, 22 images go in. Put the caption back afterwards.
2. `--check-only` with an SD 1.5 model, then with the Python packages in the light
   state (`--headless-python-env light` before, `cuda` after).
   Expected: `CANNOT START` with the reason each time, exit code 1.
3. The training itself, on the 23 images, another new `--name`, the same trigger word.
   Expected: the phases, a `Step` line every 50 steps, ten `Saved:` lines (one every
   230 steps), then
   `headless-train OK: …\<name>.safetensors` after about 33 minutes; in
   `<name>_epochs\` nine numbered files, `<name>.safetensors`, `images.txt` and
   `train.log`; the card's peak and the system memory while loading (7.8 GB and
   about 7 GB on 2026-12-09). Then one image with that LoRA and its trigger word in
   the app: 722 of 722 layers patched, the character of the 2026-12-09 images.
4. A training stopped with Ctrl+C after its first `Saved:` line, with a LoRA of that
   name already in the LoRA folder.
   Expected: no `python.exe` of the environment left, the LoRA of the LoRA folder
   unchanged, the first epoch's file in `<name>_epochs\`. (What Ctrl+C does to the
   app's own process was never tried.)
5. A dataset path and a LoRA name with a space, then with an accent.
   Expected: `--check-only` reads the folder, and a run started on it reaches
   `headless-train OK` with `--length 10`. (Pass 30 read a dataset folder with an
   accent; a run on one, a space, and an accent in the LoRA's name were not tried.)

## Written after QA pass 30 (Windows; exe `2c7987e`)

Linux build and domain tests only; none of it was seen in a window, and the folder
chooser cannot run on Linux at all.

1. The LoRA list after a training. With the app open and two LoRAs ticked on the
   Generate screen (one at a strength other than 1.0), a ten-step training from the
   Train screen under a new name; then back to the Generate screen, no restart.
   Expected: the new LoRA is in the list within a second or two (with an SDXL model
   selected), unticked, at 1.0; the two ticks and the strength are as they were; no
   file of `<name>_epochs\` is listed.
2. A file copied into the LoRA folder by hand while the Generate screen is shown, then
   deleted.
   Expected: it comes into the list, then leaves it, without a restart; the other
   ticks stay. A tick on the deleted file is gone.
3. Settings, then Save, with LoRAs ticked.
   Expected: the ticks and strengths stay (they were cleared before).
4. The paths of the Train screen with a long dataset path (pass 30's
   `…\qa-report-30\datasets\kael`) and a model whose original file is known.
   Expected: the dataset's path (the left column's row, the title of the Training
   page) and the `From …` line are cut in the middle with `...`; the folder's name
   and the file's name show whole at the end.
5. The Training page while a generation runs (a batch of four started, then the Train
   screen and `Train...`).
   Expected: the red line `A generation is running: the card is read as it is, and
   the training cannot start before it ends.`; a click on Start gives `A generation is
   running: the training can be started once it has ended.` and starts nothing. When
   the last image is done, without any click: the red line goes, the checks run again,
   the log has `Image model unloaded for a LoRA training`, and Start works.
6. A ten-step training from the window on about 22 images.
   Expected: the box's first line says `each image is seen about 1 time`; no
   `Loading pipeline components` line and no square glyph in the box, nor in
   `train.log`.
7. The window closed during a training.
   Expected: as in pass 30 (no Python left, no final file), and the app's log has
   `Train: training ended (stopped): the app was closed while it ran.`
8. The folder chooser: each `...` of a folder field in Settings, and `Open a folder...`
   on the Train screen.
   Expected: the Explorer's dialog (address bar, left pane, `Nouveau dossier`, a
   `Sélectionner un dossier` button), not the old tree `Rechercher un dossier`; it
   opens inside the field's folder (inside the open dataset on the Train screen); it
   is modal; the chosen folder goes to the field or opens as a dataset; Annuler
   changes nothing; a folder with an accent or a space comes back whole. After a
   choice, a generation still writes its image to the output folder (the app's working
   folder was not moved).

## The sheet's page after QA pass 31 (Windows; written 2026-12-09, not built for Windows)

Built on Linux, `ctest` only: nothing of this was seen in a window.

1. The seed field emptied on the sheet's page.
   Expected: a line `No seed: one is drawn for the whole sheet, and written here.`,
   `Make the sheet` still enabled. `Make the sheet`: the field holds a number at once,
   the ten images are on that seed (the log's `seed N`, the line `The images shown`),
   and `Make the sheet again` without touching the field gives the same images.
2. A sheet being made.
   Expected: `image N of 10, loading its file` for about twenty seconds, then
   `step n of M` moving; never `step 0 of M`.
3. `Stop` clicked while an image loads its file, and once more while the steps move.
   Expected: the button reads `Stopping...` and is greyed at the click, with a line
   `Stopping: a file being loaded finishes first, ...`; in the first case the run ends
   when the load is over (up to some twenty seconds), in the second at once.
4. Coming back to a sheet already made (`< Training`, `Sheet...`; then after a restart).
   Expected: the button reads `Make the sheet again`; a line `The images shown: 28
   steps, guidance 5, Euler a, 832 x 1216, seed 777.` (the settings they were made
   with) above `A new sheet, each image: ...`; after a restart, before the Generate
   screen was opened, a note `The Generate screen has no model selected yet: ...`.
5. The sheet's page at half the screen's width.
   Expected: under the file the list has, `10 of 10 (the last)` whole in green (the
   words `in the LoRA list` only where they fit).
6. `Keep the selected file` or `Make the sheet again` while a batch runs, then wait.
   Expected: the red line `A generation is running: ...`, gone by itself when the
   batch has ended.
7. A whole sheet on the page, `Make the sheet again` with another prompt, `Stop` after
   the second image.
   Expected: while it runs, the new images fill the first cells and
   `<name>_epochs\sheet\` still holds the ten old files (the new ones are in
   `sheet.new\`); after the stop, the ten old images are back in their cells with
   `The sheet made before is shown again: ...`, `<name>_sheet.png` is unchanged and
   `sheet.new\` is gone. The same when the window is closed during the second image.
   Then the whole sheet made again: the ten new images and a new `<name>_sheet.png`,
   no `sheet.new\`.
8. A first sheet of a run (no sheet before), stopped after the third image.
   Expected: as before, `3 of 10 images were made before the stop.`, three images in
   `sheet\`, no `<name>_sheet.png`.
9. A training under a name that has a sheet (ten steps, the tick off), then `Sheet...`.
   Expected: every cell reads `not made`, the button `Make the sheet`;
   `<name>_epochs\sheet\` and `<name>_sheet.png` are gone from the start of the
   training.

## The sheet of the epochs, files from outside (Windows; exe `b91e042`, written 2026-12-09)

Seen on Linux with stand-in files only: no image of a sheet was ever made by a model,
the Windows chooser of several files and the drop were compiled and never run.

1. The sheet of a full run (`Sheet...` on the Training page, name `qa30_kael`).
   Expected: ten files found; the prompt proposed starts with the file's trigger word
   (`kael_tw`) even with the trigger field empty; seed 777; a line saying the settings
   used. `Make the sheet`: ten images one after the other, `image N of 10, step ...`
   moving, the grid filling; at the end `<name>_epochs\<name>_sheet.png` and ten images
   in `<name>_epochs\sheet\`, nothing in the output folder. The character comes in
   over the files (the first ones are someone else).
2. `Stop` while a sheet is made, then `Make the sheet again`.
   Expected: it ends at the next step, the page says how many images were made, the
   page can be left again; the second run deletes the first one's images at its start.
3. The tick `Then make the sheet of its files` before a ten-step training.
   Expected: the sheet's page opens and the sheet starts when the training ends, with
   no click.
4. The file the list has, and another kept. On the sheet of `qa30_kael`:
   `In the LoRA list: file 10 of 10 (the last).` and that image framed in green. A
   click on image 3 (framed light), `Keep the selected file`.
   Expected: the line says file 3, the green frame moves, `lora\qa30_kael.safetensors`
   is the bytes of `qa30_kael-000003.safetensors`, the ten files of `_epochs\` are
   untouched. Refused with a red line while a generation runs.
5. The kept file is the one used. An image with `qa30_kael` ticked (seed fixed) before
   the Keep, the same after it without restarting, then file 10 kept again and the same
   once more.
   Expected: the second image differs from the first; the third is the first again.
6. `Try it`.
   Expected: the Generate screen, the model of the training page selected, `qa30_kael`
   ticked at 1.0, the other ticks as they were, `kael_tw` first in the prompt (not
   added twice when it is there already; Ctrl+Z takes it back).
7. `Add files...` on the dataset page, and the box of an empty dataset.
   Expected: the Explorer's dialog with several files selectable; the images are
   copied, a `.txt` of the same name selected with its image is its caption, a file
   that is not an image is left and counted in a line, an image chosen from the
   dataset's own folder is not copied twice, a name already taken gets `_2`; the
   originals are untouched; the caption of the first image without one opens. The
   second time the dialog opens on the folder of the first.
8. Files dropped from the Explorer on the dataset page.
   Expected: while held over the page, a veil and `Drop to add to this dataset`; on
   the drop, the same rules as 7. On the other pages and screens the pointer refuses
   and nothing is copied. A folder dropped is counted as left. An empty dataset's box
   says `Drop images here, or click to choose`. The log has `File drop: files can be
   dropped on the window` at start.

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

## Left from QA pass 27

1. A computer with only Python 3.10 cannot be tried on the test computer; the text
   shown when no supported Python is found reads `Install Python 3.11 or 3.12 …`
   (seen only if one can make the app not find its Python).

## Not reachable

1. "Browse" of the import dialog during a generation cannot be reached (the way back to
   the menu is closed during a run): nothing to check, kept here so it is not asked
   again.

## To judge by eye (the passes made the images)

These are questions of taste, not checks.

1. `qa-report-16/img/F_app_sheet.png`: whether Recolour replaces the three inpainting
   tries of the wishlist (no. 18). Pass 16 found the folds and the light kept, the
   colour lighter than typed.
2. `qa-report-17/img/`: the extensions (`B1_sbs.png`, `E1_sbs_lr.png`, `E1_sbs_tb.png`)
   and the painted masks (`A3_edge_zoom.png`, `B4_join_zoom.png`, `E3_zoom.png`) with
   the graded soft edge: whether the extensions are good enough as they are, and how
   bad the painted masks look (decided 2026-12-08: the graded edge stays for both;
   what is wrong waits for the inpainting ControlNet, `roadmap.md`, "Inpainting and
   outpainting: what is left").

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
