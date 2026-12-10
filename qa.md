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
(docs/build_system.md). It saw an unknown command-line flag refused on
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

QA pass 30 (2026-12-09, exe `62ffb61`, report `qa-report-30/report.md`) was the first
look at the Train screen on Windows, real trainings from the window included; what it
left is the section on `--headless-train` below, and what was written after it was
checked by pass 31.

QA pass 31 (2026-12-09, exe `b91e042`, report `qa-report-31/report.md`) checked what
was written after pass 30, the sheet of the epochs and files from outside: 39 of 42
checks passed and are removed. The Explorer's folder chooser opens inside each
field's folder and gives back a folder with an accent whole; `Add files...` and files
dropped on the dataset page copy the images with their captions, name a taken name
`_2`, refuse what is in the dataset already, count the rest as left, and leave the
originals as they were (the drops were made by hand: the pass's tool cannot drag);
a drop anywhere else is refused; the LoRA list follows its folder within a second or
two and keeps the ticks; a sheet of ten images is made in 5 min 45 s, about 34 s an
image, with the card at 10.9 to 11.9 GB and nothing written to the output folder; the
character comes in from the second file; a file kept from the sheet is the one the
next image uses (the image differs in 99.98 % of its pixels, and is the first one
again, byte for byte, once the last file is put back); the window closed during a
training or a sheet leaves no Python and says so in the log. What it found on the
sheet's page (an empty seed taken as 777 without a word, a Stop of 22 s with nothing
on screen, the button and the line of settings after coming back, a whole sheet lost
when the next one is stopped) was written the same day and checked by pass 32.

QA pass 32 (2026-12-09, exe `5d0c71d`, report `qa-report-32/report.md`) checked the
sheet's page as written after pass 31: 18 of 18 passed, and the nine checks are
removed. An empty seed is drawn once, written into the field and used again; the page
reads `loading its file` (about 22 s an image) then the steps, and `Stopping...` once
Stop is clicked; a sheet made again stays in `sheet.new\` until its tenth image, then
takes the place of the one before within a second; stopped during a load (12 to 21 s
to the end), during the steps (under a second) or by closing the window (the process
gone after about 13 s), it leaves the sheet before with the same hashes and no
`sheet.new\`; a first sheet stopped keeps its three images; a training under the same
name removes the sheet a second after its start and nothing else. What it found (the
Stop button moved by a line that came with the first image, the prompt and seed of
one LoRA's page carried to another's, the check line silent about the sheet a
training removes, `FEATURES.md` still saying nothing was run for real) was written the
same day and is the section "Written after QA pass 32" below.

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
follows; the header of `scripts/train_lora.py` and the feature guide have the command. The dataset: a folder with the 23 images of the training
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

## Written after QA pass 32 (Windows; written 2026-12-09, not built for Windows)

Built on Linux, `ctest` only: nothing of this was seen in a window.

1. A sheet being made, watched from the click to the second image.
   Expected: a line `The images being made: 28 steps, ..., seed N.` under the seed
   from the first moment, the same until the run ends; the `Stop` button stays at the
   same place the whole time. After the end the line reads `The images shown: ...`.
2. The sheet's page of one LoRA with a prompt and a seed typed, `< Training`, another
   name typed that has files (another trigger word), `Sheet...`; then back to the
   first name.
   Expected: the second page has its own proposed prompt (its trigger word) and seed
   777, not what was typed; back on the first name, the proposed prompt and 777 again.
   Leaving and opening the page of the same LoRA keeps what was typed.
3. The checks of the training page with a name that has a LoRA and a sheet, then a
   name that has a LoRA and no sheet.
   Expected: `A LoRA named "..." is already there: it will be replaced, and the sheet
   made of its files removed.`, then the line ending at `it will be replaced.`

## Thumbnails (written 2026-12-10; Linux build and `ctest` only, not seen in a window)

1. The gallery strip of the Generate screen with images of fine detail (hair, fabric,
   line art, 1024 px), beside a capture of the same strip made with exe `5d0c71d`;
   the same for the dataset grid of the Train screen and the page of a sheet.
   Expected: the same pictures at the same places and sizes, the colours unchanged,
   the detail smoother (no grain, no jagged lines) where the earlier ones had some;
   a small image of the dataset (under the cell's size) as before.

## The words of a LoRA (written 2026-12-10; Linux build and `ctest` only, not seen in a window)

The LoRA folder needs a LoRA trained in the app, one from elsewhere whose file has its
training tags (most files made with kohya's trainers), and a few-step LoRA (Lightning,
LCM), all of the selected model's family.

1. The LoRA list open.
   Expected: a `words` mark between the name and the strength on the first two, none on
   the few-step LoRA; a long name is cut before the mark; a click on a name still ticks
   it, the strength field still takes a click.
2. A click on the mark of the LoRA trained in the app.
   Expected: a box right of the list, level with the row and whole inside the window:
   the LoRA's name, `Trigger word, set at training. Click it to copy it.`, one word,
   the one typed at the training. A click on it: its border lights, `Copied: <word>`
   under it, and Ctrl+V in the prompt gives the word.
3. The mark of the LoRA from elsewhere, the first box still open.
   Expected: the box is now that LoRA's, with no `Copied:` line: `Most used training
   tags (the trigger word is usually among the first). Click one to copy it.`, at most
   12 words, each with a count, the largest first. A click on one copies that one.
4. Closing: the mark again; Escape (the box goes, the list stays; a second Escape
   closes the list); a click outside both; the wheel over the box (nothing scrolls
   under it); a model of the other family chosen with a box open.
   Expected: the box closes each time, and never stays without its list.
5. The window made narrow and low with a box open on the last row.
   Expected: the box stays whole inside the window.

## The choice of the upscaler (written 2026-12-10; Linux build and `ctest` only)

The `upscalers\` folder with its three upscalers; an image selected.

1. The `v` button after `Upscale` and the scale button.
   Expected: a list opens above the button, whole inside the result panel: three rows,
   each a name and one or two lines saying what it is good at; the one in use lit
   (`Real-ESRGAN x4plus` on a fresh `config.json`). The button reads `^` while open.
   Escape, a click on the image, on the rail or on the menu bar closes it.
2. A click on `Real-ESRGAN x4plus anime`, then `Upscale` on a drawing.
   Expected: the list closes; the log has `Upscaler: Real-ESRGAN x4plus anime
   (realesrgan_anime_x4) chosen`, then the upscale runs with that one (the log's
   `=== upscale ===` line names it), and the `UPSCALE` row of the new image's Info too. `config.json` has
   `"upscalerId": "realesrgan_anime_x4"`; after a restart the list has it lit.
3. `HIRES FIX` on, mode `Upscaler`.
   Expected: a line under the modes, `with Real-ESRGAN x4plus anime (chosen beside the
   Upscale button)`; it follows a new choice in the list at once; the hires run uses
   that upscaler (Info: `upscaler Real-ESRGAN x4plus anime`). In `Pixel` and `Latent`
   the line is not there and the cards below move up by its height.
4. The window made narrow, so that the action bar's buttons go on two rows.
   Expected: `Upscale`, the scale button and `v` stay together; the list stays inside
   the panel.
5. Settings: a fourth row `Upscaler directory:` with `upscalers` in it, under the LoRA
   one. Tab goes through the four fields in order; `...` opens the folder chooser on
   that folder. A copy of the folder with one upscaler only, chosen there, then Save.
   Expected: the list of check 1 has that one upscaler, lit, and `Upscale` runs it;
   `config.json` has the new `upscalerDir`. An empty folder chosen: `Upscale` is
   disabled with `No upscaler installed`, and the hires mode `Upscaler` is greyed.
   The folder put back afterwards.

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
