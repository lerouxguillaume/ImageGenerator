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
left (the rest of `--headless-train`) was checked by pass 33, and what was written
after it by pass 31.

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
same day and checked by pass 33.

QA pass 33 (2026-12-10, exe `890a827`, report `qa-report-33/report.md`) checked the
words of a LoRA, the choice of the upscaler, the new thumbnails, the three checks
written after pass 32 and the training from the command line: 26 of 27 passed and
their sections are removed. The marks, the box of a LoRA trained in the app (its
trigger word) and of one from elsewhere (its 12 most used tags with counts), the copy
of a word alone and the five ways of closing are as written; the upscaler chosen in
the list is written to `config.json` at once, used by Upscale and by hires and named
in the log and in Info, and the list follows the folder of Settings (one, none, three
again); the thumbnails are the same pictures at the same places, smoother, the mean
colours within one level; the Stop button of a sheet stays in place. The full
training from the command line took 34 min 15 s (2,300 steps, ten `Saved:` lines,
exit code 0, the card at 7,778 MiB, the free system memory down to 9.0 GB while the
model loaded), left the files of a window training and a LoRA that patches 722 of
722 layers; Ctrl+C ended a run within 3 s with no process left (the exit code was
not read); names with a space and with an accent train. The dataset was the 23 images
of `dataset_old\` (the live folder has 34 since). What failed: the sheet's page of
another LoRA took its prompt from the Trigger word field. What it found besides: the
CUDA packages said "not finished" after the deploy (a comment of the pins file had
changed), the command line not reading `config.json`, a stopped run leaving the files
of two trainings in one folder, the model menu under the open LoRA list, the hires
line without a margin. All were written the same day and are the section "Written
after QA pass 33" below; closed without a change: the gallery strip 2 px higher, the
seed field and the button's place after a stopped sheet, `upscalerId` kept when the
folder lacks it, the factor and the selection after a restart.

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
4. The mouse wheel over the open words box of a LoRA, by hand.
   Expected: nothing scrolls under it (the list, the rail).
