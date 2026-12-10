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
3. `train start --check-only` with `--dataset`, `--model`, `--trigger` and a
   `--name` that is in the LoRA folder of Settings, without `--loras-dir` and without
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
7. `train start` (not `--check-only`) with a `--name` that is taken, `--length 10`.
   Expected: the `WARNING` line, then `CANNOT START: The name "..." is taken, and
   nothing is replaced unless --replace is given.`, exit code 1, no file changed. With
   `--replace`: it runs to `train OK`.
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

## The trainings of a dataset: the list, Delete, Remove its files (written 2026-12-10)

Built on Linux: `ctest`, the two commands run on made-up training folders, and the
window seen through Xephyr with the same folders (the list, both removals, a
training's sheet, `Try it`, the wheel). Not seen: a real training writing its record,
anything on Windows. The `kael` and `kael_2` trainings of the share were made before
the record; `qa30_*`, `qa32_*` and `qa33_*` are there to remove.

1. `train list`, then the same with `--dataset` on the live `kael\dataset\`.
   Expected: every `<name>_epochs\` folder of the LoRA folder has an entry. `kael` and
   `kael_2` are under the dataset, with the number of images of their `images.txt`,
   the length and the day of their log, and no model. An entry whose log names another
   folder (the `qa3x_*` ones, if trained elsewhere) is not under it; one without a log
   is under "Other trainings".
2. A short training from the command line (`--length 10`, a new name), then
   `train list`.
   Expected: `<name>_epochs\run.json` is there with the dataset, the model, the trigger
   word, `"outcome": "done"` and `"stepsMade": 10`; the entry is the first of the list
   and reads `in the LoRA list (file ... of ..., the last)`, with the model's id.
3. The training page of that dataset in the window.
   Expected: the same trainings under `Trainings of this dataset`, the newest first,
   each with its buttons: `Sheet` only with files, `Try it` and `Remove its files`
   only with a LoRA in the list. Nothing overlaps the checks above at 1280 × 800 and
   maximized; with more rows than fit, `n more below (the wheel)` and the wheel moves
   them.
4. A training started in the window and stopped after its first file; one that fails
   (the original file renamed after the checks, for instance).
   Expected: `stopped at step N of 2,300, 1 file, not in the LoRA list`; the failed one
   `failed before the first step, no file, ...` or with its step. Both rows have
   `Delete`.
5. `Sheet` on the row of an earlier training while the Name field holds another name.
   Expected: the sheet's page of that training, `With the model ... (the one it was
   trained on)` for a training with a record. `< Training` comes back to the list.
6. `Delete` clicked once, then a click elsewhere; then `Delete` twice on a `qa3x_*`
   training.
   Expected: the button reads `Click again to delete "..." (... MB)`, in red, and the
   click elsewhere takes it back with nothing removed. After the second click the row
   is gone, `<name>.safetensors` and the `<name>_epochs\` folder are gone from the LoRA
   folder, the LoRA is no longer in the LoRA list of the Generate screen, and the log
   has `Train: training removed: ...` with the number of files and the size. The
   dataset's folder is as it was.
7. `Remove its files` twice on a training whose LoRA is in the list.
   Expected: the row stays and reads `in the LoRA list, its files removed`, without
   `Sheet`; the folder keeps `run.json`, `train.log` and `images.txt`; the LoRA still
   generates (`Try it`, one image).
8. A text file of your own put in a training's `_epochs\` folder, then `Delete`.
   Expected: the training's files go, the text file and the folder stay, and the page
   says the folder is left.
9. `Delete` while a generation runs (started on the Generate screen, then the Train
   screen opened).
   Expected: nothing is removed and the page says `A generation is running: ...`.
10. A LoRA ticked on the Generate screen, an image made with it, then its training
    deleted on the training page.
    Expected: no file is reported as not removed (the app does not hold the file
    open); back on the Generate screen the LoRA is gone from the list and a generation
    runs without it.
11. `train delete` on: a `qa3x_*` name; the same with `--keep-lora` on
    another; a name of a LoRA that comes from elsewhere; a name that does not exist.
    Expected: each file printed after `Removes:`, then `train delete OK`; with
    `--keep-lora` the `.safetensors` of the LoRA folder stays; the two last end with
    `FAILED: no training named ...` and exit code 1, nothing removed.

## The command line as commands (written 2026-12-10)

The commands are words (`generate`, `train list`...) and each has its own flags; the
flags before them (`--headless-generate`...) are gone, with a few renamed
(`FEATURES.md`, "The command line"). The sections above are written with the new
names. The same day the commands were made to read the app's settings (check 4): a
`generate` without `--steps` or `--guidance` no longer makes the image it made before.

Seen on Linux (CUDA build, 2026-12-10): `ctest`, the help, the refusals; the golden
harness with a `config.json` beside the binary (`verify` on SD 1.5 and SDXL with their
LoRA, all exact; `cancel-restore`, `hires-repro`, `detect`) and `sequence.sh` with
`sd15_smoke.txt`; and on SD 1.5, from a copy of the app with its own settings: `generate
--model ID` with the steps and the CFG scale of the settings is the golden `c1` byte
for byte, with `--lora NAME` the golden `c5`, the boosters added give the image of the
same prompt typed whole with `--no-config`, `--from-image` makes it again, and `info`
shows the prompt as typed. A run typed from another folder with `--out outdir/c1.png`
wrote there, the golden `c1` again. Not run anywhere: `upscale`, `detail`, `recolour`, `sheet`,
`canny`, `--controlnet NAME`, a training; nothing on Windows.

1. `image_generator help`, `help generate`, `help train`, `generate --help`.
   Expected: the list of the commands, with `sequence` apart under `For testing`; the
   flags of the command with one line each, no `--debug-...` flag among them; the three
   `train` commands; exit code 0, nothing loaded, no window.
2. One run of each command with the lines of `FEATURES.md`: `generate` (with
   `--model ID`, then with `--model-dir DIR`), `upscale`, `detail`, `recolour`, `sheet`,
   `info FILE --chain`, `detect` (pose and depth), `canny` with `--canny-low` and
   `--canny-high`, `gpu-info`, `train list`.
   Expected: each as before the change, ending with `<command> OK` (`generate OK:
   out.png`). The image of `generate --model ID` names the model in its Info as an
   image made in the window does; with `--model-dir` it has the folder's name.
3. Refusals, each expected to stop before anything is loaded with `bad command line:`,
   the reason, a `(image_generator help ...)` line and exit code 1:
   `--headless-generate --prompt a` (says a command is a word now); `generat`;
   `train` alone (names start, list, delete); `generate --prompt a --hands` (a flag of
   `detail`); `upscale --input a.png --output b.png`; `generate --model
   models\imported\<id> --prompt a` (lists the ids and names `--model-dir`); `generate
   --model X --model-dir Y`; `generate --lora A --lora-file B`; `upscale --config
   missing.json`; `sheet --no-config`; `info` alone; `train delete` alone.
4. The settings (`FEATURES.md`, "The settings"), with a model that has `numSteps`,
   `guidanceScale` and `qualityBoosters` under `modelConfigs` in `config.json`:
   a. `generate --model ID --prompt "a stone house" --seed 1 --out a.png`, no
      `--steps`, no `--guidance`.
      Expected: the log has `Settings: ...\config.json` and `Defaults: steps N; guidance
      G; added to the prompt: ...` with the model's values; the image is the one the
      window makes with the same prompt and seed on that model; its Info shows the
      prompt as typed, without the boosters.
   b. The same with `--no-boosters`, then with `--steps 12 --guidance 5`, then with
      `--no-config`.
      Expected: no `added to the prompt`; the flags' values and no `Defaults:` for
      them; `Settings: none (--no-config), the built-in values` and `steps 25; guidance
      7`, no booster.
   c. `generate --from-image a.png --out b.png`.
      Expected: no `Defaults:` line; `b.png` is `a.png` again.
   d. `--lora NAME` for a LoRA of the LoRA folder of Settings (with and without
      `.safetensors`), `--controlnet NAME` for one of the ControlNet folder, `upscale`
      without `--upscaler` after another upscaler was chosen in the window.
      Expected: found without any folder flag; the upscale uses the one chosen in the
      window (the log names it). A wrong name is refused with the names there are.
   e. `generate` without `--out`. Expected: `bad command line: generate needs --out`.

5. Ctrl+C, in a console on Windows (not tried there; on Linux a generation stopped
   0.3 s after it, exit code 130, no file):
   a. during the steps of a `generate` with `--steps 50`.
      Expected: `generate: stopping (Ctrl+C again ends it at once)`, then `generate:
      stopped`, exit code 130 (`$LASTEXITCODE`), no image, the card given back.
   b. during a `train start --length 200`, after `Phase: training`.
      Expected: `train start: stopped`, exit code 130, no Python process left, and
      `train list` says the training was stopped and at which step.
   c. during a `detail`.
      Expected: `detail: stopped` at once, exit code 130, no file.
   d. Ctrl+C twice quickly during the load of an SDXL model.
      Expected: the process ends at once, exit code 130.
6. Paths counted from the folder the command is typed in: from another folder than
   the app's, `<app folder>\image_generator.exe generate --model ID --prompt "a" --out
   out.png`, then `info out.png`; the same started from the app's folder.
   Expected: `out.png` is in the folder the command was typed in both times; the
   LoRAs, the upscalers and the detectors of Settings are still found.
7. `image_generator --version`.
   Expected: one line with the commit of the deploy (no `-dirty`), its day, `Windows`,
   `CUDA build` and the ONNX Runtime version.
8. `generate` with `--steps abc`, `--guidance high`, `--width 0`, `--hires-mode big`.
   Expected: each a `bad command line:` that names the flag, exit code 1.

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
