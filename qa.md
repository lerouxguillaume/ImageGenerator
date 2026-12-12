# QA

Things that are built but that nobody has seen working yet: what to do, and what should
happen. An item is removed once it has been checked; what a check finds wrong goes to
`backlog.md`. Planned features are in `roadmap.md`.

This file does not grow with the passes. A pass gets no paragraph here: what it checked
and measured is its report (`qa-report-<n>/report.md` on the share) and the commit that
follows it (`git log --grep "QA pass"`). The paragraphs of passes 23 to 33 are this
file at `e3b5a5d`; the checks pass 34 ran are this file at `11bb38f`,
those of pass 35 (both runs) this file at `e0b9390`.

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

QA pass 35 gave `--lora-file` a checkpoint of 2.1 GB and read `2.1 GB, over the 2.0 GB a
LoRA file can be`, where a smaller one is named as a checkpoint. The rule now reads
what the file is before its size (2026-12-12). Ran on Linux: the domain test only.

1. Windows: `generate` with `--lora-file` given a checkpoint `.safetensors` over 2 GB
   (a model's original file).
   Expected: `bad command line: --lora-file <file>: a Checkpoint, not a LoRA`, at once,
   before any model is loaded, no image. The same file copied into the LoRA folder is
   in no list, and `list loras` names it as not listed with that reason.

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

## A cancel of the long tasks (written 2026-12-10)

R10 step 3b and 4: the Generate screen's job is run by one runner, the training, the
import, the change of the Python packages and the sheet of the epochs by one task class
(their thread and their Cancel, the same code for the four). Built on Linux (CPU),
`ctest` only (it kills real processes): no window run.

1. Windows: Cancel during a contact sheet, then during a recolour (QA pass 35b did not
   try these two; the generation, the upscale and the detail stopped as written).
   Expected: neither stops: it may end and show its file (and the sheet clears its
   marks), which is intended. No banner.

## One load path and an execution plan (written 2026-12-11)

R14: where each session of a model runs is decided once at load (`sd::planExecution`),
the sessions are loaded by one loop over a list of components (with or without LoRAs,
and the text encoders loaded again after an SDXL run the same way), and a LoRA merge
comes back with its options as one value. Checked on Linux (CUDA build): golden `verify`
exact 6/6 on SD 1.5 and SDXL with their LoRAs (SDXL peak 9.41 GB, as before),
`cancel-restore`, the same image and the same sessions in the load log with a LoRA
before and after; the text encoders loaded again with a LoRA (`sequence` on SDXL: a
prompt, another, the first again with its seed: the third image is the first byte for
byte, each reload merges the LoRA into both encoders, peak 9.52 GB). Not run: a
ControlNet run, a load on the CPU build.

1. Windows: in the window, an SDXL model with a LoRA ticked: generate, change the
   prompt, generate again.
   Expected: the second run's log has `Preparing text_encoder with LoRA...` and
   `Preparing text_encoder_2 with LoRA...` before `Text encoders loaded again`; the
   LoRA's look is in both images; the app's peak memory is no higher than before (about
   9.5 GB on SDXL with a LoRA).

## The import command (written 2026-12-11)

`import FILE`: the window's import without the window. Checked on Linux, on a copy of
the app: a file whose export was already on disk and out of the list gave `import OK`
and the model in `registry.json`, without Python; a file that is not safetensors, a
missing file and a LoRA gave `import FAILED` with the dialog's message (exit 1), the
LoRA refused before any Python. Not run: a real export (the import's Python environment
is not on this box), Ctrl+C during an export.

1. Windows, after QA pass 35b (the steps were counted without their names, on the
   console only; changed on Linux, not built): `image_generator.exe import <a
   checkpoint>`.
   Expected: each step is a line of the log and of the console, `[import] Export step
   2 / 4: UNet`, with the names `export.log` gives.
2. Windows, after QA pass 35b (changed on Linux, not built): `import` of a checkpoint
   that is already in the list (a re-import), Ctrl+C during the UNet step; then
   `list models` and the content of `models\imported\`.
   Expected: `import: stopped`; no `<id>.staging` folder is left (the log says
   `Import: removed the unfinished re-import <id>.staging`), and the model of before
   is listed and runs. A re-import that fails keeps its `.staging` folder, with the
   `export.log` the command names, until the next start (on purpose).

## The size and hires rules in one place (written 2026-12-11)

"Before the port" 11: the size a run has and its hires pass are `imagesize::runSize` and
`hiresRun` (`src/size/RunPlan`), called by the panel, the job builder and the pipeline;
nothing the user sees was meant to change. Checked on Linux: golden `verify` exact 6/6
on SD 1.5 and on SDXL (CUDA build); Xephyr on the CPU build: an SDXL preset at
1536 x 1024 with hires on showed the slider ending at 1.20x and "1856 x 1280: slow, may
run out of memory", Upscaler greyed without an upscaler; an Edit of a 512 x 768 image on
SD 1.5 showed "512 x 768, from the source image", and Right at 256 px "768 x 768, the
source image extended". Not run: a hires image against one of the code before (the
goldens have no hires combo), Windows.

1. Windows, SDXL: a size of 1536 x 1024, hires on at the end of the slider, Generate.
   Expected: the line under the slider gives the size the log's `Hires fix: ... target=`
   gives, and the image is that size.
2. Windows, SD 1.5: Edit an image, extend it on one side, Generate. Expected: the
   image has the size the SIZE card said.
3. Windows, after QA pass 35b (H4; changed on Linux, not built): hires on at 2.00x on
   an SD 1.5 model, then an SDXL model selected (the slider reads 1.50x), Generate;
   then the SD 1.5 model again.
   Expected: the SDXL image is 1536 x 1536 as the line under the slider says, and its
   log has no `exceeds the 1.500000 ceiling` line (the window hands the run the scale
   it shows; the line stays for `generate --hires-scale 2`); back on SD 1.5 the slider
   reads 2.00x again.

## A model family in one table (written 2026-12-11)

R13: a family's figures (sizes, hires ceilings, VAE factor, memory, preview) and the
parse of its id are `src/family/ModelFamily.hpp`; nothing falls back to SD 1.5. The
badges of the model menu say "SD 1.5" (was "SD1.5"). Ran on Linux: domain tests; golden
verify exact 6/6 on SD 1.5 and SDXL (CUDA); on the CPU build through Xephyr, a list
with an entry of arch `flux2`: the newest usable model selected, the entry greyed at
the end of the menu with "unknown family (flux2)", a click on it selects nothing, an
SD 1.5 generation with its preview.

1. Windows: open the model menu. Expected: the badges say "SD 1.5" and "SDXL", not cut
   and not over the names.

## The mask belongs to its source (written 2026-12-11)

"Before the port" 15: the Edit's source, its mask, the brush and the sides to extend
are one headless object (`edit::Session`), which resets them when the source changes.
Nothing the user sees changes. Ran on Linux (CPU build, Xephyr, SD 1.5): Edit opens at
0.50; the brush takes the strength to 0.75 and a stroke shows; Right takes it to 0.90
with "512 x 512 -> 768 x 512" and the button says Outpaint; Edit on the same image
again keeps all three; another image selected does not show the mask, and Edit on it
starts clean; the close button then Edit on the same image starts clean; the source
deleted leaves the Edit; an inpainting run redrew the painted area only ("Inpainting:
2 % of the image painted") and kept the mask after it. Not run: Recolour, an Outpaint
run, a switch to a model without a VAE encoder.

1. Windows: Edit an image, paint a mask, press Recolour. Expected: the painted area in
   the colour, in a new file, as before.
2. Windows: Edit an image, turn Right on, Outpaint. Expected: the image wider by the
   amount, as before.

## The log says who wrote a line (written 2026-12-11)

Audit Q9. The time of a log line has its milliseconds, the log's second line names
the build (what `--version` prints), and a line written by a job carries the job's
name after the level: `[INFO][job 3]` for the window's third job of the session,
`[import]`, `[train]`, `[python]`, `[sheet]`, `[llm]`. The window's own lines are as
before, but for the milliseconds. Ran on Linux: the domain tests, a generation in the
window (the build line, `[job 1]` on the generation's lines), `list models` (the
build line in a command's log). Not run: Windows, an import, a training, the LLM.

1. Windows, after QA pass 35b (fixed on Linux, not built): `train start ... --length
   10` that works, then `Image_generator.log`.
   Expected: the log is this command's own, not the one of the command before:
   `Training <name>: <n> images, 10 steps, model <id>`, a `Phase: ...` line per phase,
   ten `Saved: ...` lines, `Log: <train.log>` and `Training done: <file>`, each with
   `[train]`; the console shows the same lines and the `Step` lines.
2. Windows, the same: Ctrl+C during a `train start`, an `import` and an `enhance`.
   Expected: the log's last line is `[INFO][train] train start: stopped`,
   `[INFO][import] import: stopped`, `[INFO][llm] enhance: stopped`.

## The app's folders with the system's slashes (written 2026-12-12)

After QA pass 35b (F2.2, I7.4): a folder of the settings written as a relative name
(`controlnets`, `upscalers`, `detectors`, the default `assets/generated`) and the app's
`config.json` and `presets.json` were made absolute with forward slashes, and what
Windows appended came out mixed (`C:/.../controlnets\name`). Every path now gets the
system's separators where it enters the app (`platform::systemPath`): a folder or file
of the settings (`platform::absoluteFrom`) and a path of a command line
(`withAbsolutePaths`), one typed as an absolute path with forward slashes included.
The commands' own correction at each print (`shownPath`, 13 places) is removed, and
the image save no longer turns its path to forward slashes. Ran on Linux: nothing that
can show it (the two forms are the same there). Not built.

1. Windows: a ControlNet import from a command, and a change saved in Settings.
   Expected: `import OK: <id> in C:\...\controlnets\<id>`, the log's `Imported
   ControlNet:` and `Config saved to` lines, with backslashes only.
2. Windows, with the relative folders of the default settings (`controlnets`,
   `upscalers`, `detectors`): a generation with a ControlNet and a pose detector, an
   Upscale, a preset saved and applied, `list controlnets`, `list upscalers`.
   Expected: all as before; no path with a forward slash in the log, the `Image
   saved:` line included.
3. Windows: `generate --out C:/<folder>/a.png --lora-file C:/<folder>/<lora>` (forward
   slashes typed), `list loras --loras-dir C:/<the LoRA folder>`, `delete --in` then
   `delete --undo`, `list presets --json`, a `--preset` that does not exist.
   Expected: every path printed and logged has backslashes only (`Settings:`,
   `From:`, `Written:`, `Deleted:`, `Restored:`, `Output folder:`, the preset file).
4. Windows: an output folder typed in Settings as `C:/<folder>/out`, a generation, a
   Delete and its Undo, a restart. Expected: the images are made and listed there,
   the paths of the log have backslashes, `config.json` keeps the folder as typed.

## A graphics card already in use (written 2026-12-11)

Audit C5. Nothing kept two programs off the card (a command beside the window, a second
window, a game): the run crawled or failed with no hint of why. Now the one who starts
a run decides: the window asks, a command does not start unless it has
`--allow-busy-card`. The limit is 3 GB of the card held by other programs, read while
the app holds no model of its own; the figure is the whole card's (the driver does not
say which program holds it). Ran on Linux: the rule's domain test, the CPU build, which
never looks at the card. Not run: every check below, the CUDA build, Windows.

1. The app alone, a model loaded by a first generation, then a program that takes the
   card started (a second window that generates after its own "Run anyway"), then
   Generate in the first window.
   Expected: no question in the first window (it holds its model: the newcomer is the
   one that is asked). Known limit, not a fault.

## Failures said in the app's words (written 2026-12-11)

Audit R17 and X5. A failure the user is told about now has one shape in the code (its
kind, the user's text, a detail for the log), and four silences are gone: a LoRA whose
file cannot be read, a model that cannot take a LoRA, a preset that was not written,
and the training page without its list of models. Nothing else shown changes, and the
images are the same, byte for byte. In the log a failure's line is the banner's text,
followed by the detail in brackets when there is one ("Generation failed: Out of GPU
memory. ... (ONNX Runtime: out of GPU memory, code N)"). Ran on Linux: the domain and
runtime tests (the LoRA errors on the toy model), golden `verify` exact 6/6 on SD 1.5
and SDXL with their LoRA (CUDA build). Not run: the window, Windows, any of the checks
below on a real model.

1. `models/imported/registry.json` replaced by a file that is not JSON while the window
   is open on the first screen, then **Train a LoRA** and a dataset opened.
   Expected: under the fields, "The list of models could not be read (the log has the
   reason): no model to train on is shown.", and under the model's name "Import an SDXL
   model first." read whole. (QA pass 35b: the message did not show, the page read the
   list's flag nowhere, and the hint was cut at the column's width; fixed on Linux, not
   built.)

### What the completion of R17 added (written 2026-12-11)

The rest of audit R17. Changed for the user: an out-of-memory error during an upscale
or a detail has its own words; an image saved without its generation data is said; the
"Preset not saved" banner waits for the end of a generation. Not changed for the
user: the other failure texts (they are now sorted in the code into the user's doing,
a mistake of the code, and a model that misbehaves), the import's messages when a new
export cannot be moved in. Ran on Linux: the domain and runtime tests, golden `verify`
exact 6/6 on SD 1.5 and SDXL with their LoRA (CUDA build). Not run: the
window, Windows, a real out-of-memory error in an upscale or a detail, an image saved
without its data (no way was found to make one on purpose: check 3 says what to
report if one is seen).

2. An out-of-memory error during an **Upscale** and during a **Detail**, if one can be
   made (another program holding most of the card).
   Expected: "Out of GPU memory during the upscale. Close other programs that use the
   card and try again." / "Out of GPU memory during the detail pass. ...", not a text
   that speaks of hires, and not the runtime's own words. The next generation works.
   To report if it cannot be made: nothing.
3. To report whenever seen: a banner "Saved without its generation data", or a line
   `note: ... was saved without its generation data` on the terminal, with the log's
   "Generation data not written (...)" line.

## LoRAs left out in one place (written 2026-12-11)

Audit Q2. A model that takes no LoRA had its LoRAs left out twice (when the job is
built, and again when it runs); now only when it is built. The window writes what the
builder left out or changed in the log ("Generation: LoRAs not applied: this model
cannot take LoRAs"), where the line was "LoRA entries cleared: ...". Ran on Linux: the
domain tests (the builder's own). Not run: a generation on a model that takes no
LoRA, Windows.

1. Windows: tick a LoRA on a model that takes LoRAs, select a model that takes none
   (the LoRA list is hidden), Generate. Expected: an image without the LoRA, as
   before, and the "Generation: LoRAs not applied" line in the log.
   QA pass 35b made the image and found no such line; the window's log of that run was
   written over by a later command, and the code reads right, so it is not known
   whether the tick was still there (the run before had ended with the list read again
   and a tick removed). For the next pass: read `LoRA (1)` in the list's header before
   the other model is selected, and copy `Image_generator.log` right after the run,
   before any command.

## The list command (written 2026-12-11)

"Before the port" 8, first part: `list WHAT` prints what is installed. Ran on Linux
(CPU build, a scratch app folder): the six lists (2 models and one whose folder is
missing, 4 LoRAs with their words, 7 ControlNets, 3 upscalers with the one in use, 2
detectors, 1 preset), `--json FILE` for each, `list things` (refused with the six
names, exit code 1), `help list`. Not run: Windows, the real app folder, an empty
folder, a model list that cannot be read.

1. Windows: `list models` on a copy of the app folder with no `registry.json`.
   Expected: `models: 0`, `list OK`.

## The settings in one place (written 2026-12-11)

"Before the port" 21: `config.json` is held and written by one object
(`settings::Store`). Two things changed for the user: a write that fails is said in a
banner, and the file can be edited by hand while the app runs. Ran on Linux (CPU build,
Xephyr): `defaultNumSteps` and a model's `numSteps` edited by hand, then Blocks clicked
(the log's "config.json was changed outside the app: read again", the edit still in the
file, the model then selected starts at its 12 steps); the write blocked, then Classic
clicked (the banner "Settings not saved", one error line in the log), a second change
while blocked (no second banner), the block removed and a change (written, the banner
gone); Save in Settings with nothing changed (no write, the lists read again). Not run:
Windows, a read-only folder or a full disk, a second window, the Train screen's and
the import chooser's writes, a file broken by hand while the app runs.

1. Windows: make `config.json` unwritable (a folder named `config.json.tmp` with a file
   in it, beside it), then switch the prompt form. Expected: the banner "Settings not
   saved", once; the form stays switched. Remove the folder, switch again: the banner
   goes and the file has the form.
   After QA pass 35b (the reason in the log was `basic_ios::clear: iostream error`;
   changed on Linux in the one writer of the JSON files, not built): the log's line is
   `Config save error: cannot open for writing C:\...\config.json.tmp: <the system's
   reason>`. The same with `presets.json.tmp` and a preset saved: `Preset save error:
   cannot open for writing ...`.

## Detail's request in one place (written 2026-12-11)

"Before the port" 17: the window's Detail and the `detail` command build their request
from the image's data with one function (`detail::requestFromRecord`). Nothing the user
sees changes in the window; the command says when a model takes no LoRA.
Ran on Linux (CPU build, SD 1.5, an image without a face): the command with
`--boxes-only` and without it takes the image's steps and seed ("settings of the
image"), `--steps 10 --seed 5` win, exit code 2 and "nothing redrawn" with no face, an
image without data is refused with "give --model (or --model-dir) and --prompt"; in
Xephyr, Detail is live on an image of the app and ends as "Nothing to detail / No face
was found in this image", and an image without data greys it with "Detail needs an
image made in the app". Not run: a Detail that redraws a face, an image with a LoRA,
a missing LoRA or model in the window (the domain test has them), a model that takes
no LoRA.

1. Windows: Detail on an image with a small face, made with a LoRA. Expected: the face
   redrawn in the image's style, a new file, as before.
2. Windows: select an image whose model was removed from the list. Expected: the note
   beside Detail, "Detail: the image's model is not installed". (The note of an image
   of another tool was seen in QA pass 35b.)

## The close after an LLM on the card (written 2026-12-12)

The app shuts the LLM library down before it ends (`OrtLlmEnhancer::shutdownLibrary`);
build `e0b9390` crashed at every close with `llama32-onnx` (set up for the card) as
the LLM folder (`qa-report-35c`). Not testable on Linux, whose builds have no LLM.
After each close: `Get-WinEvent` on the Application log, Id 1000, since the close.

1. Windows, window, `llama32-onnx` as the LLM folder from the start: wait for the
   Enhance bar, close with the X. Expected: the log ends with `LLM library: shut
   down`, no Application Error.
2. The same with one SDXL image before the close. Expected: `LLM library: shut down`,
   then `ModelManager: releasing 1 cached model(s) on request.`, no Application Error.
3. The same with an Enhance and its answer before the close, and once with the close
   during the Enhance. Expected: no Application Error.
4. Windows: `enhance --model ID --prompt "a knight, castle" --llm-dir` with the
   `llama32-onnx` folder. Expected: the rewrite, exit code 0, `LLM library: shut down`
   in the log, no Application Error. Not known: whether `e0b9390` crashed here too.
5. Windows, window, a processor LLM (`llama32-abliterated`): one image, an Enhance,
   close. Expected: as before, with the `LLM library: shut down` line.
6. Windows, window, no LLM folder: close. Expected: no `LLM library` line.

## The LLM folder changed with an image model loaded (written 2026-12-12)

A change of the LLM folder gives the image model back before it loads the LLM
(`EnhancerSession::setFolder`), for the rule that the LLM is never kept beside the
image model. Domain tests cover the rule. Not run: Windows.

1. Windows, window: one SDXL image, then another LLM folder saved in Settings.
   Expected: the log has `ModelManager: releasing 1 cached model(s) on request.` before
   the LLM's `ready in`; the next Generate loads its model again (`cache miss`).
2. Windows, window: another LLM folder saved in Settings while a generation runs.
   Expected: `LLM folder changed during a generation: loaded on the next Enhance`, the
   run ends with its image, the bar is there after it and Enhance loads the new folder
   (`modelDir:` in the log) and rewrites the prompt.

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

## Left to the hand

1. The mouse wheel over a long Info column, by hand, at the narrowest and lowest
   window.
   Expected: every row can be reached and none passes over the `INFO` header (pass 17
   saw them cut after STEPS there, without a wheel to try; at a normal width the
   column scrolls, pass 35b).
