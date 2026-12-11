# QA

Things that are built but that nobody has seen working yet: what to do, and what should
happen. An item is removed once it has been checked; what a check finds wrong goes to
`backlog.md`. Planned features are in `roadmap.md`.

This file does not grow with the passes. A pass gets no paragraph here: what it checked
and measured is its report (`qa-report-<n>/report.md` on the share) and the commit that
follows it (`git log --grep "QA pass"`). The paragraphs of passes 23 to 33 are this
file at `e3b5a5d`; the checks pass 34 ran are this file at `11bb38f`.

"Window" means the app's own window, on Linux (`./build-cuda/image_generator`) or on
Windows. "Windows" means it has to be seen there.

## Fixes after QA pass 35's first run (written 2026-12-11)

The pass stopped at F: the deploy had dropped the 10 `config.json` of
`scripts\hf_configs\` (an rsync exclude without its leading slash), and every import
and training failed. The files were copied back the same evening. What the pass found
beside that was fixed on Linux (ctest green); none of it was seen in the binary.

1. Windows: a `generate` that works, then four refused ones (`--region` with a wrong
   rectangle, `--mask` without `--init`, `--extend` without `--init`, a wrong
   `--steps` with `--out`), the SHA-256 of `Image_generator.log` before and after.
   Expected: the same hash; no `Validating model manifest...` line on the console
   before a refusal; in the log of a run that works, the manifest lines once.
2. Windows: `generate --lora-file` with a text file renamed `.safetensors`, then the
   same file put in the LoRA folder, `list loras` and the window's LoRA list.
   Expected: `bad command line: --lora-file <file>: not a safetensors file`, before
   any model is loaded; the file is in no list (`list loras` names it as not listed).
3. Windows: `enhance`, then an `import` that fails (a text file) and one that works.
   Expected: every line of the enhance's log from `=== enhance ===` carries `[llm]`;
   the import's log has `Importing <file>` and each `Phase: ...` with `[import]`, the
   `ERROR` line of the failed one too; a file name with accents reads right there.
4. Windows: `detail` on an image of the app, then with `--steps 10 --seed 5`.
   Expected: `(settings of the image)` ends the first line only.
5. Windows: `delete --in` with a name that is nowhere, typed from another folder.
   Expected: `NOT DELETED: ... (the file is not there)`.
6. Windows: `generate --preset "no such preset"`, and the `Export log:` line of a
   ControlNet import.
   Expected: both paths with backslashes only.
7. Windows, on a copy of nothing but by renaming: `scripts\hf_configs\...\unet\config.json`
   of the SD 1.5 folder renamed, an SD 1.5 import, the name put back.
   Expected: `import FAILED: The app's files are incomplete: <that file> is missing.
   Copy the app's folder again.`, within seconds, and no raw Python error.

## Written after QA passes 28 and 29 (Windows)

1. The row's text when an install fails after its check passed (the network cut
   during the download of the CUDA torch, for instance: the pass has to find a way).
   Expected: `change to CUDA not finished`, then `Package installation failed (see
   python_env_setup.log). The next import finishes it.` whole on the row's two lines
   (pass 28 saw the older text, with the log's full path, cut to `The next ...`).

## Left from QA pass 34 (Windows, build `11bb38f`)

The pass ran the checks of the trainings' list, of the command line as commands and of
what was written after pass 33; these are the ones it did not run.

1. `recolour`, one run with the line of `FEATURES.md` (the prompt of the pass left it
   out).
   Expected: as before the commands, ending with `recolour OK`.
2. With a model that has `numSteps`, `guidanceScale` and `qualityBoosters` under
   `modelConfigs` in `config.json`: `generate --model ID --prompt "a stone house"
   --seed 1 --out a.png`, then the same prompt and seed on that model in the window.
   Expected: the same image. (The pass saw the `Defaults:` line, the values and the
   prompt as typed in `info`; on Linux the image was the golden's.)
3. The training page of a dataset with more trainings than fit.
   Expected: `n more below (the wheel)` and the wheel, by hand, moves the rows (the
   pass never had more than three rows).
4. `train list --dataset DIR` and the training page, for a dataset that has a training
   made before the record (no `run.json`, its `train.log` naming that folder), and with
   a `<name>_epochs\` folder without a log in the LoRA folder.
   Expected: the first under `Trainings of this dataset`, with the images, the length
   and the day of its log and no model; the second under the trainings whose dataset
   is not known. (The pass used a copy of the dataset: every earlier training named
   another folder, and none was without a log.)
5. `train start --check-only` without `--checkpoint`, the model's original file chosen
   once with `Choose...` in the window before it.
   Expected: `Model: ... from` that file. (The pass started from a `config.json`
   without `trainCheckpoints`, so the command asked for `--checkpoint`.)

## The order of the trainings (written 2026-12-10)

Built on Linux, `ctest` only. A training's record keeps its start to the second.

1. Two short trainings started within the same minute (one that fails at once, then
   another), then the training page and `train list`.
   Expected: the one started last is the first of the list; each row still shows its
   start to the minute. The trainings of before are listed as they were.

## A taken name on the command line (written 2026-12-10)

Built on Linux, `ctest` only; the command was not run.

1. `train start --check-only` with a `--name` that has a LoRA and the files of its
   training, without `--replace`, then with it.
   Expected: without, no `WARNING` about the name and one line `CANNOT START: The name
   "..." is taken: --replace replaces the LoRA and removes the files of its training.`
   (pass 34 saw a `WARNING: ... it will be replaced` just above a `nothing is
   replaced`), exit code 1. With it: the `WARNING: A LoRA named ... it will be
   replaced, ...` line and `train OK (checks only, nothing trained)`.

## The log and a refusal (written 2026-12-10)

Seen on Linux: `help`, `generate --help`, `--version` and fifteen refusals left the
log's file byte for byte, each refusal printed once; a `generate` then wrote a new log.

1. On Windows: a `generate`, then `help`, then `generate --prompt a --hands`, then
   `generate --model nosuch --prompt a --out x.png`.
   Expected: after each of the three, `Image_generator.log` is still the log of the
   `generate` (same file, hash); each refusal is on the console once, without the
   `[...][ERROR]` line pass 34 saw above it.

## The failure text and the folders a command prints (written 2026-12-10)

Built on Linux: `ctest`, and `train list` with and without `--no-config` on the Linux
binary (`(not there)` seen). The window was not opened; nothing on Windows.

1. A training that fails at its start in the window (the model's original file renamed
   after the checks, as E6 of pass 34).
   Expected: the reason, then `The script's whole output: ...` as a paragraph of its
   own below it, not on the same line.
2. On Windows: `train list`, then `train list --no-config`.
   Expected: `Settings: C:\...\config.json` and `LoRA folder: ...` with backslashes
   only; with `--no-config`, `LoRA folder: C:\...\loras (not there)` when the app's
   folder has no `loras` folder, then `Trainings: 0`.

## The buttons that ask twice (written 2026-12-10)

Built on Linux, `ctest` only; the window was not opened. Before, only Stop went back by
itself (pass 34 lost two tries to it, the guide did not say it).

1. On the training page: `Delete` clicked once on a training, then nothing for five
   seconds; the same with `Remove its files`, with `Start the training` under a name
   that is taken, and with `Stop` during a training.
   Expected: each button is red with its `Click again ...` text, and is back to its
   plain text within about 4 seconds without a click; nothing was removed, started or
   stopped. Two clicks within that time still do the thing.

## Enhance's log and the CPU of a CUDA run (written 2026-12-10)

The Enhance code is compiled only in the Windows build with `--genai`: on Linux it was
not compiled, the line splitting was run alone.

1. Windows: one Enhance, then `Image_generator.log`.
   Expected: under `chat prompt:` every line of the prompt has its own timestamp and
   starts with `    | `; the same under `raw output:` when the answer has several
   lines, a one-line answer still between `[` and `]`. The Enhance itself as before.
2. Windows: a generation with Task Manager's CPU graph open, the log of the load.
   Expected: the log says `CUDA: the sessions' CPU threads do not spin`; during the
   steps the CPU is far from a core per thread at full load; the seconds per step as
   in pass 34.

## A LoRA given by its path (written 2026-12-10)

On Linux the golden harness's `--lora-file` run gives its golden; the refusals are in
the domain tests only.

1. Windows: `generate` with `--lora-file` given a file that is not there, then a
   checkpoint `.safetensors` (a model's original file), then a LoRA from the LoRA
   folder.
   Expected: the first two stop at once, before any model is loaded, with
   `--lora-file <file>: not found` and `--lora-file <file>: a Checkpoint, not a
   LoRA`, and leave no image; the third makes its image as before.

## An image made by another tool (written 2026-12-10)

On Linux: the domain tests (this app's own text read back, an A1111 text written by
hand from the format), `info` and `--from-image` on a hand-made PNG, Info and Reuse in
the window on it. Never on a real file from another tool.

1. Windows: a PNG downloaded from Civitai that has its generation data (its page shows
   the prompt; a PNG, not a JPEG), copied into the output folder, then selected; Info,
   then Reuse; then `info` on it.
   Expected: Info starts with `MADE BY another tool`, the prompt has no `<lora:...>`
   tag, the LoRAs are LORA rows, the model is the name Civitai's page gives with
   "(as the other tool names it)"; Reuse fills the prompts, steps, CFG and seed, keeps
   the model selected, and the line under the buttons names what it did not take;
   Detail is greyed with "Detail needs an image made in the app". `info` prints the
   same.

## A stop during a model load (written 2026-12-10)

R10 step 3a: the load checks the stop between its sessions and warm-ups, the LoRA merge
between its layers (backlog: "A stop waits for a model load"). Built on Linux (CPU and
CUDA), `ctest` only: no golden and no window run.

1. Windows: a model not loaded yet (the first run after starting the app, or another
   model), `Generate`, then `Cancel` while the box says `Loading model`; once without
   a LoRA, once with one.
   Expected: the run ends within a few seconds of the click (before: up to the whole
   load, about 20 s with a LoRA); no image is written, the image shown before comes
   back, no banner. The log says `Model load stopped before ...` (or `merge stopped`)
   and `=== Pipeline cancelled during the model load ...`. The next `Generate` loads
   the model and makes its image.
2. Windows: on the training page, the sheet of the epochs, `Stop` while its page says
   `loading its file`.
   Expected: it stops within a few seconds (pass 31: 22 s).
3. Windows: close the window during the sheet of the epochs.
   Expected: the app is gone within a few seconds (pass 31: about 8 s).

## A cancel of the long tasks (written 2026-12-10)

R10 step 3b and 4: the Generate screen's job is run by one runner, the training, the
import, the change of the Python packages and the sheet of the epochs by one task class
(their thread and their Cancel, the same code for the four). Built on Linux (CPU),
`ctest` only (it kills real processes): no window run.

1. Windows: Generate, then Cancel during the denoising; then the same with a contact
   sheet, an upscale, a recolour and a detail.
   Expected: the generation and the upscale / detail stop, the image before comes back,
   no banner. A contact sheet or a recolour, which do not stop, may end and show their
   file (and the sheet clears its marks): that is new and intended.
2. Windows: a training, Cancel while it says `Loading` and again while `Training`.
   Expected: `Cancelled.` within a few seconds, the epochs written stay in the run's
   folder, the run's record says stopped; a new training starts after it.
3. Windows: an import, Cancel while it reads the file, and again while it exports.
   Expected: `Cancelled.` within a few seconds, nothing in the model list; the same file
   imported again at once works.
4. Windows: Settings, `Python packages`, a change, Cancel while pip runs.
   Expected: `Cancelled.` within a few seconds; the row says what is installed.
5. Windows: close the window during a training, then during an import.
   Expected: the app is gone within a few seconds, no Python process left (Task Manager).

## One front door for a generation (written 2026-12-10)

R11: `generate` (and each line of a `sequence`) compiles its prompts as the window does
and builds its job with the window's rules (`jobbuilder::build`); what those rules change
of what was asked is run as the window would run it and said as a `warning:` line.
Checked on Linux: the domain tests (the same job from the window's settings and from the
flags), golden `verify` exact 6/6 on SD 1.5 and SDXL at step 3 (not run after step 4,
the card was in use), one Edit with `--hires` and a size on SD 1.5. No window run.

1. Windows: the same prompt with a weight and an empty part, `a stone house,, (snow:1.234)`,
   with the negative `blurry,,`, the same model, seed, steps, CFG and size, once in the
   window and once with `generate`.
   Expected: the same image. `info` on the command line's image gives the prompt as
   typed.
2. Windows: `generate --init <an image> --strength 0.5 --width 768 --height 768 --hires`
   with a prompt and `--out`.
   Expected: two `warning:` lines (`size 768x768 not used: an Edit has the size of its
   source`, `hires pass off: an Edit keeps the size of its source`), the image at the
   size of its source, `generate OK: <file>  (seed N)`.
3. Windows: `generate` with `--width 700 --height 500` on an SD 1.5 model.
   Expected: `warning: size 700x500 run at 704x512: ...`, an image of 704 × 512.
4. Windows: `generate` without `--seed`, then again with the seed `generate OK` gave.
   Expected: the log's `Defaults:` line says `seed N drawn`; the second run gives the same
   image, and `info` on the first shows that seed.
5. Windows: `generate --mask m.png` without `--init`, then `--extend right=256` without
   `--init`.
   Expected: `bad command line: --mask needs --init: ...` and `... --extend needs --init:
   ...`, before any model is loaded, no image.
6. Windows: `generate --from-image <an image made by the app> --out b.png`, nothing else.
   Expected: the same image again (the prompts recorded in the image are given as they
   are; no warning).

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

1. Windows: any generation; open the log.
   Expected: `EP: CUDA`, then `Session EP       : text_encoder=CUDA  unet=CUDA  vae=CUDA
   controlnet=CUDA`; no `cpu_unet` line.
2. Windows: in the window, an SDXL model with a LoRA ticked: generate, change the
   prompt, generate again.
   Expected: the second run's log has `Preparing text_encoder with LoRA...` and
   `Preparing text_encoder_2 with LoRA...` before `Text encoders loaded again`; the
   LoRA's look is in both images; the app's peak memory is no higher than before (about
   9.5 GB on SDXL with a LoRA).
3. Windows: a run with a ControlNet (pose or depth) on SD 1.5 and on SDXL.
   Expected: as before; the log's `Session EP` line says `controlnet=CUDA`.

## The model list (written 2026-12-11)

"Before the port" 3: the model list and the selected model are `models::Selection`; every
change of the selection goes through it and says whether the model's defaults apply.
Checked on Linux (CPU build, Xephyr, three models with their own steps): the first open
on the last session's model with its steps; a model picked by hand gives its steps and
CFG, and 2:3 on SD 1.5 stays Portrait on SDXL (832 x 1216); a preset that switches model
keeps its own steps and CFG; Settings saved keeps the model and those steps; a restart
comes back on the last model; the selected model's folder removed while the app is open
selects the newest of the others, with its steps, and the note names the missing one.
Not run: Reuse of an image of another model, Try it from the Train screen.

1. Windows: Reuse on an image made with another installed model than the one selected.
   Expected: that model is selected, and the steps and CFG are the image's, not the
   model's.
2. Windows: Train screen, "Try it" on a finished training.
   Expected: the training's model is selected with its own steps and CFG, the LoRA
   ticked at 1, the trigger word in the prompt.

## The end of an import (written 2026-12-11)

"Before the port" 7: the importer adds a model to the list itself, before it says Done;
what earlier imports left and a lost list are put right by one function, at the
window's start and before `generate`, `detail`, `sequence`, `train start`. Checked on
Linux: domain tests (an already-exported file registered with its family, a list that
cannot be written fails and the same file again adds it, the start-up repair); a
`generate --model` with `registry.json` deleted rebuilt the list and found the model;
the window started with the list deleted and a `<id>.old` folder put that model back
and listed the four. Not run: a real import with Python (the dialog's Done).

1. Windows: import an SD 1.5 checkpoint that is not in the list.
   Expected: "Import complete: <id>"; the model is in the Generate screen's list without
   closing the dialog; the log has `Registered imported model: <id>`.
2. Windows: import the same file again (a re-import).
   Expected: "(replaced the existing one)"; the model stays in the list, once.

## The import command (written 2026-12-11)

`import FILE`: the window's import without the window. Checked on Linux, on a copy of
the app: a file whose export was already on disk and out of the list gave `import OK`
and the model in `registry.json`, without Python; a file that is not safetensors, a
missing file and a LoRA gave `import FAILED` with the dialog's message (exit 1), the
LoRA refused before any Python. Not run: a real export (the import's Python environment
is not on this box), Ctrl+C during an export.

1. Windows, the window open on the Generate screen: in a terminal,
   `image_generator.exe import <an SD 1.5 checkpoint not in the list>`.
   Expected: the phases, the export's steps and the checks printed; `import OK: <id> in
   <folder>`; the model appears in the window's list within a second or two.
2. Windows: the same with an SDXL checkpoint, Ctrl+C during the export.
   Expected: `import: stopped`, exit code of a stop; importing it again resumes
   (`This model exists` is not said; the export goes on from its last finished part).

## A preset applied (written 2026-12-11)

"Before the port" 10: what a preset gives the panel is `presets::planApply`. New: a
preset whose model is not installed, or whose Pose / Depth detector is not, says so in
the note beside the image's buttons (`Preset: …`); a ControlNet not installed with its
image also gone gives both sentences. Checked on Linux (CPU build, Xephyr, six presets
written in `presets.json`): an SDXL preset saved at 512 x 768, applied on an SD 1.5
model, selected the SDXL model with 832 x 1216 (Portrait), its sampler, schedule, steps
and CFG; a preset of a missing model kept the selected model and said `Preset: Model not
installed: gone_model`; a pose ControlNet with its image put the card on; with a
detector id not installed the card was on with the one installed and the note said
`Pose detector not installed: old_pose`; its image missing turned the card off with
`ControlNet image not found: no_such.png`; a ControlNet not installed and its image
missing gave both sentences (cut with "…" at the panel's edge, as a long Reuse note is).

1. Windows: apply a preset saved with an SDXL model while an SD 1.5 model is selected,
   then one of an SD 1.5 model. Expected: the preset's model, its steps and CFG (not the
   model's), its size on that family (a 2:3 of one family stays 2:3 on the other).
2. Windows: rename the folder of a preset's model (or edit its `modelId` in
   `presets.json`) and apply it. Expected: the selected model stays, and the note says
   `Preset: Model not installed: <id>`; an image must be shown for the note to be seen.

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

## Classic and Blocks (written 2026-12-11)

"Before the port" 12: what a switch of the PROMPT card's form does is
`prompt_blocks::Form`; nothing the user sees was meant to change. Checked on Linux (CPU
build, Xephyr): two blocks typed (Character, Scene), Classic showed them joined with the
focus kept, Blocks again gave them back; a preset saved in Blocks; ", night" typed in
Classic then Blocks put the whole text in Character; that preset applied from Classic
came back in Blocks with its two blocks; a restart opened in Blocks.

1. Windows: the same round trip with a prompt in Blocks that has weights and an accented
   word in two blocks. Expected: Classic shows them joined, Blocks gives back each block
   as typed.

## Four small audit items (written 2026-12-11)

Q3 (dead code), S8 (the model cache is one slot), C3 (files written through a temporary
file) and X2 (a run's values bounded). Ran on Linux: domain tests (the bounds, the
fingerprint written over), and on the CPU build through Xephyr two SD 1.5 generations
(the log: cache miss, then cache hit) and the window closed (the model released).

1. Windows: generate on SD 1.5, then on SDXL, then on SD 1.5 again. Expected: each change
   of model says "evicting 1 cached model(s)" then "cache miss"; a second Generate on
   the same model says "cache hit"; the card's memory goes down between the models.
2. Windows: from a terminal, `generate --from-image` on an image whose parameters text
   says `Steps: 400` (edit a copy's text in a PNG tool, or `--steps 400`). Expected: a
   `warning: steps 400 run at 150: from 1 to 150` line, the run at 150 steps.
3. Windows: import a checkpoint, and switch the Python packages (light / CUDA) once.
   Expected: as before; no `.tmp` file left in the model's folder or the environment's.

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
2. Windows: with the app closed, change the `arch` of one model in
   `models/imported/registry.json` to `flux2`, start the app. Expected: that model is at
   the end of the menu, greyed, "unknown family (flux2)"; a click on it changes nothing;
   it is not in the Train screen's model list; `generate --model <its id>` still runs
   (a command reads the model's own `model.json`). Put `arch` back after.
3. Windows: SDXL with hires on at 1024 x 1024. Expected: the slider ends at 1.50x as
   before; on SD 1.5 at 2.00x.

## The small rules of the controller (written 2026-12-11)

"Before the port" 14: Edit's starting strength, the LoRA found by file name (Try it,
Detail, Reuse), the question "the upscaler may not fit" and the token counts of the
PROMPT and REGIONS cards are headless functions with domain tests. One visible change:
the grey line under the positive field (the prompt as the model gets it) is shown on
SDXL too. Ran on Linux (CPU build, Xephyr): on SDXL with two boosters the line shows
the prompt with them and the count is theirs (13 / 75), a region text gives "23 / 75
tokens with the prompt", Edit on an image opens at strength 0.50. Not run: Try it, the
upscaler question, Detail and Reuse with a LoRA.

1. Windows: an SDXL model with quality boosters in its settings, a prompt typed.
   Expected: the grey "→" line under the positive field shows the prompt with the
   boosters; without boosters it shows the prompt as typed; the cards below do not move
   when the first text is typed, in Classic and in Blocks.
2. Windows: Train screen, "Try it" on a finished training. Expected: as before (the
   model selected, the LoRA ticked at 1, the trigger word in the prompt).
3. Windows: hires on, mode Upscaler, on SDXL with a 12 GB card. Expected: the question
   "The upscaler may not fit on the graphics card" with its three buttons; "Upscaler on
   the processor" runs with the upscale on the CPU, "Use Pixel this time" runs as
   Pixel, Cancel runs nothing.
4. Windows: Detail, then Reuse, on an image made with a LoRA. Expected: Detail runs
   with that LoRA; Reuse ticks it at its strength.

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
3. Windows: Edit an image, paint a mask, then Edit another image. Expected: no mask on
   it, the brush off, no side to extend; back on the first image with Edit: clean too.
4. Windows: Edit an image with a mask, then Reuse on another image, then generate.
   Expected: the Edit is still on its source with its mask, as before.

## The CONTROLNET card in one place (written 2026-12-11)

"Before the port" 16: the card's state (on, the ControlNet of each family, the image,
how it is read, the preview asked for) is one headless object (`controlnet::CardState`).
One visible change: a preset or Reuse selects its ControlNet for its own family only.
Ran on Linux (CPU build, Xephyr, no generation): a start on the SDXL model with a saved
card comes back on it (on, the third SDXL `Type`, the image, strength 0.80, the depth
preview cut to the run's shape); an SD 1.5 preset with the openpose ControlNet selects
it with "Already a control image" and the preview with bars, and back on the SDXL
model the `Type` is the one chosen before (config.json keeps both ids); the method
button gives "Photo: estimate its depth" and its preview; `Type` on the pose ControlNet
gives "Photo: detect the pose" and "No pose found in this image"; the strength slider,
the close button (then "Choose image...") and Use selected work, each saved. Not run:
Reuse with a ControlNet, the file chooser, an unreadable image, a preview during a
generation, a restart with the image deleted (the domain test has it).

1. Windows, an SD 1.5 and an SDXL model, two ControlNets or more for SDXL: on the SDXL
   model choose the second `Type`; on the SD 1.5 model apply a preset (or Reuse an
   image) that uses an SD 1.5 ControlNet; go back to the SDXL model. Expected: the SDXL
   `Type` chosen before, not the first of the list.
2. Windows: a pose ControlNet, a photo, "Photo: detect the pose". Expected: "Detecting
   pose..." in the preview's place, then the skeleton; a photo without anyone: "No pose
   found in this image"; during a generation a new photo's preview waits for its end.
3. Windows: set the card (on, an image, a strength, edge detail), close the app, start
   it. Expected: the card as it was left, on each family its own ControlNet; with the
   image file deleted meanwhile, the card without an image.
4. Windows: Choose image with a file that is not an image. Expected: the note "Control
   image not readable: <file>" beside the image's buttons and the card without an image.

## The thumbnails are kept on disk (written 2026-12-11)

"Before the port" 19: the gallery's thumbnails are small PNG files of the app's data
folder (`%LOCALAPPDATA%\ImageGenerator\thumbs\<16 digits>\`), made once per image.
Ran on Linux (CPU build, Xephyr, a copy of the real output folder: 236 images): the
log's "Thumbnails: 236 in ... ms" was 1656 / 1564 / 1573 ms before the cache, 1873 ms
at the first start with it, 116 / 111 ms at the next two; the gallery looks the same;
236 files, 24 MB; an image removed from the folder has its thumbnail removed at the
next start ("Thumbnails: 1 of images that are gone removed"). Not run: Windows, the
output folder on the share, an image written again under its name, a data folder
that cannot be written.

1. Windows: start the app twice on the real output folder. Expected: the gallery the
   same as before; in the log "Thumbnails: N in X ms", X much smaller at the second
   start; the `thumbs` folder under `%LOCALAPPDATA%\ImageGenerator`.
2. Windows: generate an image, Delete another, restart. Expected: the new image has
   its thumbnail at once; after the restart the log says one thumbnail was removed.
3. Windows: remove the `thumbs` folder with the app closed, start. Expected: the
   gallery as before, the folder made again.
4. Windows: an image from outside with a transparent background in the output folder.
   Expected: its thumbnail as before the cache.

## The log says who wrote a line (written 2026-12-11)

Audit Q9. The time of a log line has its milliseconds, the log's second line names
the build (what `--version` prints), and a line written by a job carries the job's
name after the level: `[INFO][job 3]` for the window's third job of the session,
`[import]`, `[train]`, `[python]`, `[sheet]`, `[llm]`. The window's own lines are as
before, but for the milliseconds. Ran on Linux: the domain tests, a generation in the
window (the build line, `[job 1]` on the generation's lines), `list models` (the
build line in a command's log). Not run: Windows, an import, a training, the LLM.

1. Windows: start the window, open `Image_generator.log`. Expected: the second line
   is `image_generator <commit> (<date>), Windows, CUDA build, ONNX Runtime ...`, with
   the commit of the deployed build, readable in Notepad (no odd characters).
2. Windows: two generations, then an Upscale. Expected: their lines carry `[job 1]`,
   `[job 2]`, `[job 3]`; the lines of the window between them carry no name.
3. Windows: an import, a short training and an Enhance. Expected: `[import]`,
   `[train]` and `[llm]` on their lines.

## A LoRA merged one tensor at a time (written 2026-12-11)

Audit F1 and L1. A model loaded with a LoRA read the whole file of base weights of each
component into memory (about 9 GB for an SDXL UNet) and each LoRA file whole once per
component; now each weight a LoRA changes is read, changed and narrowed in turn, and a
component reads only its own part of the LoRA. The image is the same, byte for byte.
In the log, "LoraInjector: base weights from unet_weights.safetensors (743 tensor(s)
listed)" replaces "loading base weights from ..." / "loaded N base weight tensor(s)",
and the "N of M ... layer(s) patched from ..." lines come after the merge of the
component. Ran on Linux: the domain tests, golden `verify` exact 6/6 on SD 1.5 and
SDXL with their LoRA (CUDA build); the SDXL UNet's merge took 16 s, and the peak of
the app's memory in the SDXL run was 9.1 GB (9.47 GB before: on Linux the peak is the
building of the UNet session, not the merge). Not run: Windows, two LoRAs at once, a
LoCon.

1. Windows: an SDXL model, one LoRA ticked, Generate from a fresh start. Expected: an
   image with the LoRA, as before. To report: the peak of private bytes and of the
   working set, and the time of the load (the pass-25 figures were 19.4 GB of private
   bytes, 9.3 GB of working set, 123 s for the run, 61 s of it loading the UNet).
2. Windows: the same with two LoRAs ticked, then a LoCon (`Warrior_Couture.safetensors`
   on SD 1.5). Expected: the images as before this change (the same seed and settings
   give the same image as the deployed build's).
3. Windows: Cancel clicked while "LoraInjector: applying" is the log's last line.
   Expected: "merge stopped" within a second or two, and the next Generate works.

## A graphics card already in use (written 2026-12-11)

Audit C5. Nothing kept two programs off the card (a command beside the window, a second
window, a game): the run crawled or failed with no hint of why. Now the one who starts
a run decides: the window asks, a command does not start unless it has
`--allow-busy-card`. The limit is 3 GB of the card held by other programs, read while
the app holds no model of its own; the figure is the whole card's (the driver does not
say which program holds it). Ran on Linux: the rule's domain test, the CPU build, which
never looks at the card. Not run: every check below, the CUDA build, Windows.

1. First, the figure of an ordinary session: with the app closed and the programs
   usually open (browser, editor), `image_generator gpu-info`.
   Expected: well under 3 GB used. To report with the figure if it is 2.5 GB or more:
   the question would then come at most first runs, and the limit is to raise.
2. The window open with an SDXL model loaded (one generation made), then in a
   terminal: `generate --model ID --prompt "a stone house" --out a.png`.
   Expected: no load; `generate not started: The graphics card is already in use. N of
   12.0 GB are taken by other programs. Another Image Generator is running. This run
   may be slow or fail. --allow-busy-card runs it anyway.`, exit code 3, no image; the
   same line as an `ERROR` in the command's own log (`Image_generator.<pid>.log`). The
   same for `upscale`, `detail` and a `sequence`. With `--allow-busy-card`: a
   `warning:` line with the same text, and the run starts (it may be slow or fail:
   either is right).
3. `detail --in a.png --boxes a_boxes.png --boxes-only` in the same state.
   Expected: it runs without the refusal (the detector runs on the processor).
4. A `generate` of several minutes started in a terminal (SDXL, a batch), then the
   window opened and Generate clicked while the command runs.
   Expected: the question "The graphics card is already in use" with the figures and
   "Another Image Generator is running.", and two buttons. **Cancel** and Escape start
   nothing (no progress box, no log line of a generation). **Run anyway** starts the
   run; when hires mode "Upscaler" would also ask its question, that one comes second.
   The same question at Upscale and at Detail.
5. The app alone on a free card, the LLM loaded (the Enhance bar offered), Generate
   clicked.
   Expected: NO question, and the run starts as before. The app unloads the LLM before
   it reads the card; to report, with the log's line "Graphics card in use before the
   run: ...", if the question appears here: the reading would then lag behind the
   unload.
6. The app alone, a model loaded by a first generation, then a program that takes the
   card started (a second window that generates after its own "Run anyway"), then
   Generate in the first window.
   Expected: no question in the first window (it holds its model: the newcomer is the
   one that is asked). Known limit, not a fault.
7. `train start ... --check-only` while the window holds an SDXL model.
   Expected: the `WARNING:` line about the card as before, then `CANNOT START: The
   graphics card is in use: --allow-busy-card starts the training anyway.` and `train
   FAILED: the checks do not pass`; with `--allow-busy-card`, `train OK (checks only,
   nothing trained)` when nothing else blocks.
8. The golden harness on a free card (`verify` on one model).
   Expected: as before, no refusal. It does not pass the flag on purpose: a golden run
   on a busy card stops with the message.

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

1. A LoRA ticked in the window, then its file renamed in the LoRA folder with the
   window open and Generate clicked before the list is read again (within a second),
   or: `generate --lora-file FILE` in a `sequence` whose second line names a file
   removed after the first line started.
   Expected: "Generation failed", "Could not read the LoRA file: <path>", at once,
   before "Loading model..."; no image written; the next generation without the LoRA
   works.
2. A file that is not a LoRA given by its path: a text file renamed
   `x.safetensors`, `generate --model ID --lora-file x.safetensors --prompt "a stone
   house" --out a.png`.
   Expected: the command stops before anything is loaded, with the reason the list
   gives, as before this change. To report if it reaches the load instead: the text
   should then be "The LoRA file x.safetensors could not be read."
3. A copy of an imported SD 1.5 model's folder with `unet_weights.safetensors` renamed,
   run with `generate --model-dir COPY --lora NAME --prompt "a stone house" --out
   a.png`, then the same without `--lora`.
   Expected: with the LoRA, "generate failed: This model cannot take a LoRA: its
   weights file unet_weights.safetensors is missing or cannot be read. Import the model
   again." and no image; without it, an image. (Before: the image without the LoRA, as
   a success.)
4. `presets.json` made read-only in the app's folder (or its folder, if the file alone
   does not stop the write on Windows), then **Save** of a new preset in the window.
   Expected: a banner "Preset not saved" saying that `presets.json` could not be
   written; the preset is in the menu and can be applied; after a restart it is gone.
   To report: whether the banner shows when the preset is saved while a generation
   runs (it is expected to be lost then, and that is to be put right).
5. `models/imported/registry.json` replaced by a file that is not JSON while the window
   is open on the first screen, then **Train a LoRA** and a dataset opened.
   Expected: under the fields, "The list of models could not be read (the log has the
   reason): no model to train on is shown." To report: what the Generate screen's model
   menu shows in the same state.
6. A wrong command line: `generate --steps abc`, `generate --region 0,0,2,1:a
   --prompt x --model ID --out a.png`, `upscale` without its file.
   Expected: as before, "bad command line: ..." with the help's hint, exit code 1,
   nothing loaded.
7. An out-of-memory error made on purpose (SDXL, hires at a scale the card cannot
   hold), in the window and with `generate`.
   Expected: the banner and the terminal as before ("Out of GPU memory. If hires fix
   is on, ..."), the model given back, the next run works. To report: the log's two
   lines for it ("ONNX Runtime failure during inference (...)" and "Generation failed:
   ..."), whole.

### What the completion of R17 added (written 2026-12-11)

The rest of audit R17. Changed for the user: an out-of-memory error during an upscale
or a detail has its own words; an image saved without its generation data is said; the
"Preset not saved" banner waits for the end of a generation. Not changed for the
user: the other failure texts (they are now sorted in the code into the user's doing,
a mistake of the code, and a model that misbehaves), the import's messages when a new
export cannot be moved in. Ran on Linux: the domain and runtime tests, golden `verify`
exact 6/6 on SD 1.5 and SDXL with their LoRA (CUDA build). Not run: the
window, Windows, a real out-of-memory error in an upscale or a detail, an image saved
without its data (no way was found to make one on purpose: checks 9 and 10 say what
to report if one is seen).

8. Check 4 again, saving the preset while a generation runs.
   Expected: no banner during the run; when the image is done, the banner "Preset not
   saved". If the generation itself fails, its banner first; the preset's once that
   one is gone (another image selected).
9. An out-of-memory error during an **Upscale** and during a **Detail**, if one can be
   made (another program holding most of the card).
   Expected: "Out of GPU memory during the upscale. Close other programs that use the
   card and try again." / "Out of GPU memory during the detail pass. ...", not a text
   that speaks of hires, and not the runtime's own words. The next generation works.
   To report if it cannot be made: nothing.
10. To report whenever seen: a banner "Saved without its generation data", or a line
    `note: ... was saved without its generation data` on the terminal, with the log's
    "Generation data not written (...)" line.
11. A LoRA, an Edit with a mask, a ControlNet with a pose read from a photo, an
    upscale, a detail, a recolour and a re-import of a model: one of each.
    Expected: as before. (Their code was touched: the LoRA file reader, the end of an
    import, the refusals of each.)

## An import without the network (written 2026-12-11)

The descriptions of SD 1.5, SDXL and the ControlNets come with the app
(`scripts/hf_configs/`); an import no longer fetches them from huggingface.co.

1. Windows: rename the Hugging Face cache (`C:\Users\NAME\.cache\huggingface`) so
   that it is empty, cut the network (or set `HF_HUB_OFFLINE=1` before starting the
   app), then import an SD 1.5 checkpoint, an SDXL checkpoint and a ControlNet file
   (the Python environment already set up). Expected: each import ends as before, the
   log has "Base model config: ... (shipped with the app)" for each and no "fetching it
   online" line, and the cache folder is not made again.
2. Windows: one image from each of the two models imported that way, same seed and
   settings as an image of the same model imported before. Expected: the same image.
3. Windows, network cut: a LoRA training started on an SDXL model. Expected: it loads
   its model and starts (the same log line).

## The export scripts around one frame (written 2026-12-11)

Audit R16. The SD 1.5 and the SDXL exports share one frame (`scripts/export_family.py`)
and each family lists its steps; nothing an import writes was meant to change. Ran on
Linux: a test that records what each export asks of every step, the same before and
after for both families, and a real import of `perfectdeliberate_v5SD15` with the
scripts of before and with the new ones: the 16 files have the same bytes. An SDXL
import does not fit on the Linux box: the checks below are its only real run.

1. Windows, BEFORE the deploy: copy the folder of an imported SDXL model
   (`models\imported\<id>`) aside, and make one image with it from a command with a
   fixed seed (`generate --model ID --prompt "a stone house" --seed 7 --no-config
   --out before.png`).
2. After the deploy: import the same checkpoint again from the window (the same id
   comes back), with the progress dialog watched.
   Expected: the five steps named and counted as before (`1/5  Text encoder (CLIP-L)`
   ... `5/5  VAE encoder`), the bar and the remaining time moving, about four minutes,
   "Import complete".
3. The same command as in check 1, to `after.png`.
   Expected: the same image, byte for byte (`certutil -hashfile` on both). This is the
   check that decides.
4. The files of the new folder against the copy of check 1 (`certutil -hashfile` on
   each `.onnx`, `.onnx.data`, `_weights.safetensors` and `model.json`).
   Expected: the same hashes, as on Linux. To report, not a fault by itself, if a
   graph file differs while check 3 passes: it would mean the Windows export is not
   reproducible file for file, which nobody has measured.
5. The same three steps on an SD 1.5 model (four steps, about a minute and a half),
   and one ControlNet file imported (its one step, then "Import complete").
6. A LoRA ticked on the re-imported SDXL model, one generation.
   Expected: it applies as before (the weights file of the UNet and of both text
   encoders is written by the same step).

## The Python packages held to one set (written 2026-12-11)

Audit I7. `scripts/constraints_import.txt` holds the packages the pins file does not
name (numpy, huggingface_hub, tokenizers, protobuf, Pillow and about fifty others) and
pip itself to the versions of the Windows environment of 2026-12-11. Ran on Linux: the
pip commands' tests and a dry run, which resolves to those versions. No environment
was made with it. An environment that is already set up is not touched by this change.

1. Windows, app closed: rename `%LOCALAPPDATA%\ImageGenerator\python_env` aside (keep
   it, to put back if this fails), then import an SD 1.5 checkpoint.
   Expected: the environment is made again and the import ends as before. In
   `python_env_setup.log`: "Setting pip to its pinned version...", the install command
   with `-c ...constraints_import.txt`, no pip error about a conflict.
2. `python_env\Scripts\python -m pip list` in the new environment against the same in
   the folder renamed aside.
   Expected: the same versions in both (the old one is in the CUDA state: torch
   `+cu132` and `onnxruntime-gpu` there, torch and `onnxruntime` in the new light one).
3. `python-env cuda` on the new environment.
   Expected: the swap passes its check and installs; `onnxruntime-gpu` installed with
   the constraints, torch from its own index without them.
4. One image from the model of check 1 against the same model imported before, same
   seed and settings (`--no-config`).
   Expected: the same image.

## The sessions of a model, each with its names (written 2026-12-11)

The end of the pipeline tidy: the text encoders, the UNet and the VAE decoder are each
one value with their names and input types, the run options of a stop can be reset by
the model cache only, a LoRA injector is made in one place. No behaviour was meant to
change. Ran on Linux: the CPU build and the runtime tests on the toy model (a run, a
stop, an Edit, the hires pass, a LoRA). Not run: the CUDA build, the goldens.

1. Linux CUDA build: the golden `verify` on both models and `cancel-restore`.
   Expected: every image identical; the run after a cancel gives its golden.
2. Windows: one SD 1.5 and one SDXL image, one with a LoRA, one with a ControlNet, a
   Cancel in the middle of a run followed by a new run.
   Expected: as before; the run after the Cancel is not stopped at its first step.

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

## One reader of the scripts' lines (written 2026-12-11)

Audit I6. The `PROGRESS:`, `VERIFY:` and `ERROR:` lines of the Python scripts are read
by one function, for the import, the training and the Python setup; nothing shown
changed. Ran on Linux: the domain tests, which run the importer and the trainer on
stand-in scripts (the phases, the checks of the model, an `ERROR:` line as the status).
Not run: a real import or training, Windows.

1. Windows: an import and a short training (`--length 10`), the ones of "The
   training's original file and Python's accents", check 4. Expected: the phases
   follow each other as before (Analyzing, Exporting with its bar, Validating,
   Verifying; Loading, Encoding, Training with its steps), and the checks of the
   model are listed at the end of the import.
2. Windows: an import of a file that fails in the script (a `.safetensors` that is not
   a model the script knows). Expected: the script's own message in the status line,
   not "exit 1" alone.

## The command line's file split (written 2026-12-11)

Audit R15. `GoldenRun.cpp` is now the dispatch (`CommandLineMain.cpp`) and five files
of commands; code was moved, nothing a command takes or prints changed. Ran on Linux
(CPU build, a scratch app folder, SD 1.5): `--version`, `help`, `gpu-info`,
`list models`, an unknown command and an unknown flag (refused), `generate` twice,
`info`, `sheet`, `canny`, `detect` (pose and depth), `recolour`, `detail --boxes-only`,
`upscale --scale 2`, `sequence` typed from another folder with a relative `--out` on
its line (the image where the command was typed), `python-env` with a wrong word
(refused), Ctrl+C during a generation ("stopping", "stopped", exit code 130, no
image). Not run: Windows (the new files are not compiled there yet), CUDA, the golden
harness, `detail` with a redraw, `generate --then-upscale`, the cancel-restore run,
Ctrl+C during an upscale, a sequence, a training or an import.

1. Windows: `--version`, `help`, then one command of each file: `generate`, `sequence`
   with one line, `detail`, `detect`, `upscale`, `info`, `gpu-info`. Expected: each as
   before.
2. Windows: Ctrl+C during `generate`, during `upscale` and during `train start
   --length 10`. Expected: each stops as before ("stopped", exit code 130).

## ONNX Runtime's failures named in one place (written 2026-12-11)

Audit G2. An out-of-memory error, a cancel, a static VAE encoder and "the GPU
libraries could not start" are recognised by one function, with a domain test of the
wordings as the runtime's sources write them. What the user reads is the same as
before; the log has one line per failure, "ONNX Runtime failure during inference
(kind, code N): <the runtime's text>". Ran on Linux: the domain test, the CPU build.
Not run: any real failure on a card (the wordings of the test were not taken from a
log), a cancel during a step, the goldens.

1. Windows, SDXL: a run that does not fit the card (hires at a scale past the card).
   Expected: "Out of GPU memory. ..." in the banner as before, the log line above with
   "out of GPU memory" and a code, then "the loaded model is released"; the next plain
   run works. Send the log line: its text goes into the test.
2. Windows: Cancel in the middle of a step. Expected: the run stops as before, no
   error banner, no "failure during inference" line in the log.

## The training's original file and Python's accents (written 2026-12-11)

Audit X3 and X4. The checks before a training read the header of the model's original
file and refuse one that is not a `.safetensors` model, or is of another family than
the model. Every process the app starts (the import, the training, the Python setup)
has `PYTHONUTF8=1`, so a Python's lines come back in UTF-8 on Windows. Ran on Linux:
the domain tests (each kind of file by a header written by hand, a pickle, the
variable in a child and in its child). Not run: Windows, a real checkpoint, a real
`.ckpt`, an import or a training after the change.

1. Windows: on the Train screen, **Choose...** a LoRA file as the model's original
   file. Expected: a "Cannot start" line "The model's original file is a LoRA, not a
   model: ...", and the training does not start. The same with an SD 1.5 checkpoint
   ("of another family (SD 1.5, the model is SDXL)") and with any other file ("not a
   .safetensors file").
2. Windows: `train start --check-only` with `--checkpoint` on the model's real
   original file. Expected: no `CANNOT START` line about the file, as before.
3. Windows: copy a checkpoint to a folder and a name with accents (`modèles\été.safetensors`)
   and import it. Expected: the status lines and `Image_generator.log` show the name
   with its accents, not `Ã©` or `?`; the import ends as with a plain name.
4. Windows: a short training (`--length 10`) and an import of a plain-named checkpoint.
   Expected: both end as before (the Python setup, pip and the checks run with the
   variable set).

## generate --preset (written 2026-12-11)

"Before the port" 8, third part: `generate --preset NAME` starts from a preset of
the window, through the window's own rule (`presets::planApply`). Ran on Linux (CPU
build, a scratch app folder): a preset with an SD 1.5 model and a pose ControlNet,
with `--prompt`, `--steps 2` and `--seed 1` (the preset's model found by its id, its
sampler, size and ControlNet in the image's data, 30 s); a name that is not there (the
names listed); `--preset` with `--from-image` (refused). The domain test compares the
job with the one the same values give flag by flag. Not run: Windows, the real
presets, a preset in Blocks, one with regions on a real model, one on a model of the
other family, a preset whose model is gone.

1. Windows: save a preset in the window (a prompt, 30 steps, a size that is not the
   default), then `generate --preset "<its name>" --seed 5 --out a.png`, and generate
   in the window with the preset applied and the seed 5. Expected: the same image;
   `info a.png` shows the preset's values.
2. Windows: the same with `--steps 10 --prompt "a cat"`. Expected: 10 steps and the
   cat, the rest from the preset (its negative prompt too).
3. Windows: a preset saved with the CONTROLNET card on, then its control image moved
   away, `generate --preset`. Expected: a `warning:` line that names the image, the
   run goes on without a ControlNet.
4. Windows: `generate --preset` with a name two presets have. Expected: refused, with
   the two ids; with one of the ids it runs.

## The delete command (written 2026-12-11)

"Before the port" 8, second part: `delete --in FILE...` moves images to the output
folder's trash and `delete --undo` brings the last one back, through the window's own
functions. Ran on Linux (CPU build, a scratch app folder): four files at once (two of
the output folder deleted and in `trash/`, one from another folder and one that is
not there refused, exit code 1, the outside file untouched), `--undo` three times (the
two images back in their order, then "nothing to restore", exit code 1), a file named
from inside the output folder by its name alone, the lines of `deletions.jsonl`, the
two refused command lines. Not run: Windows, the output folder on the share, an image
deleted here and Undo in the window (and the other way), `--output-dir`.

1. Windows: `delete --in` with two images of the output folder while the window is
   open on the Generate screen. Expected: both leave the gallery within a second or
   two and are in `trash\`; `delete OK: 2 images in the trash`.
2. Windows: `delete --undo` twice. Expected: both back in the gallery at their place.
3. Windows: Delete an image in the window, then `delete --undo`. Expected: it is back.
4. Windows: `delete --in` with a file outside the output folder. Expected: `NOT
   DELETED: ... (not an image of the output folder)`, exit code 1, the file untouched.

## The list command (written 2026-12-11)

"Before the port" 8, first part: `list WHAT` prints what is installed. Ran on Linux
(CPU build, a scratch app folder): the six lists (2 models and one whose folder is
missing, 4 LoRAs with their words, 7 ControlNets, 3 upscalers with the one in use, 2
detectors, 1 preset), `--json FILE` for each, `list things` (refused with the six
names, exit code 1), `help list`. Not run: Windows, the real app folder, an empty
folder, a model list that cannot be read.

1. Windows: `image_generator.exe list models`, then `generate --model` with an id it
   printed. Expected: every model of the window's list, each with its id first; the
   generation runs.
2. Windows: `list loras`, `list controlnets`, `list upscalers`, `list detectors`.
   Expected: what the window's lists show; the upscaler chosen in the window has
   `inUse: yes`; a LoRA trained in the app has its trigger word and `wordsExact: yes`.
3. Windows: `list presets --json p.json` from another folder than the app's. Expected:
   the presets of the window's menu; `p.json` is written in the folder the command was
   typed in and holds each preset's prompt; `presets.json` is untouched (its date).
4. Windows: `list models` on a copy of the app folder with no `registry.json`.
   Expected: `models: 0`, `list OK`.

## The LoRA ticks in one place (written 2026-12-11)

The LoRA list, its ticks and its strengths are one object (`lora_catalog::Picks`);
nothing the user sees should have changed. Ran on Linux (CPU build, Xephyr, no
generation): a LoRA ticked and 0.8 typed in its strength ("LoRA (1)"); an SDXL model
selected (its one LoRA listed, "LoRA (0)") and the SD 1.5 one again (the tick and 0.8
back); a LoRA file put in the folder (listed, the tick and 0.8 kept); Reuse on an
image whose data names another LoRA at 0.65 (that one ticked at 0.65, the first one
unticked with its 0.8 still in the field). Not run: a generation with a LoRA, "Try
it", the words of a LoRA and the copy of one, a strength being typed while the folder
changes, Windows.

1. Windows: tick two LoRAs, type 0.6 in one strength, generate. Expected: the image's
   Info names both, one at 0.6; the same as before this change for the same seed.
2. Windows: tick a LoRA of each family (select a model of the other family to see
   its LoRAs). Expected: the button counts only the selected model's; a generation
   takes only those; each tick comes back with its family.
3. Windows: Reuse on an image made with a LoRA at a strength other than 1. Expected:
   that LoRA ticked at that strength, the other ticks of the family gone.
4. Windows: empty a strength field, then type ".", then "5", and generate. Expected:
   no error while typing; the field shows ".5" and the image's Info names that LoRA
   at 0.5.
5. Windows: "words" on a LoRA that has some, a click on a word, paste in the prompt.
   Expected: the word, as before.

## The lists from folders in one place (written 2026-12-11)

"Before the port" 20: the LoRAs, the upscalers, the ControlNets and the detectors are
read by one watcher (`catalogs::Watcher`), each when its own folder changes. Two
things changed for the user: an upscaler or a detector put in its folder shows within
a second or two, and a LoRA file added no longer closes the upscaler menu or puts the
upscale factor back. Ran on Linux (CPU build, Xephyr): a LoRA ticked and the upscaler
menu open, a second LoRA put in the folder (the tick kept, the menu still open, no
"Upscaler" / "ControlNet" / "Detectors" line in the log); an upscaler put in its
folder (one "Upscaler: ... 4 in upscalers" line, nothing else read); Save in Settings
(the model list, the upscalers, the ControlNets and the detectors read again). Not
run: Windows, the folders on the share, a detector added, a ControlNet imported from
the window, a LoRA trained in the app, "Try it", a folder changed in `config.json` by
hand.

1. Windows: with the Generate screen open, copy an upscaler (`.onnx` and its `.json`)
   into the upscaler folder. Expected: it is in the `v` list within a second or two;
   one "Upscaler:" line in the log; removed again, it leaves the list.
2. Windows: tick a LoRA, set its strength, set the upscale factor to x2, then copy
   another LoRA file into the LoRA folder. Expected: the new LoRA is listed, the tick
   and the strength are kept, the factor is still x2.
3. Windows: import a ControlNet from the window. Expected: it is in the CONTROLNET
   card's Type list when the import ends, as before.
4. Windows: on the Train screen, "Try it" on a LoRA trained earlier. Expected: the
   model selected, the LoRA ticked at 1.0, the trigger word first in the prompt, as
   before.
5. Windows: Settings, another LoRA folder, Save. Expected: the list is that folder's;
   back to the first one, the list is the first's (the ticks of files that are in
   both are kept).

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

1. Windows: with the app open on the Generate screen, add to `config.json` by hand a
   `numSteps` for a model that is not selected (`modelConfigs`), save the file, then
   select that model. Expected: the edit is still in the file, the log says the file
   was read again; the model starts at that number of steps when selected a second
   time at the latest.
2. Windows: make `config.json` unwritable (a folder named `config.json.tmp` with a file
   in it, beside it), then switch the prompt form. Expected: the banner "Settings not
   saved", once; the form stays switched. Remove the folder, switch again: the banner
   goes and the file has the form.
3. Windows: open a dataset on the Train screen and choose a file in the import dialog.
   Expected: `trainDatasets` and `importDir` in `config.json`, as before.
4. Windows: Settings, another output folder, Save. Expected: the gallery shows that
   folder; Save with nothing changed leaves the file's date as it is.
5. Windows: break `config.json` by hand (cut its last line) with the app open, then
   select another model. Expected: `config.json.corrupt` holds the broken file,
   `config.json` is whole with the settings in use, an error line in the log.

## Delete goes to a trash (written 2026-12-11)

"Before the port" 18: Delete moves the image to the output folder's `trash` and adds a
line to `trash\deletions.jsonl`; Undo brings the last one back; what was deleted more
than 30 days ago is removed when the app starts.
Ran on Linux (CPU build, Xephyr): Delete moves the image to `trash`, the neighbour is
selected, "Undo  Deleted <file>" shows, the record has a "deleted" line with the
image's data; Undo brings it back first in the gallery and selected, with a "restored"
line; deleted again then another image selected, the Undo is gone and the image stays
in the trash; with that deletion's time set 40 days back in the record, the next start
removes the file ("Trash: 1 image(s) deleted more than 30 days ago removed") and keeps
`deletions.jsonl`. Not run: the output folder on the share, Delete of an Edit's source,
Delete of the only image (no Undo is shown then: the buttons need an image).

1. Windows: Delete an image. Expected: gone from the gallery, the neighbour selected,
   "Undo  Deleted <file>" beside the buttons, the file in `<output folder>\trash`, one
   line in `trash\deletions.jsonl` with its steps, seed and prompt.
2. Windows: Undo. Expected: the image back at its place in the gallery and selected,
   the trash without it, a "restored" line.
3. Windows: Delete two images, select another image (the Undo goes), restart the app.
   Expected: both still in the trash; nothing removed (the log has no "Trash:" line).
4. Windows, the output folder on the share: Delete then Undo. Expected: as 1 and 2, at
   once (a rename, not a copy).
5. Windows: Edit an image, Delete it. Expected: the Edit is left, as before; Undo brings
   the image back, not the Edit.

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
2. Windows: select in turn an image of another tool, an image whose model was removed
   from the list, an image of the app. Expected: the note beside Detail ("Detail needs
   an image made in the app", "Detail: the image's model is not installed"), then the
   button live.
3. Windows: move the image's LoRA out of the LoRA folder, Detail. Expected: the banner
   "This image was made with the LoRA <file>, which is not in the LoRA folder...", no
   run.
4. Windows: `detail --in image.png --out detailed.png` on an image with data, and the
   same with `--steps 10 --seed 5`. Expected: the image's own settings in the first
   (the log's `steps=` and `seed=`), the flags' in the second.

## The enhance command (written 2026-12-11)

The last action of the window that had no command. It gives the model the request the
bar gives it (`llm::requestFor`: the instruction, else the model's hint) and applies the
answer as the window does (`llm::applyEnhancement`). The Linux builds have no language
model: the domain test of the request and the refusals of a bad command line ran there,
and `enhance failed: this build has no language model`. NOTHING below has run: it needs
the build with `--genai`, the LLM folder set in Settings with Enhance on, and a free
card (the window closed, or `--allow-busy-card`).

1. `enhance --model ID --prompt "a knight, castle" --instruction "make it cinematic"`.
   Expected: `Settings: ...`, then `positive: ...` (a rewrite of the prompt, one line),
   `negative: ...` (a few words), `enhance OK`, exit code 0, in a few seconds after
   the load. The log has `=== enhance ===`, the model, the folder and the instruction.
2. The same with `--negative "blurry"`. Expected: `negative:` holds `blurry` and the
   answer's negatives after it, none twice.
3. Without `--instruction`, for a model that has a hint in Settings, then for one that
   has none. Expected: the log's `instruction="..."` is the hint, marked `(the model's
   hint)`, then empty; both end with `enhance OK`.
4. The same prompt and instruction typed in the window's bar on the same model, with
   the negative field as in check 2.
   Expected: texts of the same kind (the model draws at random: not the same words).
   To report: a difference of shape, such as a negative kept by one and left out by the
   other.
5. `--json out.json`. Expected: `Written: ...out.json`; the file has `model`,
   `instruction`, `positive`, `negative`, `leftOut` (a list, often empty), and the two
   texts are those printed.
6. `--llm-dir` with a folder that holds no model. Expected: `enhance failed: the
   language model could not be loaded from ... (the log says why)`, exit code 1.
7. With Enhance off in Settings and no `--llm-dir`. Expected: `bad command line:
   enhance: the settings have no language model (Settings, LLM folder); --llm-dir DIR
   names its folder`, nothing loaded.
8. Ctrl+C during the answer. Expected: `enhance: stopped`, exit code 130, within a
   second or two, no text printed.
9. With the window open and an SDXL model loaded. Expected: `enhance not started: The
   graphics card is already in use. ...`, exit code 3; with `--allow-busy-card` it runs
   (it may take much longer: the two do not fit together).
10. `enhance --model nope --prompt "x"`. Expected: `bad command line: --model: no model
    with the id nope (the ids: ...)`.

## The LLM's life in one place (written 2026-12-11)

"Before the port" 13: the enhancer's model (its load, its parking before a run, the
reload by an Enhance, the Enhance that runs) is `llm::EnhancerSession`; nothing the user
sees was meant to change. The Linux builds have no LLM: only the domain test with a
stand-in model ran (every transition, five runs in a row), and on the CPU build through
Xephyr a generation with the bar hidden. Each check below needs the build with `--genai`
and an LLM folder set in Settings.

1. Windows: Generate on SDXL, then Enhance. Expected: the log says "LLM unloaded for the
   generation", then the Enhance loads the LLM again (the bar shows it loading) and
   rewrites the prompt; it takes a few seconds, not 11-32 s.
2. Windows: Enhance, and Generate while it runs. Expected: "Enhancement stopped: a
   generation was started" in the log, the prompt not changed by its answer, the image
   made with the prompt as it was.
3. Windows: in Settings, change the LLM folder to another one and save, then at once
   back to the first and save, while it loads. Expected: "LLM load dropped: the folder
   changed while it was loading", then the bar offered with the first folder's model.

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
3. A click on `LoRA (n)` while the model menu is open: the open menu lies over the
   button, so the click picks a model (pass 34).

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
