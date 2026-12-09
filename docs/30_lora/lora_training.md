# LoRA training (`scripts/train_lora.py`)

A LoRA trained on a folder of images, for an SDXL checkpoint. A script, run by hand, from the command line
(`--headless-train`) or from the window: the headless parts that start it (the
dataset's rules, the checks before a training and the runner `LoraTrainer`, in
`src/train/`) and the Train screen (`roadmap.md`, "Training a LoRA": the decisions and what is left). Its parts are built
(2026-12-09): a dataset is opened, images are copied in from the output folder, captions
are written, images ticked out, and a training is set, checked, started and stopped
(docs/70_ui/ui_architecture.md, "Train screen"). The window and `--headless-train` read
the same inputs for the checks (`src/train/TrainSetup`) and start the same runner.

**State on 2026-12-09:** the script run once by hand on Windows, on one dataset with the
default settings (see "What was measured"); then, in QA pass 30 on Windows, trainings
started from the window on the same images (2,300 steps in 34 min 15 s, a stop, the
window closed) and a ten-step `--headless-train`. Other datasets and settings were not
tried.

```
<python of the import environment> scripts/train_lora.py
    --checkpoint model.safetensors --images DIR --output my_lora.safetensors
    [--image-list FILE] [--trigger WORD] [--rank 16] [--alpha 8] [--lr 1e-4]
    [--repeats 10] [--epochs 10] [--max-steps N] | [--steps N]    [--seed 1]
```

It needs the CUDA state of the import's Python environment
(docs/55_import/import_pipeline.md, "The two states") and an NVIDIA card. No package
beyond that state: no `peft`, no `bitsandbytes`.

## From the app's command line (`--headless-train`)

```
image_generator --headless-train --dataset DIR --model ID --name NAME
                [--trigger WORD] [--preset character|outfit]
                [--lora-dir DIR] [--check-only] [--length STEPS]
                [--checkpoint FILE]
```

The same training through the app's own code (`src/headless/HeadlessTrain.cpp`), as
the Train screen will run it:

1. `--model` is the id of a model of the app's list; its original `.safetensors` is
   the one `import_source.json` names in the model's folder, or the one `--checkpoint`
   names. A model's folder can lack that record (two of eleven on the Windows machine
   on 2026-12-09, why is not known): without `--checkpoint` the training cannot start
   for it. Nothing checks that the file given is the one the model was imported from.
2. The dataset is read (`src/train/TrainDataset`: the images of the folder itself,
   the caption beside each, the images ticked out in `dataset.json`), and the checks
   are run (`src/train/TrainChecks`) with the card's memory, the system memory, the
   LoRA folder's disk and the app's count of tokens. Each is printed:
   `CANNOT START: …` or `WARNING: …`, then the steps, about how long, how many times
   each image is seen and the number of files.
3. With a `CANNOT START` line it ends there, exit code 1. Warnings do not stop it:
   nobody is there to answer. `--check-only` ends after the checks, exit code 0, and
   makes no file.
4. The runner (`src/train/LoraTrainer`) starts the script with `--image-list` (the
   images the checks kept), the preset's numbers and the length as `--steps`, and the
   phases, a step line every
   50 steps and each saved file are printed. It ends on `headless-train OK: <file>` or
   `headless-train FAILED: <reason>` (exit code 1).

The files of a run, for `--name mira`:

| | |
|---|---|
| `<LoRA folder>\mira_epochs\` | what the script writes: `mira-000001.safetensors`… (each epoch but the last), `mira.safetensors` (the last), `images.txt` (the images trained on), `train.log` (the script's whole output) |
| `<LoRA folder>\mira.safetensors` | the LoRA the app lists: a copy of the last epoch, made only when the run has ended well. A run that fails or is stopped leaves a LoRA of that name as it was |

**The length** is a number of steps, the same whatever the number of images: 2,300
without `--length` (the one length that was run), or the number `--length` gives.
Nothing is worked out from the images: the run goes through them in shuffled passes
until it has made that many steps, and writes ten files evenly spaced, the last at the
last step (a file a step for a run of fewer than ten). What follows from the length is
only printed: each image is seen steps / images times (100 times for 23 images, 23
times for 100). The app never passes `--repeats`, `--epochs` or `--max-steps`.
`--length 10` is a trial of a minute or two that goes through everything, its ten
files included; its file is no LoRA to use, and it takes the place of a LoRA of that
name like any other run. Which length suits how many images is not known: one run was
made.

The LoRA folder is the app's (`loras` beside the exe) unless `--lora-dir` names
another. A `--dataset` or `--lora-dir` that is not a full path is counted from the
app's folder, not from the folder the command was typed in (the app works from its
own folder): give full paths. The presets `character` and `outfit` have the same numbers today (those of
"What it does" below); a style is not offered.

What cannot be passed: a name that cannot be a file name, a model that is not SDXL,
the original file gone, the Python packages not in the CUDA state, the dataset being
the app's output folder, no image that can be used. What is only said: images left
out (no caption, not a readable PNG / JPEG / WebP, under 256 pixels on a side), fewer
than 15 or more than 30 images, a caption of more than 75 tokens with the trigger
word, every caption the same, no trigger word, images under 768 pixels on the shorter
side, the same file twice, a card of less than 7.9 GB or with less than that free,
less than 9 GB of system memory free, the disk short for the files of the run, a LoRA of
that name already there (the line adds that the sheet made of its files will be
removed when there is one, `train::sheetExists`). The thresholds come from the one run measured below, with a
margin; 768 is our own figure.

**State on 2026-12-09:** on Linux run with a stand-in in place of the Python
environment only (the checks on a real folder of images; the phases, the files and a
failure through the runner). On Windows, QA pass 30 passed the plain `--check-only`
and a ten-step run (`--length 10`); the full 2,300 steps, Ctrl+C and the refusals were
not run from the command line (`qa.md`).

## The sheet of the epochs (the Train screen's `Sheet...`)

One image per file a run wrote along the way, on the same prompt and seed, side by side:
the file to keep is chosen by eye (step 1 kept the eighth of ten). Rules and runner are
the headless `src/train/EpochSheet.{hpp,cpp}` (`testEpochSheet` in `domain_tests`); the
page is the fifth of the Train screen (docs/70_ui/ui_architecture.md).

- **Which files**: `train::epochFiles(loraDir, name)`, the `<name>-NNNNNN.safetensors`
  of `<name>_epochs\` by their number, then `<name>.safetensors` of that folder when it
  is there (a run stopped early has the numbered ones alone). Two files or more.
- **The prompt and the seed** are the page's: proposed as the trigger word of the
  training page and a plain scene (`train::proposedSheetPrompt`), and seed 777
  (`kSheetSeed`: always the same, so that the sheets of two runs compare). Both can be
  changed. A seed field left empty (or holding no number) means a seed drawn at
  `Make the sheet`, one for the whole sheet, written into the field so that the next
  sheet is on the same one (`train::sheetSeed`, the rule of an unlocked seed of the
  Generate screen); the page says so while the field is empty. What was typed stays
  for the LoRA the page is on until the app is closed; opened on a LoRA of another
  name, the page has that one's proposed prompt and seed 777 again (the prompt of the
  one before holds its trigger word).
- **The rest** comes from the Generate screen (`ImageGeneratorController::sheetBasis`,
  rule in `train::sheetParams`): its sampler and schedule as they stand; its steps,
  guidance, size and negative prompt too when it is on the model of the training page.
  On another model the steps and guidance are that model's own of `config.json` (else
  the global ones) and the negative prompt its own; on a model of another family, or
  when the Generate screen was never opened, the size is the model's own. Never an Edit
  source, a mask, hires, a ControlNet or regions. The page says the line it will use,
  and, when images of a sheet made before are on it, the line they were made with, read
  from the first image's own PNG (`train::madeSettingsLine`): the two differ when the
  Generate screen has changed since, or was not opened yet in this session (the page
  then has a note). While a sheet is made, that second line is the run's own (`The
  images being made: ...`, from the jobs), there from the start: nothing under it
  moves during the run.
- **Each image** is a `GenerationJob` built by `jobbuilder::build` (`train::sheetJob`):
  the epoch's file as the one LoRA at 1.0, the model's quality boosters added as on the
  Generate screen. `EpochSheetRunner` runs them one after the other on a thread through
  `GenerationService::run`, then `sheet::writeSheet`. The app's loaded models are given
  back first (`giveBackModels`); refused while a generation runs. Each image loads the
  model again with its file (about twenty of the thirty seconds of an image on a 12 GB
  card): the page reads `loading its file` until the first step. One click on `Stop`
  ends the run at the next step, but a load that has begun ends first (the load has no
  stop check); meanwhile the button reads `Stopping...`
  (`EpochSheetRunner::stopAsked`).
- **Where the files go**: `<name>_epochs\sheet\<file's stem>.png` and
  `<name>_epochs\<name>_sheet.png`, never the output folder.
- **A sheet made again** is made beside the one before, in `<name>_epochs\sheet.new\`
  (`train::sheetRequest`: `making`, `sheetMaking`), and put in its place when every
  image is made; the folder is then removed. A run that ends before that (`Stop`, an
  image that fails, the app closed) leaves a whole sheet made before as it was and
  drops its own images (`EpochSheetRunner::keptEarlier`; the page shows the earlier
  images again and says so). Without a whole sheet before, the images it made take the
  place of whatever was there, so that the folder never holds a mix of two sheets.
  Whole (`train::sheetIsWhole`): the sheet's file and an image per file of the run,
  none older than its LoRA file (after a new training under the same name the old
  images are no longer those files', and such a sheet is not kept). What a killed app
  left in `sheet.new\` is removed by the next sheet.
- **A training removes the sheet of its name** when it starts (`train::removeSheet`,
  called by `LoraTrainer` once the Python environment is ready, so from the window and
  from `--headless-train` alike): the run's files are written anew, and the images of
  the sheet before would be shown as theirs. Only the `.png` files of `sheet\` and
  `sheet.new\` and `<name>_sheet.png` go.
- **When**: the tick `Then make the sheet of its files` on the training page (the sheet
  starts when the training ends well), or `Make the sheet` on the sheet's page at any
  time for the name typed on the training page, also for a run of an earlier session.

- **The file the LoRA list has** is told by its header: each file of a run carries its
  own epoch and step, so the one whose header equals the list's is it
  (`train::keptEpoch`; headers only are read, `safetensorsHeaderText`). The page names
  it and frames its image in green.
- **`Keep the selected file`**: a click on an image selects its file, the button copies
  it over `<LoRA folder>\<name>.safetensors` (`train::keepEpoch`: under a `.partial`
  name first, the run's files untouched, so another can be kept later). The app's
  loaded models are given back first: a model kept loaded with the LoRA of that name is
  known by the file's path and would go on with the old weights. Refused while a
  generation runs.
- **`Try it`**: the Generate screen with the model of the training page selected (as
  by hand: its own steps and guidance), the LoRA of the list ticked at 1.0 (the other
  ticks stay) and its trigger word put first in the prompt when it is not in it
  (`ImageGeneratorController::tryLora`, applied at the screen's next update;
  `train::withTriggerWord`). It tries the LoRA of the list: the file kept, else the
  last one, which the page says.
- **The trigger word** is the one the file carries (`imagegen.trigger_word`,
  `train::triggerWordOf`): the prompt proposed for a run of an earlier session uses it
  when the training page's field is empty, and so does `Try it`.

Run with a real model on Windows in QA passes 31 and 32 (2026-12-09): a sheet of ten
images in about five and a half minutes, stopped during a load, during the steps and by
closing the window, a file kept, `Try it`. On Linux seen with stand-in files only.

## What goes in

- `--checkpoint`: the original `.safetensors`, not the app's ONNX export. SDXL only;
  SD 1.5 and a model that predicts v are refused with a message.
- `--images`: images (`.png`, `.jpg`, `.jpeg`, `.webp`) and, beside each, a `.txt` with
  its caption. An image without a caption stops the run and is named. A caption may
  start with a byte order mark (a Windows editor): it is dropped.
- `--image-list`: a text file naming the images of the folder to train on, one file
  name a line. The other images are not looked at, with or without a caption; a name
  that is not an image of the folder stops the run and is named, and so does a listed
  image without a caption. Without it, every image of the folder. The app gives one,
  from its checks before a training (the images with a caption that the user did not
  take out; `src/train/TrainChecks`).
- `--trigger`: put first in every caption that does not have it as a tag, and written in
  the file's header. Optional (a style has none).

## What it does

1. Loads the checkpoint in half precision, through the import's loader
   (`export_env.load_single_file_pipeline`) with `low_cpu_mem_usage=True`: each model is
   built empty and filled from the file, and the script checks that no placeholder is
   left (`assert_no_meta_tensors`). The exports keep the loader's default, which builds
   the UNet and the VAE with real float32 weights first (about 10 GB for an SDXL UNet).
2. Runs both text encoders once per caption (the pipeline's own `encode_prompt`), then
   drops them.
3. Encodes each image once with the VAE in float32, then drops it. An image is trained at
   its own size: never enlarged, scaled down when above 1024×1024 in area, its middle
   kept with each side cut to a multiple of 64 (`lora_train_rules.train_size`).
4. Puts a LoRA (two float32 matrices) beside every linear layer of the UNet's transformer
   blocks: 722 layers for SDXL, the ones kohya's `networks.lora` trains. The UNet is
   frozen, in bf16, with gradient checkpointing.
5. Each step, batch 1: a random timestep, noise added by the model's schedule, squared
   error on the noise, gradient clipping at 1.0, torch's AdamW, constant learning rate.
6. The length is given one of two ways. `--repeats` and `--epochs` (the defaults, by
   hand): each image `repeats` times an epoch, in one shuffle, so the run is as long as
   the images are many; `--max-steps` cuts such a run short. `--steps N` (the app's
   way): N steps in shuffled passes through the images, and ten files evenly spaced
   (`lora_train_rules.spaced_ends`). For 23 images, `--steps 2300` and the defaults
   both see each image 100 times and write a file every 230 steps, but not in the same
   order: the two files are not the same bytes. `--steps` was never run on a card.
7. Writes the file at the end of every epoch: `my_lora-000001.safetensors`, …, and
   `my_lora.safetensors` for the last. Written as `.partial` and renamed, so the app's
   LoRA folder never lists half a file.

The defaults are the settings of the experiment of 2026-12-09 (kohya `sd-scripts`, see
the roadmap). Two differences on purpose: torch's AdamW in place of the 8-bit one, and
nothing cached on disk.

## The file

Kohya format, half precision, UNet layers only, with the LDM names `sd-scripts` writes
for SDXL (`lora_unet_input_blocks_4_1_…`; `lora_train_rules.ldm_layer_name`, the inverse
of `ldmUnetKeyToDiffusers` for the attention blocks). The header holds the usual `ss_`
entries (rank, alpha, the checkpoint's name, steps) and `imagegen.trigger_word`.

## Protocol

The import's, on stdout: `PROGRESS:loading`, `PROGRESS:caching`,
`PROGRESS:training:<step>/<total>`, `PROGRESS:saved:<file>`, `PROGRESS:done`,
`ERROR:<message>`. Every 50 steps a plain line gives the mean loss and the time per
step; the last lines give the card's peak.

## Tests

`tests/scripts/test_lora_train_rules.py` (no torch): the pairs, the trigger word, the
size rule, the step count, the file names, and the layer names against the 722 names of a
file `sd-scripts` wrote (`tests/scripts/data/sdxl_lora_layer_names.txt`).
`tests/scripts/test_train_lora.py` (torch on the processor, skipped without it): on a
stand-in UNet, where the LoRA layers go, that they change nothing before the first step,
and the file.

## What was measured

Windows, RTX 4070 SUPER (12 GB), 31 GB of system memory, 2026-12-09: Animagine XL 4.0,
23 images (832×1216 and 1024×1024), the defaults, 2,300 steps.

| | |
|---|---|
| Time | 32 min 32 s, 0.85 s per step |
| Loading | 7 s (19 to 24 s before the lighter load) |
| Card, at the peak | 7.8 GB for the whole card (6.3 GB of torch's tensors, 7.2 GB reserved) |
| System memory | about 7 GB while the checkpoint loads (10-step runs: 6.8 to 7.6 GB) |
| File | 85.4 MB per epoch; 2,166 tensors |

The 2,300 steps ran with the first loader, which took about 18 GB of system memory for
a few seconds (0.5 GB left free of 19). The lighter load came after and was measured on
runs of 10 steps only: same loss over those steps, same card peak.

The file has the tensor names, shapes and precision of the one kohya's `sd-scripts` wrote
from the same images and settings, the app patches 722 of 722 UNet layers with it, and
the images made with it show the same character as that file's on the same prompts and
seeds (five images; the comparison in full: `roadmap.md` at `f79a66f`, "Training a LoRA", step 3).

**Two runs with the same `--seed` do not give the same file.** The seed fixes the order
of the images, the noise, the timesteps and the LoRA's starting weights (two runs of 10
steps: the down matrices differ by 0.4 % after them, the up matrices, which start at
zero, by a third of their small size). What is left is the card's own arithmetic, not
repeatable to the bit here; which operation is not known. The 2,300 steps of 2026-12-09
ran before the starting weights were seeded.

## Not done

SD 1.5; a v-prediction model; training the text encoders; convolution layers (LoCon);
carrying on an interrupted run; sample images during the training.
