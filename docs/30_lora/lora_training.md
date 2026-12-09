# LoRA training (`scripts/train_lora.py`)

A LoRA trained on a folder of images, for an SDXL checkpoint. A script, run by hand. The app does not start it from a window yet: the headless
parts that will (the dataset's rules, the checks before a training and the runner
`LoraTrainer`, in `src/train/`) are written and have only run a stand-in Python; the
Train screen is step 4 of `roadmap.md`, "Training a LoRA".

**State on 2026-12-09: run once on Windows**, on one dataset with the default settings
(see "What was measured"). Nothing else was tried.

```
<python of the import environment> scripts/train_lora.py
    --checkpoint model.safetensors --images DIR --output my_lora.safetensors
    [--image-list FILE] [--trigger WORD] [--rank 16] [--alpha 8] [--lr 1e-4]
    [--repeats 10] [--epochs 10] [--seed 1] [--max-steps N]
```

It needs the CUDA state of the import's Python environment
(docs/55_import/import_pipeline.md, "The two states") and an NVIDIA card. No package
beyond that state: no `peft`, no `bitsandbytes`.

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
6. Writes the file at the end of every epoch: `my_lora-000001.safetensors`, …, and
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
seeds (roadmap.md, "Training a LoRA", step 3).

**Two runs with the same `--seed` do not give the same file.** The seed fixes the order
of the images, the noise, the timesteps and the LoRA's starting weights (two runs of 10
steps: the down matrices differ by 0.4 % after them, the up matrices, which start at
zero, by a third of their small size). What is left is the card's own arithmetic, not
repeatable to the bit here; which operation is not known. The 2,300 steps of 2026-12-09
ran before the starting weights were seeded.

## Not done

SD 1.5; a v-prediction model; training the text encoders; convolution layers (LoCon);
carrying on an interrupted run; sample images during the training.
