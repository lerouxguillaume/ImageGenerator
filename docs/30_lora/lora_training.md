# LoRA training (`scripts/train_lora.py`)

A LoRA trained on a folder of images, for an SDXL checkpoint. A script only, run by
hand: the app does not start it yet (the Train dialog and its runner are step 4 of
`roadmap.md`, "Training a LoRA").

**State on 2026-12-09: run once on Windows**, on one dataset with the default settings
(see "What was measured"). Nothing else was tried.

```
<python of the import environment> scripts/train_lora.py
    --checkpoint model.safetensors --images DIR --output my_lora.safetensors
    [--trigger WORD] [--rank 16] [--alpha 8] [--lr 1e-4]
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
- `--trigger`: put first in every caption that does not have it as a tag, and written in
  the file's header. Optional (a style has none).

## What it does

1. Loads the checkpoint in half precision, through the import's loader
   (`export_env.load_single_file_pipeline`).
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
| Time | 32 min 32 s, 0.85 s per step; 19 to 24 s to load |
| Card, at the peak | 7.8 GB for the whole card (6.3 GB of torch's tensors, 7.2 GB reserved) |
| System memory | **about 18 GB for a few seconds while the checkpoint loads**, then little |
| File | 85.4 MB per epoch; 2,166 tensors |

The file has the tensor names, shapes and precision of the one kohya's `sd-scripts` wrote
from the same images and settings, the app patches 722 of 722 UNet layers with it, and
the images made with it show the same character as that file's on the same prompts and
seeds (roadmap.md, "Training a LoRA", step 3).

The system memory is the open point: half precision was asked for to stay under the
float32 load of the import, and the peak is the same. With 19 GB free at the start,
0.5 to 0.7 GB were left at the lowest. Close what else uses memory before a training,
and do not start one right after a build in WSL.

## Not done

SD 1.5; a v-prediction model; training the text encoders; convolution layers (LoCon);
carrying on an interrupted run; sample images during the training.
