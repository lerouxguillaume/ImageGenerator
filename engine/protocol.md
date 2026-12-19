# The protocol between the app and the engine

Version **7** (`PROTOCOL_VERSION` in `engine/__init__.py`; the app's side has the same
number). It changes with every change an older reader would misread; the app refuses
an engine of another version.

The message types are in one place on each side: `engine/messages.py` here,
`src/engine/EngineMessages.hpp` in the app. This file is what both are written from,
and a test gives every line the app writes to the engine's reader (`domain.engine`).

## The channel

- The app starts the engine as `python -m engine`, from the folder that holds
  `engine/`, with:
  - `--device cuda|cpu`: what to compute on. The engine never chooses it.
  - `--channel-fd N` (POSIX) or `--channel-handle H` (Windows): the write end of a
    pipe the app made, inherited by the engine.
  - `--pins FILE`, once per file: the pinned versions of the app's Python packages
    (`requirements_import.txt` and its constraints file).
- **The app to the engine**: the engine's stdin, one JSON object per line, UTF-8.
- **The engine to the app**: the pipe given at the start, one JSON object per line,
  ASCII only (every other character escaped), so a path with an accent crosses any
  pipe on any system.
- **The engine's stdout and stderr are both its log.** Before any import the engine
  points its stdout at its stderr, at the level of the process: a `print`, a progress
  bar or a library's warning can never land among the messages. The app writes those
  lines into the run's log.
- **The engine ends when its stdin closes**, whatever it is doing: the app is gone.
  It also ends when the pipe of its messages is closed.

## The start

The engine checks its packages before it imports them: `torch`, `torchvision`,
`diffusers`, `transformers`, `peft`, `spandrel`, `safetensors`, `accelerate` and
`numpy` must be at the versions the
`--pins` files give (a build of the pinned version, "2.15.0+cu132", is that version).
With no `--pins` nothing is checked: a start by hand; the app always gives them.

Its first message is one of:

```json
{"type": "ready", "protocol": 2,
 "versions": {"python": "3.12.3", "torch": "2.15.0+cu132", "diffusers": "0.43.0",
              "transformers": "5.27.0", "safetensors": "0.8.0"},
 "device": {"kind": "cuda", "name": "NVIDIA GeForce RTX 4070 SUPER", "memory_mb": 12282,
            "runtime": "CUDA 13.2"}}
```

```json
{"type": "fatal", "kind": "environment", "message": "The Python packages are not ..."}
```

After `fatal` the engine exits. Its kinds, and the exit code that goes with each:

| kind | exit code | what happened |
| --- | --- | --- |
| `environment` | 3 | a package is not at its pinned version, or a pins file cannot be read |
| `device` | 4 | the device asked for is not there |
| `internal` | 5 | anything else; the traceback is in the log |

Exit code 2 is a wrong command line (no message: there may be no channel). Requests
sent before `ready` wait in line.

## Requests

Every request has a `type` and an `id`, a whole number the app counts up and never
uses twice. The engine runs **one request at a time**, in the order they come; every
message about a request carries its `id`, and each request is answered by exactly one
`done` or `failed`.

A request is read strictly: a field that is missing, of another type, out of its
range, or that this engine does not know is answered by `failed` with the kind
`bad_input`. A field the engine ignored would be a part of the image that was asked
for and not given.

### `load`

```json
{"type": "load", "id": 1, "model_dir": "/path/to/the/model"}
```

Loads the model of that folder (the format the import's conversion writes: `model.json`
with `"format": 2`), unless it is the one already loaded. A model that was loaded goes
first: there is never more than one on the card. Out: `stage` (`loading_model`) when a
load is really made, then `done`.

On a card each part runs at the precision its `model.json` names (`run`). On the
processor every part runs in fp32.

### `release`

```json
{"type": "release", "id": 2}
```

Drops the loaded model and gives the card's memory back. Answer: `done` with
`reserved_mb` (what torch still holds), `free_mb` and `total_mb` (the card's, as the
system counts them; all 0 on the processor). The engine's own context on the card is
not in `reserved_mb`: only stopping the engine gives that back.

### `job`

```json
{"type": "job", "id": 3, "model_dir": "/path/to/the/model",
 "width": 512, "height": 768, "steps": 20,
 "sampler": "dpmpp_2m", "schedule": "karras",
 "guidance": 7.0, "negative_guidance": 7.0, "cfg_rescale": 0.0,
 "crop_top": 0, "crop_left": 0,
 "prompt":   [{"ids": [49406, 320, 1125, 49407, 49407], "weights": [1, 1, 1, 1, 1]}],
 "negative": [{"ids": [49406, 49407, 49407, 49407, 49407], "weights": [1, 1, 1, 1, 1]}],
 "loras": [{"path": "/loras/a.safetensors", "strength": 0.8}],
 "images": [{"seed": 42, "noise": "/run/7/1.noise", "output": "/run/7/1.rgb"}],
 "start_step": 0}
```

(The lists of a chunk are cut short here: each has 77 entries.)

The job comes with everything decided; the engine reads no setting. It loads the
job's model first, as `load` does.

- `width`, `height`: of the image, in pixels, multiples of 8.
- `sampler`, `schedule`: the app's ids. `dpmpp_2m`, `euler`, `euler_a`, `lcm`;
  `karras`, `normal`, `sgm_uniform`.
  The noise levels and the sampler are the app's own, ported (`engine/sampling.py`).
- `guidance`, `negative_guidance`: the two scales of the blend
  `negative x (1 - negative_guidance) + guidance x prompt`; equal, it is the usual
  guidance. Both 1: the negative prompt is not run.
- `cfg_rescale`: 0 to 1, 0 is off.
- `crop_top`, `crop_left`: what SDXL is told of the crop; not read for SD 1.5.
- **The prompt**: `prompt` and `negative`, each a list of chunks, the same number in
  both. A chunk is 77 token ids (begin, the text, end, padding) and the weight of
  each token, as the app's compiler cut them. The engine has no tokenizer. Each chunk
  goes through the text encoder on its own and the results are put end to end. No
  padding mask is ever given to an encoder. For a model with two text encoders (SDXL)
  a chunk also has `ids_2`, the same chunk for the second encoder, whose padding is
  another id. A weight multiplies the encoded token (both encoders' for SDXL), after
  the encoder and with nothing else corrected; the pooled text is not weighted.
- `loras`: the LoRAs of the run, in its order, each a file (its whole path) and its
  `strength`; an empty list is the plain model. The reading of a file and the change
  of a weight are the app's own rules, ported (`engine/lora.py`): the kohya names
  (`lora_unet_`, `lora_te_`, `lora_te1_`, `lora_te2_`), a convolution in two or three
  parts; a layer that names nothing of the model, or of another shape, is passed over
  with a line in the log, as LoHa and LoKr layers are. They are fused into the
  weights: each changed weight is its original plus the changes of all the run's
  LoRAs. The model keeps what is fused: a job with the same files (their size and
  date too) at the same strengths changes nothing; any other list, an empty one
  too, first gives every weight its original back, the same bytes. A file that
  cannot be read, or a fused weight that is not numbers, fails the job (`bad_input`)
  with the model given back plain.
- `images`: one entry per image, made in order.
  - `noise`: a file of the noise of the image, drawn by the app: N(0,1), float32,
    little-endian. The starting noise first: 4 x height/8 x width/8 values, in
    that order (channel, row, column). For a sampler that adds noise at each step
    (`euler_a`, `lcm`), as many values again for each step it runs but the last, in
    the order of the steps: `steps` latents in all (`steps - start_step` for an
    Edit). A file of another size is refused.
    The engine draws no random number.
  - `output`: where the engine writes the image: 8-bit RGB, row by row, height x
    width x 3 bytes, no header. Written under `<output>.tmp` and renamed: the file is
    whole or not there. The app makes the PNG and its record from it.
  - `seed`: for the engine's log only.

- `start_step`, always sent, and `source`, sent for an Edit only: the image the run
  starts from and the step it starts at, counted from 0 down the job's `steps` noise
  levels. `source` is a file of the image at the job's size, as the app stretched it:
  8-bit RGB, row by row, height x width x 3 bytes, no header; a file of another size
  is refused. The VAE reads it once for all the images of the job, and what it gives
  is the middle of what it reads, with nothing drawn. Each image then starts from
  that latent under its own starting noise at the level of `start_step`, and runs the
  `steps - start_step` steps from there: its noise file holds the noise of those
  steps only. How much of the image may change is the app's rule, which gives the
  step. Without a `source`, `start_step` is 0: from noise alone. Refused: a
  `start_step` that leaves no step to run, one above 0 without a `source`, and a
  `source` with a `start_step` of 0, of which nothing would be read (the app sends
  none then). A source that gives values that are not numbers in the VAE fails the
  job (`bad_input`).

- `hires`, sent only for a run with a second pass at a larger size, and then each
  image has `hires_noise`:

  ```json
  "hires": {"mode": "pixel", "width": 768, "height": 1152,
            "resize_width": 768, "resize_height": 1152, "left": 0, "top": 0,
            "steps": 20, "start_step": 10}
  ```

  After an image's first pass, what it made is enlarged and run again at `width` x
  `height` (multiples of 8), which is the size of the image written.
  - `mode`: `latent`, the latent itself is resized (bilinear); `pixel`, the image it
    decodes to is resized (bicubic, in fp32, kept in its range, never rounded to 8
    bits) and read again by the VAE as an Edit's source is; `upscaler`, that image
    is first enlarged by an upscaler, whose result is then resized (by area when it is
    larger than the pass, as it often is) and read again.
  - `upscaler`, with the mode `upscaler` only: the fields of an `upscale` request's
    plan (below: `model`, `scale`, `tile_width`, `tile_height`, `xs`, `ys`, `ramp`,
    `on_cpu`), over the first pass's image. The upscaler is loaded beside the model
    for each image's enlargement and let go after it; no `tile` message is sent.
    One that cannot be used fails the job as it fails an `upscale`.
  - `resize_width`, `resize_height`, `left`, `top`: the enlargement, which the app
    decides, counted in what is enlarged (latent cells for `latent`, pixels for
    the others; with an upscaler, its result): resized to that size, of which the pass keeps its own from (`left`,
    `top`). A pass with the first one's shape keeps it all; another shape is covered
    and what is over is cut. Refused: a part kept outside the enlargement, an
    enlargement smaller than the first pass (but an upscaler's result may be reduced).
  - `steps`, `start_step`: the pass's own noise levels, of the job's `schedule`, and
    where it starts down them, as an Edit starts: from the enlarged latent under the
    pass's starting noise at that level (at 0, from that noise alone).
  - `hires_noise`, of each image: as `noise`, at the pass's size and for the
    `steps - start_step` steps it runs.
  - What SDXL is told for the pass is its size, with no crop.

- `preview`, always sent: true, each `step` carries the image as the run sees it
  (`latent`, below); false, the `step` messages are short. The app asks for it only
  when it has where to show it.

A job is refused before its model is loaded when the refusal does not depend on the
model (a sampler that is not built).

Out, in order: `stage` (`loading_model`, only if a load is made; `applying_loras`,
only if the model's weights change for the job's LoRAs; `encoding_text`;
`encoding_image`, only for an Edit),
then for each image `stage` (`denoising`), a `step` after each step it runs (`steps`
there is how many it runs, the second pass's with the first's, and `step` goes on
through both), `stage` (`hires_upscaling`, only with an upscaler: the first pass
decoded and enlarged by it), `stage` (`hires_denoising`, only with a second pass: its
enlargement, or what is left of it, then its steps), `stage`
(`decoding_image`), and `image` or `skipped`; then `done` with `images` (how many were
written) and `skipped`.

### `upscale`

```json
{"type": "upscale", "id": 4, "model": "/upscalers/realesrgan_x4plus.safetensors",
 "input": "/run/9/image.rgb", "width": 600, "height": 200, "output": "/run/9/upscaled.rgb",
 "scale": 4, "tile_width": 256, "tile_height": 200, "xs": [0, 240, 344], "ys": [0],
 "ramp": [0.0154, 0.0308, 0.0462], "on_cpu": false}
```

(`ramp` is cut short here: 64 weights for this upscaler.)

An image enlarged by an upscaler model, tile by tile. The app cut the image and gives
the blend; the engine computes no grid.

- `model`: the upscaler's file, a `.safetensors`; no other kind is opened (a `.pth`
  is a pickle). It is read by `spandrel`, which finds its network from its weights. It
  is loaded for the request and let go after it. On the card it runs in half
  precision when its network holds in it, else in fp32.
- `input`, `width`, `height`: the image, 8-bit RGB, row by row, no header. `output`:
  the result in the same form, `scale` times each side, written whole or not at all.
- `scale`: what the app takes the upscaler to enlarge by (its description file). An
  upscaler of another scale is refused, with what to write in that file: the blend
  and the sizes were planned for this one.
- `tile_width`, `tile_height`, `xs`, `ys`: every tile's size in the image's pixels and
  where the tiles start along each side. They cover the image, each inside it, with
  no gap: anything else is refused. A side shorter than a tile is one tile.
- `ramp`: the weight of a tile's pixels at a side that touches a neighbour, from its
  edge inwards, in the result's pixels, above 0 and at most 1; past it, and at the
  image's own edges, the weight is 1. Each pixel of the result is the weighted mean of
  the tiles that hold it. At most half a tile long.
- `on_cpu`: the upscaler runs on the processor whatever the engine's device (when the
  card has no room for it beside a model).

The loaded model is not touched: whether the upscaler has room beside it is the
app's to settle, with a `release` first or not.

Out: a `tile` after each tile, `image` (its `image` is 1, its size the result's), then
`done` with `images` 1. A stop is looked for between two tiles; nothing is then
written.

### `cancel`

```json
{"type": "cancel", "id": 3}
```

Asks the request of that `id` to stop. It is not answered itself: the request it names
ends with `done` and `"stopped": true`. The engine looks between two steps, between two weights
of a fuse (the model is then given back plain), between
two images and between two parts of a load. A cancel that comes during the decode of
an image stops nothing of that image: it is written, and the stop takes effect before
the next one. A cancel may come before its request is taken from the line; one for a
request that is over is forgotten.

What the engine does not promise is how soon: a long decode or a part being read from
a slow disk cannot be interrupted. The app gives a cancel a time, then kills the
engine and starts it again.

## Messages out

| type | fields | when |
| --- | --- | --- |
| `ready` | `protocol`, `versions`, `device` | once, first |
| `fatal` | `kind`, `message` | in place of `ready`; the engine exits |
| `beat` | | about every second while a request is in hand or in line |
| `stage` | `id`, `stage` | the request enters a stage |
| `step` | `id`, `image`, `step`, `steps`; `latent`, `latent_width`, `latent_height` for a job with `preview` | a denoising step is done; `image` and `step` count from 1 |
| `tile` | `id`, `tile`, `tiles` | a tile of an upscale is done; `tile` counts from 1 |
| `image` | `id`, `image`, `path`, `width`, `height` | an image is written |
| `skipped` | `id`, `image`, `part`, `message` | an image could not be made (below); the job goes on |
| `done` | `id`, `stopped`, and the request's own | the request is over |
| `failed` | `id`, `kind`, `message` | the request is over, without what it asked |

**`latent`** of a `step`, for a job that asked for its `preview`: the image as the run
sees it at that step (the clean latent the step estimated, in the sampler's scale,
before the sampler moves), 4 planes of `latent_height` rows of `latent_width` cells,
in half precision, little-endian, plane after plane, in base64. The app draws its
picture of the image forming from it; the engine decodes nothing for it. A second
pass's are at its own size. About 50 kB a step at 512 x 768, 175 kB at 1024 x 1024.

**The beat** is sent by a thread of its own, whatever the main thread is doing (a
load, a decode). No beat for a time the app sets is a hang.

**`skipped`**: a part gave values that are not numbers for this image (`part` is
`unet` or `vae`). Nothing is written for it, and the next image is made: the loaded
model keeps nothing of a run.

**`failed`** with `"id": null` answers a line in which no id could be read.

## Failures

| kind | meaning | the model after it |
| --- | --- | --- |
| `out_of_memory` | the card is full | released: the next request loads it again on an empty card |
| `model_load` | the folder is not a model the engine can load | the one loaded before is kept when the folder or its `model.json` is refused; none is loaded when a part's files failed |
| `bad_input` | the request cannot be taken | untouched |
| `internal` | anything else; the traceback is in the log, not in the message | untouched |

`message` is a sentence the app can show.
