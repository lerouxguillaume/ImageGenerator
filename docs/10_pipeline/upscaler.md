# Image upscaler

A small dedicated model (Real-ESRGAN family) that enlarges a finished image 4x, run in
tiles. Status, 2026-12-04: the files, the config entry, the tiling rules and the code
that runs the model exist, a headless flag runs it, and the result panel has an Upscale
button and the hires fix has a third mode, "Upscaler" (neither looked at in the window
yet: `qa.md`).

## Files

Upscalers work like LoRAs: a directory is scanned, the user can add files to it.

- `config.json`: `upscalerDir` (default `upscalers`, next to the binary) and `upscalerId`
  (default `realesrgan_x4plus`). An id that is empty or no longer there means the first
  file of the directory.
- One upscaler = one `.onnx` file directly in that directory. Its id is the file stem.
- Next to it, an optional description file `<id>.json`:

```json
{
    "name": "Real-ESRGAN x4plus",
    "description": "General purpose, the most faithful to the image: ...",
    "tags": ["general", "photo", "realistic"],
    "scale": 4,
    "tile": 256,
    "overlap": 16,
    "vramMb": 2300,
    "source": "https://...",
    "license": "BSD-3-Clause (Real-ESRGAN)"
}
```

Without the file, or for a field that is missing, of the wrong type or out of range
(`scale` 1 to 8, `tile` 32 to 2048, `overlap` under half a tile), the defaults apply:
name = id, scale 4, tile 256, overlap 16. `vramMb` is the GPU memory the model takes at
this tile size, as measured (2300 for x4plus and the anime model, 350 for the general
one); absent or 0 means not known, and then nothing is asked before a hires run. The tags and the description are there to help
choose a model, and later to recommend one for an image.

Model contract (checked on the three default files): input `[1, 3, H, W]` float32, RGB,
0 to 1, any H and W; output the same layout at `scale` times the size.

## Default models

The repository holds the three description files in `upscalers/`; the `.onnx` files are
not in git (`scripts/fetch_upscalers.sh` downloads them). A build copies `upscalers/`
next to the binary.

| id | size | for |
|---|---|---|
| `realesrgan_x4plus` | 70 MB | any image; the most faithful, the slowest |
| `realesrgan_anime_x4` | 19 MB | flat-colour drawings; turns a photo into a drawing |
| `realesr_general_x4` | 5 MB | any image, fast; draws outlines on photos |

They are conversions to ONNX, by a third party (`baker76/upscale-models` on Hugging Face),
of the official Real-ESRGAN weights. The licence stated is BSD-3-Clause; the official
LICENSE file has not been read by us yet.

Measured on 2026-12-04 with six gallery images (512 to 1024 px), 256 px tiles:

| model | 1024 px image, CPU (Python, 12 threads) | 1024 px image, CUDA (the app) | GPU memory |
|---|---|---|---|
| `realesrgan_x4plus` | 103 to 116 s | 8.6 to 9.0 s | 2.3 GB |
| `realesrgan_anime_x4` | 35 s | 3.3 s | 2.2 GB |
| `realesr_general_x4` | 8 s | 1.2 s | 0.3 GB |

Loading the model adds 0.3 to 0.6 s. Another program held about 4 GB of the card during
these runs; with the card free, x4plus took 7.2 s on a 1024 px image. Guillaume's reading
of the crops: the gain over a plain resize is not very visible.

## Running the model: `src/sd/Upscaler.{hpp,cpp}`

`sd::upscaleImage(bgr, upscaler, progress, stopToken)` returns the image enlarged by the
model's scale.

- The session is created for the call and released before it returns: nothing of the
  upscaler stays in GPU memory between two uses. Opening it, the choice of GPU or CPU,
  the float type and the image-to-tensor conversion are `sd::SmallModel` and
  `sd::imageToPlanes()` (`src/sd/SmallModel.{hpp,cpp}`), shared with the detectors
  since 2026-12-05; the three upscalers give the same files as before the move.
- CUDA build: on the GPU, with the heuristic cuDNN algorithm search (the default
  exhaustive search takes whatever workspace it likes, and the SD model may still hold
  most of the card). Other builds, DirectML included: on the CPU. DirectML has not been
  tried.
- The input type (fp32 or fp16) is read from the model, as is the real scale (from the
  first tile; a description that says otherwise gets a `[WARN]` line).
- Cancel is checked between tiles; a cancelled call returns an empty image.
- `progress` receives the number of tiles and the count of tiles done.

`sd::upscaleFile(source, output, upscaler, scale, progress, stopToken)` is the Upscale
action on a file:

- **It releases the loaded SD model first** (`sd::releaseLoadedModels`); the next
  generation loads it again. Reason: an SDXL generation alone peaks at 11.9 of the
  12.3 GB of the card (measured with the card otherwise free), so the upscaler has no
  room next to it. An overflow does not fail, it crawls: one upscale after an SDXL
  generation took 296 s instead of 7 to 9 s (that day another program also held 3.3 GB
  of the card). Not measured: whether an SD 1.5 model could stay loaded.
- `scale` below the model's own (2 with a x4 model) shrinks the model's result (area
  resize). The log has two lines then: `Upscale done: N tiles, the model's x4 → ...`
  and `Upscale: reduced to x2 as asked, ...`. In Info the `SIZE` row of an upscaled
  image reads `512 × 768, as generated`; the size of the file is in the `UPSCALE` row.
- The file is read and written through streams (`imdecode` / `imencode`), like the
  pipeline's own save. The result is always a PNG.
- Generation data: a source that has some gives a file with the same data plus an
  `upscale` entry (upscaler id and name, scale applied, source file name, size of the
  saved image; `GenerationRecord::Upscale`, docs/10_pipeline/generation_data.md). The
  `parameters` text gets `Postprocess upscale by` / `Postprocess upscaler`. A source
  without data gives a file without data.
- Stopped: returns false and writes nothing.

Checked on the Linux CUDA build: the 18 results (3 models x 6 images) are the Python
trial's to within 1 level out of 255 (3 for one value of the general model). Tiled against
the whole image in one go (general model, 512 px): mean difference 0.06 level, at most
14, 283 values of 12.6 million above 8; no seam was looked for by eye beyond the crops.

Headless run, to check an upscaler without the window:

```bash
./image_generator --headless-upscale --in FILE --out FILE \
    [--upscaler-dir DIR] [--upscaler ID] [--scale N]
```

`--upscaler-dir` defaults to `upscalers`, `--upscaler` to the app's default
(`realesrgan_x4plus`, or the first file of the folder when that one is missing). It runs
`sd::upscaleFile`, so the output carries the source's generation data.

`--headless-generate ... --then-upscale ID` upscales the image just generated, in the same
process, to `<out>.upscaled.png`: the sequence of the window (generate, then Upscale).

## In the window

- **Button.** `ResultPanel` draws Upscale after Reuse, with a small button beside it that
  switches between x2 and the upscaler's own scale (x4). Greyed out, with the note "No
  upscaler installed", when `upscalerDir` holds no `.onnx`. The choice of scale is not
  saved.
- **Which upscaler.** `config.upscalerId` among the files of `config.upscalerDir`, scanned
  at start and when the settings are saved (with the LoRAs). Both are set in
  `config.json` only: the settings window has no field for them, and there is no choice
  of upscaler in the window yet.
- **Run.** `ImageGeneratorController::launchUpscale` → `GenerationService::runUpscale`, on
  the generation thread: an upscale and a generation can never overlap, and the Generate
  button is busy meanwhile. The LLM is parked as for a generation.
- **Progress.** The generation overlay, titled "Upscaling image...", stage
  `GenerationStage::Upscaling`: "Loading upscaler..." then "Tile n / N"
  (`generationStepTotal` is the number of tiles). Cancel stops between two tiles.
- **Result.** A new file `img_<timestamp>.png` in the output directory, selected when
  done. On an error or a cancel the source image is selected again. Info shows two more
  rows, `UPSCALE` (scale, size, upscaler name) and `FROM` (source file); Reuse puts back
  the settings of the generation, as for the source.

## Hires mode "Upscaler"

A third choice in the hires card, next to Pixel and Latent (`UpscaleMode::Upscaler`). It
is the Pixel route with the upscaler in place of the plain resize: decode the base
image, run the upscaler (x4), shrink the result to the hires size (`INTER_AREA`),
re-encode, second denoising pass. Pixel and Latent are unchanged.

- **Which upscaler.** The configured one (`config.upscalerId`), copied into
  `HiresConfig::upscaler` by the controller; `HiresConfig::upscalerOnCpu` says where it
  runs. `sd::upscaleImage(..., onCpu)` is the same code as the Upscale button.
- **Needs.** A model whose VAE encoder takes any size (the Pixel capability) and an
  installed upscaler. Without the first the button is not drawn and the mode runs as
  Latent; without the second the button is greyed out and the mode runs as Pixel
  (`SettingsPanel::effectiveHiresMode()`, and the same in `jobbuilder::build()`, which `launchGeneration` calls).
- **The SD model stays loaded**, unlike the Upscale button: the upscaler has to fit next
  to it. Before the run, `launchGeneration` asks `gpu::fitsBeside` (card total, minus the
  other programs, minus an estimate for the SD model, minus `vramMb`,
  docs/00_overview/gpu_memory.md). On `No` nothing starts and a question is shown
  (`ChoiceModal`): **Upscaler on the processor**, **Use Pixel this time** (the setting is
  not changed), **Cancel** (Escape is Cancel). The answer starts the generation again
  with that route. Nothing detected, or no `vramMb`: no question, the GPU is used.
- **Progress.** Stage `HiresUpscaling` ("Hi-res upscale..."), between the base pass and
  `HiresDenoising`; no tile count. Cancel stops between two tiles.
- **Generation data.** `hires.mode` is `upscaler`, with `hires.upscaler` (id) and
  `hires.upscalerName`; the `parameters` text says `Hires upscaler: <name>`; Info shows
  `upscaler <name>` in the HIRES row; Reuse selects the mode again. Whether the CPU was
  used is not recorded (the image is the same within rounding).
- **Headless.** `--hires-mode upscaler [--hires-upscaler ID] [--upscaler-dir DIR]
  [--hires-upscaler-cpu]`. No question is asked there. `--hires-upscaler` has the same default
  as `--upscaler`.

Measured on the Linux CUDA build, SD 1.5, 512 px base, hires x2, x4plus (2026-12-04):

| | Upscale step | Whole run | GPU peak |
|---|---|---|---|
| Pixel | - | 122 s | 11.9 GB |
| Upscaler, GPU | 2.7 s (9 tiles) | 122 s | 11.6 GB |
| Upscaler, CPU | 59 s (9 tiles) | not comparable (another program held 4.9 GB) | |

The run is long in every mode because the second pass at 1024 px takes about 8 s per
step with this SD 1.5 model on the 12 GB card; the upscaler adds little to it. GPU and
CPU give the same image (mean difference 0.2 level out of 255). Not run: SDXL with this
mode (on 12 GB it is always the CPU route, about 25 tiles for a 1024 px base, so an
estimated 2 to 3 minutes for the upscale step), anything in the window, anything on
Windows.

## Tiling rules: `src/upscale/UpscalePlan.{hpp,cpp}`

Headless (no SFML, OpenCV or ONNX Runtime), covered by `domain_tests`.

- `scan(dir)` / `describe(file)` / `select(list, id)`: the upscalers of a directory,
  sorted by id; what one says about itself; the one in use.
- `tileStarts(length, tile, overlap)`: tile offsets along one axis. Tiles advance by
  `tile - overlap`; the last one is moved back to end exactly at the image border, so
  every tile is full-size. An image smaller than a tile is one tile of its own size.
- `blendWeights(length, ramp, fadeIn, fadeOut)`: weights of an upscaled tile along one
  axis, rising over `ramp` output pixels (`overlap * scale`) on a side that has a
  neighbour. The 2D weight is the product of the two axes; the result is the weighted
  sum divided by the sum of the weights. Image borders are never faded.
