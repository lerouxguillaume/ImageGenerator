# Image upscaler

A small dedicated model (Real-ESRGAN family) that enlarges a finished image 4x, run in
tiles. Status, 2026-12-04: the files, the config entry, the tiling rules and the code
that runs the model exist, and a headless flag runs it. **The window does not use it
yet** (no button, no hires mode); the plan for those is in `roadmap.md`.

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
    "source": "https://...",
    "license": "BSD-3-Clause (Real-ESRGAN)"
}
```

Without the file, or for a field that is missing, of the wrong type or out of range
(`scale` 1 to 8, `tile` 32 to 2048, `overlap` under half a tile), the defaults apply:
name = id, scale 4, tile 256, overlap 16. The tags and the description are there to help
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

Loading the model adds 0.3 to 0.6 s. Guillaume's reading of the crops: the gain over a
plain resize is not very visible.

## Running the model: `src/portraits/sd/Upscaler.{hpp,cpp}`

`sd::upscaleImage(bgr, upscaler, progress, stopToken)` returns the image enlarged by the
model's scale.

- The session is created for the call and released before it returns: nothing of the
  upscaler stays in GPU memory between two uses.
- CUDA build: on the GPU, with the heuristic cuDNN algorithm search (the default
  exhaustive search takes whatever workspace it likes, and the SD model may still hold
  most of the card). Other builds, DirectML included: on the CPU. DirectML has not been
  tried.
- The input type (fp32 or fp16) is read from the model, as is the real scale (from the
  first tile; a description that says otherwise gets a `[WARN]` line).
- Cancel is checked between tiles; a cancelled call returns an empty image.
- `progress` receives the number of tiles and the count of tiles done.
- Not known yet: whether the 2.3 GB fit next to a loaded SDXL model on the 12 GB card.
  To measure when the window uses it.

Checked on the Linux CUDA build: the 18 results (3 models x 6 images) are the Python
trial's to within 1 level out of 255 (3 for one value of the general model). Tiled against
the whole image in one go (general model, 512 px): mean difference 0.06 level, at most
14, 283 values of 12.6 million above 8; no seam was looked for by eye beyond the crops.

Headless run, to check an upscaler without the window:

```bash
./image_generator --headless-upscale --in FILE --out FILE \
    [--upscaler-dir DIR] [--upscaler ID] [--scale N]
```

`--upscaler-dir` defaults to `upscalers`, `--upscaler` to the first file of it. `--scale`
below the model's own (2 with a x4 model) shrinks the result (area resize). The output
carries no generation data.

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
