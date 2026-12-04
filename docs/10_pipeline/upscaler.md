# Image upscaler

A small dedicated model (Real-ESRGAN family) that enlarges a finished image 4x, run in
tiles. Status, 2026-12-04: the files, the config entry and the headless rules exist and
are tested; **nothing runs a model yet** (no `Upscaler` class, no button, no hires mode).
The plan for those is in `roadmap.md`.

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

Trial run of 2026-12-04 (Python, CPU, 12 threads, six gallery images): 8 s / 35 s / 103
to 116 s for a 1024 px image with general / anime / x4plus, 1.1 to 2.9 GB of memory.
GPU time and VRAM are not measured. Guillaume's reading of the crops: the gain over a
plain resize is not very visible.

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
