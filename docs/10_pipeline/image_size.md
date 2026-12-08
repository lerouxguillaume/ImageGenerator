# Image size

The size of a generated image: what can be asked for, the sizes offered by name, the
size of an Edit, and what was measured on a 12 GB card. Built on 2026-12-05.

The rules are headless, in `src/size/ImageSize.{hpp,cpp}` (`imagesize::`), covered by
`domain_tests` (`testImageSize`). The pipeline and the settings panel only call into
them: do not compute a size anywhere else.

---

# What a model can run

A model takes another size than its own when its UNet and VAE decoder were exported
with a free height and width: `hires_capable` in `model.json`, the capability the hires
pass already needs. No re-import for those models. A model exported at a fixed size runs
at its own size only (512 × 512 for SD 1.5, 1024 × 1024 for SDXL).

An Edit (img2img, inpainting) at another size also needs a VAE encoder with a free
size: `pixel_hires_capable`.

---

# The rule (`imagesize::snap`)

- Each side is rounded to the nearest multiple of 64 (the SD 1.5 UNet halves the latent
  three times; 64 serves SDXL too).
- Each side is kept within the family's sides.
- An image with more pixels than the family allows has both sides reduced together, the
  ratio kept as far as the rounding allows.

| | own side | smallest side | longest side | most pixels |
|---|---|---|---|---|
| SD 1.5 | 512 | 256 | 1024 | those of 1024 × 1024 |
| SDXL | 1024 | 512 | 2048 | those of 1536 × 1024 |

The limits are those of the family, not of the card: see "Measured" for what a 12 GB
card does with the large ones.

---

# Named sizes (`imagesize::named`)

The same five names in both families, at about the number of pixels the family was
trained at. The window shows them by their ratio.

| Name | Button | SD 1.5 | SDXL |
|---|---|---|---|
| Square | `1:1` | 512 × 512 | 1024 × 1024 |
| Portrait | `2:3` | 512 × 768 | 832 × 1216 |
| Landscape | `3:2` | 768 × 512 | 1216 × 832 |
| Tall | `9:16` | 448 × 768 | 768 × 1344 |
| Wide | `16:9` | 768 × 448 | 1344 × 768 |

A size kept across a change of model (by hand, a preset, Reuse) follows its name:
Portrait on SD 1.5 becomes Portrait on SDXL (`imagesize::fitFamily`). A size that has no
name (since 2026-12-08; before, it was kept as it was, and 1536 × 1024 on SD 1.5 was cut
side by side to 1024 × 1024, QA pass 20):

- the model changed by hand to the other family: the size goes to the new family's
  scale, half from SDXL to SD 1.5 and double the other way, with its shape, to a size
  that can be run: 1536 × 1024 becomes 768 × 512, 640 × 384 becomes 1280 × 768, 640 × 640
  becomes 1216 × 1216 (1280 × 1280 is over SDXL's pixels). Back again does not give the
  typed size when it landed on a named one (Landscape goes to 1216 × 832);
- the model changed by hand within a family: nothing moves;
- a preset or Reuse, where the family the size came from is not known: kept when the
  model can run it, else brought inside the family's limits with its shape, as an
  Edit's size is (`forSource`): 1536 × 1024 becomes 1024 × 704 on SD 1.5.

---

# In the pipeline (`applyRequestedSize`, `src/sd/SdPipeline.cpp`)

- `GenerationParams::width` / `height`, 0 = the model's own. One side given: the other
  is the model's own.
- A size asked for is run as `imagesize::effective` gives it; the log says so when it
  differs from what was asked (`Size 600x500 asked: run at 576x512 ...`).
- An Edit with no size asked runs at the size of its source, as `imagesize::forSource`
  gives it: the source's own size when it can be run, else the nearest one with the
  source's ratio (`Size: 512x768 (that of the source image)`). So an Edit of a portrait
  image is a portrait image, and an Edit of a hires image keeps the hires size.
- A model that cannot run the size keeps its own, and the log says which part has a
  fixed size.
- The model is loaded and warmed up at its own size whatever the size of the run
  (`modelCfg` in `runPipeline`). Warmed up at 1024 × 1024, the SD 1.5 VAE encoder kept
  memory the steps then lacked: 12 s per step and a decode that did not fit.
- The size is not part of the model cache key: changing it loads nothing.
- The generation data records the size run (`width`, `height`), as before.

Headless: `--width W --height H` on `--headless-generate`.

---

# Hires on a base that is not the model's size

The second pass grows each side by the scale, rounded to 64 and always above the base's
(`imagesize::hiresPassSize`, the one rule of the pipeline and of the window). On SDXL the
scale is also held under the pixels of 1536 × 1536 (`imagesize::hiresScaleAllowed`): 1.5
on the named sizes, about 1.22 on a 1536 × 1024 base. The slider of the HIRES FIX card
ends there (`SettingsPanel::hiresScaleMax`). SD 1.5 has no such ceiling.

With each side rounded on its own, the second pass does not always have the base's
shape: 768 × 512 at 1.2 gives 896 × 640 (1.4 for 1.5), where 1.25 and 1.5 give 960 × 640
and 1152 × 768. The image is not stretched to it (it was until QA pass 17, which saw the
7 % squash): it is enlarged by one factor for both sides, the smallest that covers the
pass's size, and what is over is cut, half on each side (`imagesize::coverOf`; here
960 × 640, then 32 px off the left and the right). So at most half a grid step is lost
on two opposite edges and nothing changes shape. The three modes do it (the latent, the
decoded image, the upscaler's image: `resizeToCover` in `SdHires.cpp`) and so does the
ControlNet's image for that pass (`setControlImage`). A base and a pass of the same
shape, a square one for instance, go through the plain resize as before, pixel for
pixel.

The scale slider moves by 0.05 (`imagesize::kHiresScaleStep`, `hiresSliderScale`; 0.1
until 2026-12-08, which left 1.25 out of reach), from 1 to 2 on SD 1.5 and on SDXL to
what the base allows, brought down to a whole step (`hiresSliderMax`: 1.22 gives
1.20). The sides of the second pass go to multiples of 64, so on a small base two
neighbouring positions can give the same size; the line below says which.

Under the scale slider a line gives the size of the second pass (`Second pass: 768 ×
768`). It becomes a warning, `768 × 1152: slow, may run out of memory`, where the pass
was measured slow or out of memory (`imagesize::hiresPassSlow`), on a detected card of
12 GB or less: on SD 1.5 more pixels than 768 × 768 (0.28 s per step at 768 × 768, 4.5 s
at 640 × 960, see "Open"); on SDXL more than 1152 × 1152 (scale 1.125 ends, 1.25 and
above ran out of memory, and 1536 × 1536 did in QA pass 17). The warning is drawn in the
theme's orange. Nothing is stopped: the run starts as asked. Not covered: a ControlNet,
which makes 768 × 768 slow too on SD 1.5 (docs/10_pipeline/controlnet.md, "Open"); a
card that is not detected. The line is not
drawn in an Edit, where hires is not applied. To loosen or remove once the sessions
give back what they took (`roadmap.md`).

---

# The window (SIZE card)

Between the PROMPT (or EDITING SOURCE) and SAMPLING cards of the settings panel.

- Five buttons, one per named size; the current one is lit.
- Two fields, width × height, for any other size. They are read when they lose the
  focus: Enter, Tab after the height (Tab after the width goes to the height), a click
  elsewhere, or Generate / Ctrl+Enter. Escape forgets what was typed. What is read goes
  through `imagesize::snap`, and the fields then show the size as it will run. A field
  that holds no number keeps its old value.
- On the right: the name of the size, or `Custom`.
- In Edit the card is one line, `512 × 768, from the source image`: the source decides
  (`SettingsPanel::editSourceSize`, set by the controller when Edit is clicked).
- On a model exported at a fixed size the card is one line, `512 × 512 only (re-import
  for other sizes)`.

`SettingsPanel::runSize()` is the size a run started now would have; the ControlNet
preview is made at that size. Presets and Reuse carry the size (they did before; it was
not run).

---

# Measured (2026-12-05, Linux CUDA, 12 GB card, 20 steps, one run each)

SD 1.5 (`perfectdeliberate_v5SD15`), a fresh process per run:

| Size | per step | decode | card at its peak |
|---|---|---|---|
| 512 × 768, 768 × 512 | 0.13 s | 0.25 s | 8.9 GB |
| 448 × 768, 768 × 448 | 0.11 s | 0.2 s | 5.8 GB |
| 768 × 768 | 0.23 s | 2.4 s | full |
| 1024 × 576 | 0.25 s | 9.0 s | full |
| 1024 × 1024 | 1.6 s | 16 s | full |

SDXL (`juggernautXL_ragnarokBy`):

| Size | per step | decode | card at its peak |
|---|---|---|---|
| 832 × 1216 | 0.36 s | 0.4 s | full |
| 1344 × 768 | 0.38 s | 0.4 s | full |
| 1536 × 1024 | 0.66 s | 10 s | full |

Also run on SD 1.5: an Edit of a 512 × 768 image (a 512 × 768 image, 5 s), the canny
ControlNet at 768 × 448 (0.19 s per step). The SD 1.5 and SDXL goldens match exactly
(the model's own size is not touched).

# Open

- Hires on a base that is not square runs out of GPU memory on SD 1.5 at 12 GB: 512 × 768
  at scale 1.5 (768 × 1152) fails at the decode after a second pass at 9 s per step, in
  Pixel and in Latent mode; at 1.25 (640 × 960) it works at 4.5 s per step. The square
  base at scale 2 (1024 × 1024) works at 7 s per step. A plain run at 1024 × 1024 is at
  1.6 s per step: the second pass is slower than a run at its size from the start, the
  memory taken by the base pass is not reused. Those are the figures of 2026-12-05;
  since the shared pool and its give-back (2026-12-07) these passes end, and only the
  first large one of a process is slow, a spill the driver chooses
  (docs/00_overview/gpu_memory.md; `roadmap.md`, "GPU memory: sessions that give back
  what they took"). The line under the scale
  slider warns of these sizes (above); nothing stops the run.
- SDXL: hires on a base that is not square, a ControlNet at such a size, and an Edit at
  the source's size were not run.
- Nothing of this has run on Windows.
