# Golden-run regression harness

`scripts/golden/golden_harness.sh` is the bit-for-bit regression net for the SD
pipeline. It drives the app's headless generation mode with fixed, scripted
parameters and hash-compares the PNG outputs of two builds, so a refactor that is
meant to be output-preserving can be *proven* so.

It is a **manually-run developer tool** — not invoked by the app, the import
pipeline, or CI. It needs a built binary (`build/image_generator`) and at least
one imported model (auto-detected from `models/imported/registry.json`, or passed
with `--model`).

---

# What it protects

The pipeline is expected to be deterministic on a given execution provider. The
harness catches any change that silently perturbs output: scheduler math, latent
init, CFG, the img2img encode path, or the hires second pass.

---

# Modes

```bash
scripts/golden/golden_harness.sh <mode> [--model DIR] [--bin PATH] [--lora FILE] \
    [--mode exact|tolerance] [--tol N] [--max-frac F] [--hires-scale S]
```

| Mode | What it does |
|---|---|
| `determinism` | Runs the same inputs twice and checks the two PNGs are byte-identical. **Run this first** — it tells you whether this machine/EP is bit-deterministic at all, i.e. whether to use `exact` or `tolerance` compare. |
| `capture` | Generates the golden combos and writes them to `goldens/<model folder name>/` plus a `hashes.txt` manifest. Capture from a build made **before** the change under test. |
| `verify` | Re-runs the combos on the current build and compares against the goldens (PNG byte/tolerance compare when the PNG is present, else the committed `hashes.txt`). Non-zero exit on any mismatch. |
| `hires-repro` | Same seed + hires ON, twice → must be byte-identical (hires reproducibility). |
| `cancel-restore` | Cancels mid-hires-pass, then generates native in the **same process** and compares against the `c1` golden — proves a cancel in the hires pass leaves nothing behind for the next generation. |

The combos cover txt2img (×2), a multi-image seed-sequence batch, and img2img
(init is a freshly-generated output, so the whole chain reproduces from scratch).
With `--lora FILE` a fifth combo (`c5`) runs the first prompt with that LoRA at scale
0.8; without it `c5` is neither run nor expected, and a `capture` writes a manifest
without it.

Each model has its own golden set, in `goldens/<model folder name>/`, so the same
commands work for an SD 1.5 and an SDXL model.

---

# Cross-machine truth: `hashes.txt`

Golden PNGs are large and machine-specific, so they are **gitignored**
(`goldens/.gitignore` commits only `hashes.txt`). The committed
`goldens/<model folder name>/hashes.txt` sha256 manifest is what makes goldens verifiable on a
different machine: `verify` falls back to it when the PNG itself isn't present.

If a machine is **not** bit-deterministic (`determinism` reports so), use
`--mode tolerance` — the shell driver byte-compares with `cmp`, and only then
delegates to `compare.py` for a documented per-pixel tolerance.

---

# Where the committed goldens come from

The two committed manifests were captured on 2026-12-03 from the Linux CUDA build under
WSL2 (RTX 4070, ONNX Runtime 1.24.4, CUDA 12.9, cuDNN 9). On that setup `determinism`
passes for both models, so the compare mode is `exact`.

| Model (`--model`) | Type | LoRA used for `c5` (`--lora`) | A `verify` takes about |
|---|---|---|---|
| `perfectdeliberate_v5SD15` | SD 1.5 | `goblin_v0.1a.safetensors` | under a minute |
| `juggernautXL_ragnarokBy` | SDXL | `JesscaTG_Style_IL.safetensors` | 5 min |

The SD 1.5 manifest was re-captured the same day from a re-import of that model with the
UNet traced in fp32 and converted to fp16 (docs/50_export/export_overview.md): an export
made before that change gives other bytes.
Both manifests were captured again after the padding mask of the text encoders was
removed (docs/10_pipeline/pipeline_orchestration.md): a build from before that change
gives other bytes on every combo.
The SDXL manifest was captured once more after the second text encoder's padding
token was corrected (id 0).
The models and LoRAs are not in the repository; on the dev box they are in `~/sd_models/`
and `~/sd_models/lora/`. A manifest only means something for its own model and LoRA file.
`hires-repro` and `cancel-restore` pass on the SD 1.5 model at the default hires scale
(1.5). On the SDXL model a 12 GB card needs `--hires-scale 1.125` (1152x1152): both pass
there, and the cancel really lands inside the hires pass (checked 2026-12-03). At 1.5
(1536x1536) the hires pass runs out of GPU memory in the VAE encoder, at 1.25 in the
final VAE decode, after a hires pass at 5 to 10 s/step; `cancel-restore` then "passes"
without testing a cancel, because its first pass ends on that error before the cancel
point and the native follow-up matches `c1`.
Most of the SDXL time is the LoRA combo: merging the LoRA into the UNet on the CPU takes
about three minutes.

```bash
cmake -B build-cuda -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=ON -DBUILD_TESTS=OFF \
      -DONNXRUNTIME_ROOT=~/libs/onnxruntime/onnxruntime-linux-x64-gpu-1.24.4
cmake --build build-cuda
scripts/golden/golden_harness.sh verify \
    --bin build-cuda/image_generator --model ~/sd_models/perfectdeliberate_v5SD15 \
    --lora ~/sd_models/lora/goblin_v0.1a.safetensors
```

Whether the Windows CUDA build produces the same bytes has not been checked. Until one
`verify` has run there, a hash mismatch on Windows says nothing about the code.

The harness relies on the exit code of the headless run. `main()` releases the cached
model before returning (`releaseModelBeforeExit` in `src/main.cpp`): left to static
destruction, the sessions are freed after the CUDA runtime has shut down, ONNX Runtime
throws `CUDA failure 4: driver shutting down`, and a successful run exits with code 1.

When a run fails, the harness prints the last `ERROR` lines and the path of a kept copy
of its log (`golden_harness_failed_*.log` in the temp directory).

---

# Headless flags

The combos are expressed as flags on the binary (`--headless-generate --prompt
--neg --seed --steps --sampler --schedule --guidance --images --init --strength --mask --lora --lora-scale --hires --hires-scale
--hires-strength --cancel-after-steps --no-generation-data --out`), parsed in `src/main.cpp` /
`src/headless/GoldenRun.cpp`. The harness is the canonical caller of that mode. The
reading of the command line (a flag's value, a flag with two names, a flag given twice,
`--seed`) is in `src/headless/HeadlessArgs.hpp`; the settings taken from an image are
`sd::applyRecord` (`src/sd/RecordParams.hpp`), which the window's Detail uses too. Both are
covered by `domain_tests`.

The file a mode reads is `--in` or `--input`, the one it writes `--out` or `--output`,
in every mode (`--headless-generate` writes; `--headless-upscale`, `--headless-canny`,
`--headless-detect` and `--headless-detail` read and write). Giving both names of one flag
stops the run. `--headless-detail` is described in docs/10_pipeline/detailer.md.

`--from-image FILE` starts a `--headless-generate` from the settings saved in that image
(docs/10_pipeline/generation_data.md), as the Reuse button does in the window. Alone it
is meant to make the same image again; every other flag still applies and wins, and
`--seed +N` counts from the image's seed (`--seed N` is a plain seed, as before).
`--no-hires` turns off a hires pass the image had. Taken from the image: the two
compiled prompts, seed, steps, the guidance values, the size, the hires settings, the
strength of an Edit, the settings of a ControlNet. The files are recorded by name only,
so they are looked for, and a missing one stops the run before anything is loaded:

- the model: by its id in `models/imported/registry.json`, then as a folder of
  `models/imported/`; otherwise `--model` has to be given;
- the LoRAs: in `--lora-dir` (default `loras`); `--lora` replaces them;
- the source image of an Edit: `--init` has to be given. The mask of an inpainting run
  is not recorded: without `--mask` the whole image is regenerated, and a line says so;
- a ControlNet: by its id in `controlnets/`, or `--controlnet`; its image has to be
  given with `--control-image`.

For an image made by the Upscale button the settings are those of its source image: the
run makes that source again. Checked on 2026-12-05 on the CPU build, without a model:
the settings are read from an image of the share (seed 1234, `--seed +1` runs 1235) and
the messages above; then on the Linux CUDA build with `perfectdeliberate_v5SD15`, an
image made headless with a LoRA at 0.6, hires 1.25 in latent mode and a CFG rescale:
`--from-image` alone gives the same file, byte for byte, and `--seed +1 --no-hires`
gives the next seed at 512 px with the LoRA, its data holding the prompt as typed. Not
checked: an image made in the window (its model is found through the registry), SDXL,
an Edit, a ControlNet.

A headless run writes the generation data into the PNG, as the app does
(docs/10_pipeline/generation_data.md), with the model's folder name as its id and name
(since 2026-12-04; before, only with `--generation-data`, which is still accepted).
`--no-generation-data` leaves it out. The harness always passes it: its files carry no
text chunk, which is what keeps them comparable byte for byte with the goldens.

`--mask FILE` with `--init` regenerates only the white area of the mask
(docs/10_pipeline/inpainting.md); `--mask-fill` and `--mask-feather` are described
there, and `--extend left=256,right=128`, which extends the `--init` image and draws
what is added (outpainting). No golden uses them.

`--contact-sheet` with `--images` above 1 also writes the images side by side in
`<out>_sheet.png`; `--headless-sheet --in FILE FILE ... --out FILE` makes such a sheet
from any images (docs/10_pipeline/contact_sheet.md).

`--headless-recolour --in FILE --mask FILE --colour RRGGBB --out FILE` gives the white
area of the mask a new colour (docs/10_pipeline/recolour.md).

`--headless-info FILE [--chain]` prints the generation data of an image, and with
`--chain` the images it was made from (docs/10_pipeline/generation_data.md).

`--lora PATH` applies one LoRA at `--lora-scale` (default 1.0). The headless path applies
it as given: it does not read the model's `lora_compatible` capability the way the GUI
does.

A value flag with no value (last argument, or followed by another `--flag`) stops the run
before anything is loaded: `headless-generate: missing value for --neg`, exit code 1.
PowerShell drops an empty `""` argument, so leave `--neg` out for an empty negative.

---

# One image against PyTorch: `scripts/golden/pytorch_reference.py`

The harness compares the app with itself. This script compares it with PyTorch: the
original checkpoint (and optionally a ControlNet) in diffusers, fp32 on the CPU, with
the app's sampler written out in Python (its noise levels, DPM++ 2M, timesteps,
guidance, noise source, and the text from the second-to-last layer of CLIP, as the
app's export does). The same seed gives the same starting noise, so the two images are
compared pixel by pixel; `--compare <app image>` prints the difference.

- SDXL has its own script, `scripts/golden/pytorch_reference_sdxl.py` (same sampler
  and comparison, the two text encoders, 1024 px): about 12 GB of memory and 5 minutes
  for 10 steps, to run alone under a memory watchdog. Its first results, far from the
  app's image with and without ControlNet, are in docs/10_pipeline/controlnet.md, "SDXL".
- `--sampler euler [--schedule normal|karras]`: the steps are then taken by diffusers'
  own Euler scheduler in place of the app's sampler written out, a check of the app's
  Euler and of its two schedules against another implementation
  (docs/10_pipeline/scheduler.md, "Checked").
- Run by hand with the import venv's Python; one to two minutes. Not part of the
  harness, and no golden is kept: the result depends on fp16 against fp32.
- SD 1.5, txt2img, 512 x 512, a prompt of one chunk. It needs the checkpoint the app's
  model was imported from.
- `scripts/golden/control/house_edges.png` is the control image used for the ControlNet
  comparison.
- Measured on 2026-12-04 (`dreamshaper_8`, seed 11, 20 steps, guidance 7.5): mean
  difference 0.76 / 255 without ControlNet, 0.63 with the canny ControlNet
  (docs/10_pipeline/controlnet.md).
- When the two differ a lot, compare the `lat[...] mean=` of each step in its output
  with the app's log: the step where they part says where to look. A reference that
  takes the text from the last layer of CLIP, for instance, differs from the first step
  (mean difference about 20 / 255).

