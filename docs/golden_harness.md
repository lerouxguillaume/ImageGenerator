# Golden-run regression harness

`scripts/golden/golden_harness.sh` is the bit-for-bit regression net for the SD
pipeline. It drives the app's `generate` command with fixed, scripted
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
    [--mode exact|tolerance] [--tol N] [--max-frac F] [--hires-scale S] \
    [--controlnets-dir DIR] [--upscalers-dir DIR] [--detectors-dir DIR]
```

| Mode | What it does |
|---|---|
| `determinism` | Runs the same inputs twice and checks the two PNGs are byte-identical. **Run this first** — it tells you whether this machine/EP is bit-deterministic at all, i.e. whether to use `exact` or `tolerance` compare. |
| `capture` | Generates the golden combos and writes them to `goldens/<model folder name>/` plus a `hashes.txt` manifest. Capture from a build made **before** the change under test. |
| `verify` | Re-runs the combos on the current build and compares against the goldens (PNG byte/tolerance compare when the PNG is present, else the committed `hashes.txt`). Non-zero exit on any mismatch. |
| `capture-features` | Generates the feature combos (below) into the same folder, with their own manifest, `hashes_features.txt`. `capture` and `hashes.txt` are not touched. |
| `verify-features` | Re-runs the feature combos and compares them, as `verify` does. |
| `verify-all` | `verify`, then `verify-features`; both are run even when the first has a mismatch. |
| `hires-repro` | Same seed + hires ON, twice → must be byte-identical (hires reproducibility). |
| `cancel-restore` | Cancels mid-hires-pass, then generates native in the **same process** and compares against the `c1` golden — proves a cancel in the hires pass leaves nothing behind for the next generation. |

The combos cover txt2img (×2), a multi-image seed-sequence batch, and img2img
(init is a freshly-generated output, so the whole chain reproduces from scratch).
With `--lora FILE` a fifth combo (`c5`) runs the first prompt with that LoRA at scale
0.8; without it `c5` is neither run nor expected, and a `capture` writes a manifest
without it.

Each model has its own golden set, in `goldens/<model folder name>/`, so the same
commands work for an SD 1.5 and an SDXL model.

## The feature combos

A second set, one combo per feature the first set does not run, so that a mismatch
names its feature. `verify` stays the quick check after a change; `verify-all` is for a
change that can reach one of these.

| Combo | What it runs |
|---|---|
| `f_euler`, `f_euler_a` | Euler with the normal schedule; Euler a with `sgm_uniform` |
| `f_rescale` | CFG 9 with a CFG rescale of 0.7 |
| `f_wide` | a size that is not the family's square (768 × 512, SDXL 1216 × 832) |
| `f_region` | two regions and a base weight |
| `f_inpaint`, `f_inpaint_noise` | a mask with the default fill; with the noise fill and a soft edge |
| `f_outpaint` | `--extend` on the left and the right (a quarter of the size each) |
| `f_hires_pixel`, `f_hires_latent`, `f_hires_upscaler` | the three ways the hires pass enlarges |
| `f_sheet_sheet` | the contact sheet of a batch of two |
| `f_upscale` | the `upscale` command (`realesr_general_x4`) |
| `f_recolour` | the `recolour` command (no model runs) |
| `f_canny`, `f_canny_photo` | a ControlNet on a ready edge image; on a photo with `--control-canny` |
| `f_pose`, `f_depth` | a ControlNet with `--control-pose` and `--control-depth` on the test photo |
| `f_detail` | the `detail` command on a generated knight (one face found and redrawn) |

- What depends on the family is chosen from the model's `model.json`: the sizes, the
  hires scale (1.5; SDXL 1.125, the 12 GB limit below; `--hires-scale` wins) and the
  ControlNets by the names of their folders (`control_v11p_sd15_canny`,
  `control_v11p_sd15_openpose`, `control_v11f1p_sd15_depth`; `control_sdxl_canny_mid`,
  `control_sdxl_openpose`, `control_sdxl_depth_mid`).
- The folders: `--controlnets-dir` (`~/sd_models/controlnet`), `--upscalers-dir`
  (`build-cuda/upscalers`), `--detectors-dir` (`build-cuda/detectors`). A combo whose
  ControlNet, upscaler or detectors are not there is skipped with a `SKIPPED:` line,
  and `verify-features` then says which goldens of the manifest it did not run.
- The control images and the masks are in `scripts/golden/control/`, the photo is the
  one of the `detect` mode.
- `f_pose`, `f_depth` and `f_detail` run a detector on the CPU: their bytes hold on
  one machine and may differ on another (the `detect` mode compares the detectors
  themselves within a tolerance for that reason).
- `f_detail`'s source is the one image written with its generation data (Detail reads
  its settings there). That data holds names and settings, no date and no path, so
  the two files still compare byte for byte.
- Captured on 2026-12-11 (Linux CUDA, ONNX Runtime 1.32.0, the two models of the
  table below), each capture followed by a `verify-features`: the 19 combos give the
  same bytes twice on both models. A capture or a verify takes 1 min 20 s on the
  SD 1.5 model and 4 min on the SDXL one.
- `c4`, `f_inpaint`, `f_inpaint_noise`, `f_outpaint`, `f_detail` and `f_recolour` were
  captured again on 2026-12-17: the noise of an Edit comes from its seed and its source
  (`sd::editNoiseSeed`), and Recolour computes its colours in another way (`8b8ab09`).
  A build from before gives other bytes on these, the same on the others.
- The goldens say that an image did not change, not that it is good. Seen in the
  captured images and left as they are: `f_rescale` is harsher than the plain run on
  both models, the SDXL `f_pose` has a green halo round the helmet, and the default
  fill of `f_inpaint` draws little of the scarf it is asked for.
- Still not covered: the LCM sampler, a LoRA together with a ControlNet or a hires
  pass, `--then-upscale`, outpainting at the top or the bottom, the hands of Detail,
  and the Windows build's bytes.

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

The two committed manifests were captured on 2026-12-08 from the Linux CUDA build under
WSL2 (RTX 4070 SUPER, ONNX Runtime 1.32.0, CUDA 12.9, cuDNN 9). The build went to the
`gpu_cuda13` package on CUDA 13.5.1 the same day: `verify` passes on both models in exact
mode, so the CUDA line changes no byte and the manifests stand. On that setup
`determinism` passes, so the compare mode is `exact`. **A manifest belongs to one
version of ONNX Runtime**: a build against another version gives other bytes on every
combo (see "The runtime changed" below).

| Model (`--model`) | Type | LoRA used for `c5` (`--lora`) | A `verify` takes about |
|---|---|---|---|
| `perfectdeliberate_v5SD15` | SD 1.5 | `goblin_v0.1a.safetensors` | under a minute |
| `juggernautXL_ragnarokBy` | SDXL | `JesscaTG_Style_IL.safetensors` | 5 min |

The SD 1.5 manifest was re-captured the same day from a re-import of that model with the
UNet traced in fp32 and converted to fp16: an export
made before that change gives other bytes.
Both manifests were captured again after the padding mask of the text encoders was
removed: a build from before that change
gives other bytes on every combo.
The SDXL manifest was captured once more after the second text encoder's padding
token was corrected (id 0).
Both manifests were captured again when the Linux builds went from ONNX Runtime 1.24.4
to 1.32.0 (2026-12-08); the images of the 1.24.4 manifests are kept on the dev box in
`~/sd_models/goldens_ort_1.24.4/`.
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

## The runtime changed: 1.24.4 to 1.32.0 (2026-12-08)

Measured on the same commit, the two runtimes side by side, the five combos of each model
(no code changed but the telemetry switch, docs/build_system.md):

| | 1.24.4 | 1.32.0 |
|---|---|---|
| SD 1.5 against the 1.24.4 goldens | the same bytes, 6 of 6 | all differ: 1.2 to 3.8 on 255 (mean), 3 to 13 % of the pixels off by more than 8 |
| SDXL against the 1.24.4 goldens | the same bytes, 6 of 6 | all differ: 1.3 to 12.9 on 255, 2 to 51 % of the pixels off by more than 8 |
| Time per step, SD 1.5 / SDXL | 92 ms / 359 ms | 89 ms / 359 ms |
| Peak of the card, SD 1.5 / SDXL | 4.7 GB / 11.84 GB | 4.7 GB / 11.87 GB |
| Peak of the app's memory, SDXL with a LoRA | 9.45 GB | 9.47 GB |

The images are the same pictures (composition, colours); fur and bark are drawn
differently, which is the 12 on 255 of the SDXL fox. The two runs part at the first UNet
call (the fourth digit of the latent's mean after step 1) and the difference compounds.
Against PyTorch (`pytorch_reference.py`, the SD 1.5 fox of `c1`, 12 steps): 1.24.4 is at
1.89 on 255 (96.8 % of the pixels within 8), 1.32.0 at 1.21 (98.8 %). One image, one
model; SDXL was not compared. With 1.32.0 `verify`, `hires-repro` and `cancel-restore`
pass on both models (SDXL at `--hires-scale 1.125`). The UNet of SDXL loaded in 2.5 s
against 10.9 s, not measured cleanly (1.32.0 ran second, the files already read once).
A ControlNet, the regions, the detectors and the upscaler were first run with 1.32.0 by
the feature combos (2026-12-11); they were never compared with 1.24.4.

```bash
cmake --preset cuda -DBUILD_TESTS=OFF
cmake --build --preset cuda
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

# The command line

`image_generator COMMAND [flags]` runs one command without the window; `image_generator
help` lists the commands and `image_generator help COMMAND` the flags of one. Until
2026-12-10 the commands were flags (`generate`, `train list`...)
with one list of flags for all of them; a command line of before is refused with a
message that says so.

The combos are expressed as flags of the `generate` command (`generate --model-dir
--prompt --neg --seed --steps --sampler --schedule --guidance --images --init --strength
--mask --lora-file --lora-scale --hires --hires-scale --hires-strength
--debug-cancel-after-steps --no-generation-data --out`). The harness is the canonical
caller of that command. The commands and the flags of each are one table,
`src/headless/CommandLine.hpp`, which the check of a command line and the help both
read; the reading of a value (a flag given twice, `--seed`) is in
`src/headless/HeadlessArgs.hpp`; the settings taken from an image are `sd::applyRecord`
(`src/sd/core/RecordParams.hpp`), which the window's Detail uses too. All are covered by
`domain_tests`. `generate`'s flags are turned into a `jobbuilder::Request` by
`src/headless/GenerateFlags.cpp` and its job is built by `jobbuilder::build()`, as the
window's is (a domain test checks the two give the same job): a change to a rule of
`build()` or of the prompt's compile (`prompt::compileForRun`) can change a golden's
bytes, and is checked with a `verify`. What a command does is in the
`src/headless/Headless*.cpp` files (`generate` and `sequence` in `HeadlessGenerate.cpp`);
the dispatch is `CommandLineMain.cpp`.

A flag that is only for the harness or an investigation is named `--debug-...`
(`--debug-cancel-after-steps`, `--debug-save-latent`, `--debug-save-cond`): the help
leaves it out, and this file is where it is described. It observes or stops the real
run; it is no other code path. The command `window` has two, for a start nobody
watches (under Xephyr, through WMI on Windows): `--debug-shot FILE` saves the window's
picture 400 ms after its first frame, `--debug-exit-after MS` closes it (exit code 3
when no frame was drawn by then), and `--debug-seed N` is the seed of every generation
of the window, which has no seed field: with it, the texts of a golden typed in the
two fields and the model's steps and guidance in a scratch `config.json`, the window's
image has the golden's pixels (the file differs: it carries its generation data).
`--debug-press NAME@MS` asks for a command the assistant's way that long after the
first frame, by its id, which is its control's name (`create.generate@9000`,
`create.cancel`, `frame.activity`, the button of the Activity panel; `nav.create`,
`nav.train`, `nav.library`, `nav.models`, `nav.settings`, the icon bar's screens,
`nav.assistant` and `assistant.hide`, the assistant's panel; `frame.search`, the search
of the top bar): its screen is shown when
another is, its control is shown pressed and tagged for 700 ms, then the command runs.
The log has `Command: create.generate (assistant)`, as it has `(user)` for a click; a
command not offered is `refused:` with why (Generate with no word in the prompt
field: `Type a prompt first.`, so a run needs its `--debug-type` before), and a press
nothing answers is a `WARN` line.
`--debug-type NAME=TEXT@MS`, once per field (`create.prompt`, `create.negative`), types
a text into a named field the same way, a character every 25 ms, in place of what it
holds: with it a run of the window needs no simulated keys, so it can be started
through WMI on Windows. One thing at a time: a press asked while a field fills is
refused with a `WARN` line, so leave the typing its time. `--debug-drop FILE` shows a
file at the first frame as if it had been dropped on the image (the command
`create.image`). `--debug-busy-card` takes the graphics card as in use by other
programs, in any build, to see the question before a run. `--debug-components`
shows the page of the design system in place of the app's: every component in each of
its looks, live (its samples are controls without a command: the hand's press of one
fires its own click; a state under the mouse is seen with the mouse; the hand presses
`components.plain`, `.primary`, `.danger`, `.ghost`, `.large`, `.cancel`, `.icon`,
`.chip`, `.segment.0` and `.segment.1`, `.count`, `.opener` (which opens a menu, whose rows are
`components.menu.0` to `.2` while it is open), and types into `components.field`,
`components.line` and `components.slider` (the slider's field: the value is taken when
the typing ends); `components.off` is not offered and answers nothing). The log's `Window:` lines say the Qt version, what
draws the window and the time to the first frame.

The model is `--model ID`, a model of the app's list by its id, or `--model-dir DIR`, a
folder that need not be in the list: the harness and the sequence files give a folder.
A LoRA and a ControlNet are named the same two ways (`--lora NAME` / `--lora-file
FILE`, `--controlnet NAME` / `--controlnet-dir DIR`), and the harness gives the path.

**The settings.** A command reads the app's `config.json`: the folders, the upscaler
chosen, the steps and the CFG scale of the model when the flag is left out, the model's
quality boosters added to `--prompt` (`src/headless/CommandSettings.hpp`; a flag wins
over the settings, the settings over the built-in value). A golden must not depend on
the `config.json` that sits next to the binary: the harness and `sequence.sh` pass
`--no-config`, which reads no file and takes the built-in values. A run made by hand to
be compared with a golden or with the reference needs it too.

The file a command reads is `--in`, the one it writes `--out`, in every command
(`generate` writes; `upscale`, `canny`, `detect` and `detail` read and write).

`--from-image FILE` starts a `generate` from the settings saved in that image,
as the Reuse button does in the window. Alone it
is meant to make the same image again; every other flag still applies and wins, and
`--seed +N` counts from the image's seed (`--seed N` is a plain seed, as before).
`--no-hires` turns off a hires pass the image had. Taken from the image: the two
compiled prompts, seed, steps, the guidance values, the size, the hires settings, the
strength of an Edit, the settings of a ControlNet. The files are recorded by name only,
so they are looked for, and a missing one stops the run before anything is loaded:

- the model: by its id in `models/imported/registry.json`, then as a folder of
  `models/imported/`; otherwise `--model` has to be given;
- the LoRAs: in the LoRA folder (`--loras-dir`); `--lora` or `--lora-file` replaces them;
- the source image of an Edit: `--init` has to be given. The mask of an inpainting run
  is not recorded: without `--mask` the whole image is regenerated, and a line says so;
- a ControlNet: by its id in the ControlNet folder (`--controlnets-dir`), or
  `--controlnet-dir`; its image has to be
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

A headless run writes the generation data into the PNG, as the app does,
with the model's id and name when it is given with `--model`, and the folder's name
for both with `--model-dir` (since 2026-12-04; before, only with `--generation-data`).
`--no-generation-data` leaves it out. The harness always passes it: its files carry no
text chunk, which is what keeps them comparable byte for byte with the goldens.

`--mask FILE` with `--init` regenerates only the white area of the mask;
`--mask-fill` and `--mask-feather` are described
there, and `--extend left=256,right=128`, which extends the `--init` image and draws
what is added (outpainting). The feature combos use them.

`--debug-save-latent FILE` also writes the latent the image is decoded from, as a
NumPy file: float32, shape (1, 4, h, w), in the sampler's scale, before the VAE's
scaling factor (`DebugDumps` in `GenerationParams.hpp`, written by `SdPipeline.cpp`). It is what locates a gap
with PyTorch: the reference script has `--save-latent`, and `--load-latent FILE`, which
decodes a given latent with its fp32 VAE alone (last section). `--debug-save-cond PREFIX`
writes what the UNet is given for the text: `PREFIX.cond.npy` and
`PREFIX.uncond.npy` (1, 77, dim), and on SDXL `PREFIX.pool.npy` and
`PREFIX.unpool.npy` (1, 1280); the reference script's `--save-cond` writes the same
four and stops before the UNet (a light run).

`--contact-sheet` with `--images` above 1 also writes the images side by side in
`<out>_sheet.png`; `sheet --in FILE FILE ... --out FILE` makes such a sheet
from any images.

`recolour --in FILE --mask FILE --colour RRGGBB --out FILE` gives the white
area of the mask a new colour.

`info FILE [--chain]` prints the generation data of an image, and with
`--chain` the images it was made from.

`--lora NAME` or `--lora-file PATH` applies one LoRA at `--lora-scale` (default 1.0). A command applies
it as given: it does not read the model's `lora_compatible` capability the way the GUI
does.

A value flag with no value (last argument, or followed by another `--flag`) stops the run
before anything is loaded: `bad command line: missing value for --neg`, exit code 1.
PowerShell drops an empty `""` argument, so leave `--neg` out for an empty negative.

A flag the command does not have stops the run the same way: `bad command line: unknown
flag --cfg for generate`, exit code 1, followed by the help line to type
(`requireKnownFlags`, `src/headless/CommandLine.hpp`; in a sequence file the line's
number is given). Each command has its own flags: a flag of another command is refused
too, and a flag added to a command goes in its table with its help line. Before
2026-12-08 an unknown flag was passed over without a word, and until 2026-12-10 a flag
of another command still was.

A word that is the value of no flag stops the run too, by the same function: `bad
command line: unexpected word "stone" after --prompt a: a value with spaces needs
quotes`. The table gives for each flag how many values it takes (`FlagValues`: none
for a switch such as `--hires`, one, several for the `--in` of `sheet`), and a word
beyond that number, or before any flag, is refused. The word that follows `info`,
`python-env`, `sequence` and `train delete` is the command's own.
Before, such a word was passed over: in QA pass 25 a script lost the quotes of
`--prompt "a stone house by a lake"`, the run used the prompt `a`, and its image (a
portrait) was first taken for a fault of SDXL on the CPU.

---

# Several runs in one process: `sequence`

A `generate` makes one run and exits, so it never shows what a run does to the
next one in the same app (the GPU memory a session keeps: `backlog.md` at `218c65f`, High item;
`roadmap.md`, "GPU memory: sessions that give back what they took"). This command makes
several runs in one process, the model cache shared, as in the window. It changes nothing
in the pipeline: it only times it.

```bash
image_generator sequence FILE [--repeat N] [--out-dir DIR]
scripts/golden/sequence.sh FILE --model DIR [--sessions N] [--bin PATH] \
    [--controlnets-dir DIR] [--detectors-dir DIR] [--repeat N] [--out DIR]
```

- FILE has one run per line, written with the flags of `generate` and quoted
  as in a shell (`"..."`, `'...'`); a `\` keeps the next character only before a `"`,
  and outside quotes before a `'` or a blank: anywhere else it stays, so a Windows path
  is written as it is (`C:\dir\a.png`, `"C:\My Images\a.png"`; a word in double quotes
  cannot end with `\`). A blank line or a line starting with `#` is
  skipped, and so is the byte order mark a Windows tool puts at the start of the file
  (`headless::splitLine`, in `domain_tests`). `--then-upscale`,
  `--debug-cancel-after-steps`, `--repeat` and `--out-dir` are refused on a
  line, as any flag that is not one of a generation. Every line is read before the first run: a bad one stops the sequence before
  anything is loaded.
- `--repeat N` runs the whole file N times. A line without `--out` writes
  `DIR/r<repeat>_l<line>.png` (DIR: `assets/generated/sequence`).
- Each run starts on a thread of its own, as a run from the window does (ONNX Runtime
  keeps some GPU state per thread: the `CUBLAS_STATUS_NOT_INITIALIZED` of QA pass 17).
- After each run one line on the standard output (and in the log):
  `SEQ run= repeat= line= ok= total_s= load_s= text_s= base_steps= base_s_per_step=
  hires_steps= hires_s_per_step= decode_s= gpu_before_mb= gpu_peak_mb= gpu_after_mb=`.
  The times come from the pipeline's stage and step counter, read every millisecond. A
  pass's time per step is taken between its first and its last step, so it leaves out
  what comes before the first step (the decode and encode of a Pixel hires pass, the
  upscaler of an Upscaler one). `decode_s` is the final decode only. The card is read
  (NVML, the whole card: Windows' share included under WSL) before, every 100 ms during,
  and after each run. A failed run gives `ok=0` and the next runs are still made; the
  exit code is then 1.

`scripts/golden/sequence.sh` runs the file in `--sessions` fresh processes (3 by default:
one session proves nothing) one after the other, and prints one table of all the runs
(`OUT/table.tsv`, with each session's output in `OUT/session<k>.txt`). It replaces these
words in FILE first: `@MODEL@` (`--model`), `@CONTROLNET@` (`--controlnets-dir`, default
`~/sd_models/controlnet`), `@DETECTORS@` (`--detectors-dir`, default
`build-cuda/detectors`), `@GOLDEN@` (`scripts/golden`), `@OUT@` (the output folder:
an image one line makes and a later one reads). The binary defaults to
`build-cuda/image_generator` and runs from its own folder.

The files in `scripts/golden/sequences/`:

| File | What it repeats | Time (SDXL: guessed from `backlog.md`, not run yet) |
|---|---|---|
| `sd15_smoke.txt` | two short SD 1.5 runs, the second with hires 1.5 | 10 s a session |
| `sdxl_canny_mid_hires.txt` | the mid canny ControlNet with hires 1.1 (latent), four times | 3 min a session |
| `sdxl_pose_full.txt` | the full-size pose ControlNet at 1024 px, four times | 4 to 14 min a session |
| `sdxl_large_then_1024.txt` | a 1024 run, a 1536 × 1024 run, three 1024 runs | 2 min a session |
| `medium_sd15_controlnet.txt` | SD 1.5 with canny: three sizes, hires 1.5 Pixel and Latent, 768 × 512 with hires | 6 min a session |
| `medium_sd15_sizes.txt` | SD 1.5: non-square bases with hires 1.5 and 1.25, hires 2, 1024 × 1024, 1024 × 576 | 4 min a session |
| `medium_sdxl.txt` | SDXL: an extension to 1536 × 1024, hires 1.1 Latent, the pose ControlNet at 832 × 1216 | 2 min a session |

Checked on 2026-12-07 on the Linux CUDA build with `sd15_smoke.txt` and
`perfectdeliberate_v5SD15`, one session: 10 base steps at 0.09 s, then 10 + 5 hires steps
at 0.085 / 0.22 s, the card from 0.4 to 7.3 GB after the first run and 12.2 GB after the
hires run (decode at 768 px 2.5 s). The SDXL files had not been run yet.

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
  app's image with and without ControlNet, are in the docs of before (`CLAUDE.md`), `docs/10_pipeline/controlnet.md`, "SDXL".
- Why the app's SDXL image is far from PyTorch's (located on 2026-12-08, Linux CUDA,
  `juggernautXL_ragnarokBy`, seed 5, guidance 7, "a lighthouse on a rocky coast at
  sunset, waves, dramatic clouds"; the script's flags below are local, the file is not
  tracked). At 10 steps the images differ by 6.64 on 255 (73.3 % of the pixels within
  8; 11.8 for the prompt of 2026-12-04), and each part was measured alone:
  - the VAE decoder (fp16 in the app, fp32 in the reference): the app's latent
    (`--debug-save-latent`) decoded by the reference's VAE (`--load-latent`) is the app's
    image, 0.54 on 255, 100 % within 8. Not the cause;
  - the text encoders: the embeddings the UNet is given (`--debug-save-cond`, and the script's `--save-cond`)
    differ by 0.02 % of their rms, the pooled ones too, no token above 0.13 %. Not
    the cause, on an old export with the mask input fed with ones;
  - the UNet, one call alone (`--steps 1`: the saved latent is then the UNet's own
    prediction, and its difference divided by the noise level, 14.61, is the error
    of the predicted noise, whose size is about 1): 0.00043 rms at guidance 1 and
    0.00274 at guidance 7 (6.4 times more). The error is the same in the four
    channels, has no offset and no shape in space (0.28 of it is left after a 2 × 2
    average; 0.25 for white noise, 1 for a smooth error): the rounding of fp16, not
    a wrong layer or constant.

  So the gap is made in the UNet and grows by plain arithmetic: guidance 7 is
  "7 times one prediction less 6 times the other", the first step multiplies the
  prediction by its noise level (0.27 % of the noise becomes about 2 % of the first
  denoised latent), and each later step starts from a latent a little different. At
  the end the latents are 9.8 % apart (correlation 0.995): the same picture with
  other details. Nothing to fix on a 12 GB card: an fp32 UNet is 10 GB of weights.
  Not shown: an fp32 UNet in the app (the direct proof), and why SD 1.5, whose UNet
  is fp16 too, is ten times closer (0.6); its UNet is a third of the size with far
  fewer attention layers, which is a likely reason and not a measured one. The heavy
  reference runs ended with the UNet dropped before the decode: 285 s and a peak of
  12.5 GB for 10 steps, about a minute and 13 GB for one step.
- `--sampler euler [--schedule normal|karras]`: the steps are then taken by diffusers'
  own Euler scheduler in place of the app's sampler written out, a check of the app's
  Euler and of its two schedules against another implementation.
- Run by hand with the import venv's Python; one to two minutes. Not part of the
  harness, and no golden is kept: the result depends on fp16 against fp32.
- SD 1.5, txt2img, 512 x 512, a prompt of one chunk. It needs the checkpoint the app's
  model was imported from.
- `scripts/golden/control/house_edges.png` is the control image used for the ControlNet
  comparison.
- Measured on 2026-12-04 (`dreamshaper_8`, seed 11, 20 steps, guidance 7.5): mean
  difference 0.76 / 255 without ControlNet, 0.63 with the canny ControlNet.
- When the two differ a lot, compare the `lat[...] mean=` of each step in its output
  with the app's log: the step where they part says where to look. A reference that
  takes the text from the last layer of CLIP, for instance, differs from the first step
  (mean difference about 20 / 255).

