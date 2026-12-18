# Model Import Pipeline

Converts a `.safetensors` checkpoint into the folder the engine reads (one diffusers
folder per part, `engine/convert/checkpoint.py`), and a ControlNet into ONNX (until
the engine runs them too: `roadmap_engine.md`). Entry point: Menu → **Import Model** →
`ImportModelModal`; the code is `src/import/` and `scripts/import_model.py`.

This file holds the rules that were decided, their reasons and the traps. The states,
the script's `PROGRESS:` / `ERROR:` lines, the registry's schema and the
dialog's controls are read in the code. The longer version of this file is in git at
`f990c4e`, as `docs/55_import/import_pipeline.md`.

---

# What the file is (`SafetensorsInspector`)

Only the JSON header is read, and every rule reads the tensors themselves (names,
shapes, dtypes): `__metadata__` decides nothing (searched as text, a metadata value once
answered for a tensor). Order of the tests:

1. ControlNet first (`control_model.input_hint_block.0.weight` or
   `controlnet_cond_embedding.conv_in.weight`): the first ControlNet files hold a whole
   model too. Its family is the width of the text it takes (second dimension of its
   first `attn2.to_k.weight`: 768 = SD 1.5, 2048 = SDXL).
2. A checkpoint when `model.diffusion_model.input_blocks.0.0.weight` is there, even
   with LoRA keys beside it (`perfectdeliberate_v5SD15` has 216 `lora_te_*` keys). SDXL
   when a name contains `conditioner.embedders.1.`, else SD 1.5.
3. Otherwise a LoRA with five `lora_up` / `lora_down` tensors or more: refused here (it
   goes in the LoRA folder). Its family, for the LoRA list: the width of its first
   `attn2_to_k.lora_down.weight`, else the text encoders its keys name.
4. A standalone VAE: `encoder.` and `decoder.` tensors and no diffusion model.

The header is at most 64 MB (`sd::kSafetensorsMaxHeaderBytes`).

---

# The Python environment (`PythonEnvManager`)

Python (3.11 or 3.12, on `PATH`) is needed to import, never to run. 3.13 and later are
refused on every platform: newer dependency resolution can leave CLIP weights on the
`meta` device during export. A venv is made on first use and
`scripts/requirements_import.txt` installed in it.

- **Where**: `localDataDir()` (`%LOCALAPPDATA%\ImageGenerator\python_env\` on Windows,
  beside the executable on Linux), never a network or shared drive: they do not support
  the links a venv needs.
- **Log**: `python_env_setup.log` beside the venv folder, flushed after every line.
  Check it first when a setup fails: the dialog shows the last lines only.
- **Ready** means: the `.setup_complete` sentinel holds the signature of the pins file,
  the state it names is the wanted one, **and the venv still works** (`isReady()` runs
  its Python once and looks for `torch` without importing it). The sentinel alone is not
  enough: a venv outlives the Python it was built from.
- A venv that no longer works is rebuilt from an empty folder (`venv --clear`). One that
  is only out of date or was interrupted is updated in place.
- **The pins are exact**, the set the exports were made and checked with. With lower
  bounds only, a rebuild pulled newer packages and the same checkpoint gave another
  image for the same seed (QA pass 4). `onnx` must not go back to 1.21.0: it damages the
  weight files it writes on Windows. The set of
  2026-12-08 has run on Python 3.12 only. When the pins changed that day, the weight
  files of an SD 1.5 export stayed the same files and the goldens stayed valid.
- **transformers 5.6 and later flatten `CLIPTextModel`** (no nested `text_model`). The
  app matches a LoRA's `lora_te_text_model_...` keys against the exported names, so both
  export scripts pass the text encoder through `with_text_model_names()`
  (`export_env.py`). Do not add a `text_model` attribute to the class instead: diffusers
  then loads no weight (`text_encoder has 196 meta tensor parameter(s)`).
- The Python `onnxruntime` sends usage data by default since 1.31:
  `export_console.py` and `ort_probe.py` set `ORT_DISABLE_TELEMETRY=1` before it loads.
- **An import of SD 1.5, SDXL or a ControlNet makes no network call.** A checkpoint
  holds weights only; diffusers takes the model's description (layer sizes, scheduler,
  tokenizer files) from the family's repository on huggingface.co, and a first import
  failed with no network or behind an antivirus that scans HTTPS (QA pass 14). The five
  repositories it names for those checkpoints are copied, without weights, in
  `engine/convert/hf_configs/` (`shipped_configs.py` beside it); the family is diffusers' own answer,
  asked with the file's header. A checkpoint of another repository still goes through
  the local cache, then the network. The copies were taken with diffusers 0.43.0: at an
  upgrade of diffusers, load a checkpoint of each family with `HF_HUB_OFFLINE=1` and an
  empty `HF_HOME`, and check the log line "Base model config: ... (shipped with the
  app)" is there (its absence means diffusers no longer names the family from the
  header alone).

## The packages: the computer's, light or CUDA

One environment, whose packages are the computer's and never a choice. The rules and
the pip commands are the headless `src/import/PythonEnvPlan.{hpp,cpp}` (namespace
`pyenv`, tested in `domain_tests`); write no pip command anywhere else.

- **light**: the pins file as pip installs it. 1.1 GB. Everywhere but on Windows with
  an NVIDIA card; on Linux this install holds the CUDA torch already.
- **cuda**: on Windows with an NVIDIA card (`pyenv::stateOf`), the same versions with
  the CUDA build of torch (index `cu132`, `pyenv::kTorchCudaIndex`, to change with the
  torch pin) and `onnxruntime-gpu` in place of `onnxruntime`. 2.1 GB to download,
  3.7 GB on disk. The image engine and a training run on the card with these.

Until 2026-12-18 the state was chosen: a switch in Settings, `python-env light|cuda`,
and a `.state` file in the venv folder that held the one wanted. Nothing reads that
file any more. The second line of the sentinel is still the state **installed**.

- **Nothing goes back to light** (`pyenv::wantedFor`): an environment that holds the
  CUDA packages keeps them wanted. The card is "not detected" too when its library
  cannot be read at one start, and that must not take 2 GB away.
- **An environment with no sentinel may hold anything** (`Situation::unfinished`): a
  setup or a swap did not finish. The light install then takes torch and both ONNX
  Runtime packages out first.

The packages the pins file does not name (numpy, huggingface_hub, tokenizers, protobuf
and about fifty others) are held to the versions of the validated environment by
`scripts/constraints_import.txt`, which every install from PyPI takes (`-c`), and pip
itself with them. It is not part of the signature that says whether an environment is
current: an environment made before it is left as it is. The install of torch from
its CUDA index does not take it (that index holds few versions of the other packages,
and the check before a swap asks it for everything). No hashes.

Why the commands are what they are (`pyenv::pipCommands`):

- pip swaps neither package by itself (`2.15.0+cpu` satisfies `torch==2.15.0`;
  `onnxruntime` and `onnxruntime-gpu` install into the same folder), so each is
  uninstalled first. The two must never sit side by side: a changed pins file in the
  CUDA state is the plain install, then the swap again.
- Both read their versions from the pins file (`pyenv::parsePins`); the CUDA
  install is refused when either is not an exact pin.
- **Nothing is uninstalled before the installs are known to work.** When a setup would
  uninstall and a sentinel is there, each install first runs as a check
  (`pyenv::checkCommands`: `--dry-run --ignore-installed --no-cache-dir`, 5 to 25 s). A
  failed check changes nothing. The reason is QA pass 28: pip
  could reach nothing, the uninstall went through and the install could not.
- Once the checks pass, the sentinel is removed before the first command: a swap that
  is interrupted leaves no finished-looking environment, and the next setup repairs it.
- On Windows pip leaves the folders it moved aside (`~orch` and the like, 3.5 GB after
  two changes; why is not known). A setup that ended well deletes them
  (`removePipLeftovers`): only direct children of this environment's `site-packages`,
  only real folders, never after a failure or a cancel (pip rolls back from that copy).

**In the window**: the "Python packages" row of Settings, a status line
(`pyenv::packagesRow()`). It has a button only when the packages are missing, not
finished or of other versions (**Install**, **Update**): an import would install them,
but an image needs them too, and after an update of the app nothing else would.
`PythonEnvSwitch` runs the install on a thread of its own and keeps what the files said
at its last `refresh()` (`situation()`), so the window never reads a file or starts a
process while drawing.

**The image engine is stopped while the packages change** (`sd::Pipeline::
withEngineStopped`, given to the importer and to `PythonEnvSwitch` as a guard): on
Windows a running Python holds their files, and anywhere it would go on with the old
ones.

**One user of the environment at a time** (`PythonEnvUse`, a process-wide token): an
import holds it from its Python step on, an install or a training for its whole run. An
install asked during an import is refused; an import started during one waits, and
its Cancel works meanwhile. Another process is not seen: do not run
`python-env` while the window imports.

The Train screen has no button of its own: its checks refuse a training when the
packages for the card are not installed (`pyenv::forTheCard`).

---

# An import (`ModelImporter`)

One background thread: inspect the file, plan (below), set the environment up, run
`scripts/import_model.py`, which converts a checkpoint (`engine/convert/checkpoint.py`) or
exports a ControlNet and validates its files.
The import registers the model itself, on its own thread, as its last step:
`Done` means "in the model list", whoever started the import, and nothing the dialog
does after can drop it. A registry that cannot be written ends the run as `Failed`, the
conversion kept (the same file imported again adds it without Python). The entry's family is the
export's own (`import_plan::exportedArch()`, from `model.json`), not the detection's,
which is "auto" when the arch was chosen by hand.
A failed export's status carries the script's `ERROR:` line or its last line;
`export.log` has the whole output, each run under a dated header (the log is appended,
because a resumed export continues it).

## Model id, resume and collisions (`src/import/ImportPlan.{hpp,cpp}`)

The id is the sanitized file stem (`import_plan::sanitizeId()`: `[A-Za-z0-9-]`, 80
characters at most, Windows device names prefixed). It is **not unique**, so a folder is
reused only when it is known to belong to the same checkpoint.

**Two imports are the same model when the size and the SHA-256 of the file match**
(`import_source.json`, written before any component). Name, folder and date do not
count. The date was dropped as the rule because the Windows build reads it one hour off
across a change of summer time. A record without `sha256` (before 2026-12-08) falls back
on size and date and gets its hash at the next import. The script run by hand writes the
same record.

`import_plan::planImport()`: first a folder of `models/imported/`, whatever its name,
whose record matches is taken (that is how a command-line export into `NoobAI-XL-v1.1`
is found). Otherwise, by the id:

| `models/imported/<id>/` | Result |
|---|---|
| absent | fresh export |
| same file, no `model.json` | `--resume` |
| same file, `model.json` | re-import: staged, then swapped |
| same file, export finished, not in the registry | nothing exported, registered at once |
| another file | `<id>_2`, `<id>_3`, … |
| no record, `model.json` | re-import (a model of before the records keeps its id) |
| no record, no `model.json` | deleted and exported fresh, unless its id is registered |

**A model's id is the name of its folder in `models/imported/`**, in every case above:
a folder found by its record gives its own name as the id, and a registry rebuilt from
the folders does the same. The command line relies on it in both directions
(`modelFolderOf`, `src/headless/GenerateFlags.cpp`): the model of an image is looked
for in the registry, then as a folder of that name (an image made with `--model-dir`
has the folder's name as its id), and the id written in the new image is the last part
of the folder's path. An import that named a folder otherwise, or a folder renamed by
hand with the registry kept, would write a wrong id in images with no error.

`--resume` keeps a part of a model only when its folder is there under its own name
(`unet/`, `vae/`...): a part is saved as `<part>.tmp` and renamed once it is whole and
checked, so a part killed halfway is never under that name. For a ControlNet it skips
a component only when `<component>.onnx.complete` exists.

A folder with ONNX graphs and no `model.json` (an export of before the engine that did
not end) holds nothing a conversion can keep: it is emptied first, or, when the model
is in the list, replaced whole through `<id>.staging`.

## A finished export that is not registered

Registration is a step of its own, so an export can be whole on disk and out of the
registry. "Finished" is `import_plan::exportFinished()`: `model.json` says the engine's
format (`"format": 2`) and holds the `capabilities` block. The conversion writes the
file last, whole. An ONNX export of before is never "finished", whatever its
`model.json` holds.

- Importing the same file again registers it without any Python.
- A registry that is absent or cannot be read: `model_store::repairAtStart()` (at the
  window's start, and before `generate`, `detail`, `sequence`, `train start`, the
  commands that read the list) calls `rebuildFromFolders()`, which registers every
  finished SD 1.5 / SDXL export of `models/imported/` under its folder name, and logs a
  warning for each folder left out. Only `<id>.staging` and `<id>.old` are passed over;
  any other `.` in a name is the model's own. This is a repair: with a registry that
  reads, no folder is ever scanned.

## Re-import: staged, then swapped

A model that exists is never written over. Its new export goes to `<id>.staging/` and
the registered model stays usable during the export and after a cancel or a failure.
Only when the script has ended well does `import_plan::swapStaged()` rename `<id>` to
`<id>.old`, the staging folder to `<id>`, and delete `<id>.old`; if the new export
cannot be moved in, the old model is moved back.

- The swap runs inside the replace guard (`sd::Pipeline::withModelsReleased()`): it waits
  for a running generation and unloads the cached model first. The cache is keyed by
  the folder, and Windows refuses to rename a folder that holds an open file.
- A staging folder left by a cancelled or failed re-import is kept for the session (the
  same file resumes) and deleted at the next start (`removeStagingDirs()`), only when it
  holds `import_source.json`: a `.staging` or `.old` folder no import made is never
  touched (`import_plan::madeByImport()`; the ControlNet folder may be shared with
  another tool).
- At start, before that, `recoverReplaced()` deals with each `<id>.old`: renamed back
  when `<id>` is gone, deleted when `<id>` is whole, left with an error line when `<id>`
  is an unfinished export.
- Both are done by `model_store::repairAtStart()`, at the window's start and before a
  command that reads the model list.
- An `import` command that is stopped (Ctrl+C) does both as it ends: its process has no
  session to resume in, and a stopped SDXL re-import left up to 16 GB until the next
  start. Not after a failure: `export.log`, which says why, is in the staging folder
  (decided 2026-12-12, after QA pass 35b).
- **The cleanup at start is done by the first instance only**
  (`Logger::isPrimaryInstance()`): a second instance could delete the folder an import
  of the first is writing.
- A re-import needs disk room for two copies until the swap.

## A ControlNet file

Same thread and script protocol, with these differences:

- It goes to `<config.controlnetDir>/<id>/` and is **never added to the registry**: the
  Generate screen watches the folder.
- The id drops a final `_fp16` (`import_plan::controlNetId()`: the export is fp16
  whatever the file was, and the two published files of one ControlNet are one). The
  same name **replaces** the ControlNet; there is no `_2`.
- Always through `<id>.staging`, moved in when complete: `controlnet::scan()` lists
  every folder with a usable `controlnet.json`, so a half-made one must never be there.
- No check by a run: the first run in the app is the test.
- Replacing one that exists goes through the replace guard: it may be loaded with the
  model in use.
- SD 1.5 and SDXL; another family is refused by the export script. A full-size SDXL
  ControlNet needs about 12 GB of memory for two minutes.

## Cancellation

- Every step has an active subprocess, the venv setup included
  (`runToCompletion()` in `Subprocess.hpp`), so Cancel kills pip at once. A cancelled
  setup writes no sentinel.
- `kill()` takes down the whole process tree (a process group on Linux, a Job Object on
  Windows). Killing the direct child alone left `verify_model.py` and pip's workers
  running, and they held the output pipe.
- `Cancelled` is set only once the process has ended (`terminateAndReap()`), so the same
  file imported again at once plans its resume on a folder that no longer changes.
- `kill()` may be called from any thread; everything else on `Subprocess` belongs to
  the thread that started it. On Linux nothing is allocated between `fork` and `exec`.

---

# The registry (`ImportedModelRegistry`, `models/imported/registry.json`)

- `onnxPath` is stored relative to the registry's folder, with `/`, so the app folder
  can be moved or shared between the Windows and Linux builds. An old absolute path
  that no longer exists falls back on the folder of the same name beside the registry.
- An entry whose folder is missing is left out of `list()`, kept in the file and
  returned by `missing()`; the Generate screen names it.
- An entry whose folder is there and is not of the engine's format
  (`import_plan::modelFormat()`: an ONNX export, or no `model.json`) is left out of
  `list()` too, kept in the file and returned by `outdated()`. The Models page and
  `list` say it. Its file imported again is a re-import under the same id: the folder
  is replaced only once the new one is whole. `forget()` never takes it out.
- A file that cannot be read gives an empty list and is first copied to
  `registry.json.corrupt` (`.corrupt.2` and so on), like `config.json`.
- `add()` reads the file again before it saves, so a model registered by a second
  instance is not erased.

---

# `model.json`: what the import writes last

Written by `model_json()` of `engine/convert/checkpoint.py`, once every part is saved:

- `format`: 2, the engine's (`src/family/ModelFormat.hpp`). No such key, or 1: an ONNX
  export of before, which the app does not list.
- `type`, `vae_scaling_factor` (read from the saved VAE's config).
- `parts`: for each part its folder, the precision its file holds (`stored`) and the
  one the engine runs it at (`run`). The UNet is stored in fp16, as it runs. The VAE
  and the text encoders are stored in fp32, which loses nothing: what they run at can
  change without a new import. Their `run` values (VAE fp16, text encoders fp32) wait
  for the engine's first images to be confirmed (`roadmap_engine.md`, step 2).
- `capabilities`: the four keys the app read for an ONNX export
  (`vae_encoder_available`, `lora_compatible`, `hires_capable`, `pixel_hires_capable`),
  all true: nothing of a size or of a LoRA's names is fixed in these files. An absent
  key still reads true for the first two and false for the last two.

**What the conversion checks, and what it does not.** Each part: every weight of the
model was in the file (none left unfilled), none is NaN or infinite, a value too large
for fp16 is refused with its name, and the saved file holds the tensors that were
built, with their shapes. Nothing is run: a model that converts and makes a wrong
image is not caught here. That check belongs to the engine.

**Memory.** Each part is read from the file by itself and cast as it is read, so what
is held is one part at its stored precision (an SDXL UNet: about 5 GB), whatever the
checkpoint's own precision.

---

# The dialog (`ImportModelModal`)

- The Arch row says what the file is as soon as it is chosen (`import_plan::archRow`).
- The dialog stays open during an import; Cancel stops it.
- Elapsed time and no "time left": the steps are too uneven for an estimate that holds.
- The line under the steps is the script's last line that is not a Python warning
  (`import_plan::statusLine`).
- An HTTPS certificate failure (an antivirus intercepting HTTPS) gets its own `ERROR:`
  line naming `HF_HUB_OFFLINE=1`.

---

# Invariants

- Only the importer adds an import to the registry, as its last step before
  `State::Done`
- Never treat the conversion's checks as proof a model works: only a run is
- Never read `getOutputDir()` / `getModelId()` before `State::Done`
- Never place the venv on a network or shared drive: use `localDataDir()`
- Never add a ControlNet to the registry, and never export one straight into
  `<controlnetDir>/<id>/`
- Never write the sentinel by hand: only `PythonEnvManager::setup()` does, on full
  success
- Never change the environment's packages, or run its Python for an export, without
  holding a `PythonEnvUse`
- Never read the environment's state files or call `isReady()` from the UI thread while
  drawing: the row uses `PythonEnvSwitch::situation()`
- Never write the pip commands of a state change outside `pyenv::pipCommands()`
- Never install `onnxruntime` and `onnxruntime-gpu` side by side, and never hard-code a
  torch or ONNX Runtime version for the CUDA state: both states read the pins file
