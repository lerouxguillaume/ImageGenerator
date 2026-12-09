# Model Import Pipeline

Converts a `.safetensors` checkpoint into the application's controlled ONNX format without any manual steps from the user.

The application **never uses `.safetensors` at runtime**. ONNX is the only inference format.

---

# Entry point

Menu → **Import Model** button → `ImportModelModal`.

The same dialog imports a **ControlNet**: the file says what it is, and a ControlNet
goes to the ControlNet folder instead of the models (see "A ControlNet file" below).

---

# Components

## SafetensorsInspector (`src/import/SafetensorsInspector.*`)

Reads only the JSON header of a `.safetensors` file (first 8 bytes = header size, then header JSON). No tensor data is loaded.

The header is parsed (nlohmann, keeping the file's order) and every rule reads the tensors
themselves: their names, shapes and dtypes. `__metadata__` is not a tensor and decides
nothing. Until 2026-12-06 the header was searched as text, where a metadata value could
answer for a tensor (a list of LoRA key names made a file a LoRA, dtype names in it were
counted); the change gave the same result on the 61 real files at hand (checkpoints,
LoRAs, ControlNets, the exports' weight files). A header that is not a JSON object makes
the file invalid, with the reason. The header is at most 64 MB
(`sd::kSafetensorsMaxHeaderBytes`, shared with the LoRA loader).

| Signal | Detection |
|---|---|
| a tensor name contains `conditioner.embedders.1.` | SDXL |
| a tensor name contains `model.diffusion_model.` or `cond_stage_model.` | SD 1.5 |
| the tensor `model.diffusion_model.input_blocks.0.0.weight` present | Checkpoint, even with LoRA keys beside it |
| otherwise, ≥ 5 tensors named `…lora_up.weight` / `…lora_down.weight` | LoRA adapter |
| tensors starting with `encoder.` and with `decoder.`, no diffusion model keys | Standalone VAE |
| the tensor `control_model.input_hint_block.0.weight` or `controlnet_cond_embedding.conv_in.weight` present | ControlNet (tested before all the others) |


A ControlNet has no text encoder, so its family is read from the width of the text it
takes: the second dimension of its first `attn2.to_k.weight` (768 = SD 1.5, 2048 =
SDXL, anything else = unknown, left to the export script). It is tested first because
the first ControlNet files (`control_sd15_*.pth` converted) hold a whole model too.

A LoRA's family, for the LoRA list of the window: the width of the text its
cross-attention reads (the second dimension of its first `attn2_to_k.lora_down.weight`),
else the text encoders its keys name (`lora_te1_` / `lora_te2_` = SDXL, `lora_te_` =
SD 1.5).

Dominant dtype (`F16` / `F32` / `BF16`) is the most frequent `dtype` of the tensors; the
tensor count is the number of tensor entries.

LoRA adapters are rejected at the inspection stage — they do not go through this pipeline.
The full-UNet key is tested first: a full checkpoint that also carries LoRA keys
(`perfectdeliberate_v5SD15` has 216 `lora_te_*` keys) is a checkpoint.

---

## PythonEnvManager (`src/import/PythonEnvManager.*`)

Manages a dedicated Python virtual environment. On first use it:

1. Locates a supported system Python (`3.11` / `3.12`; `py -3.12/-3.11` is tried on Windows)
2. Resolves the executable path and logs the selected command
3. Runs `python -m venv <venvDir>` (`--clear` when rebuilding a broken venv, see below)
4. Upgrades pip
5. Installs `scripts/requirements_import.txt`
6. Writes a `.setup_complete` sentinel containing the requirements signature and
   the state that was installed (see "The two states" below)

Subsequent runs skip setup when the sentinel matches the current requirements file,
the state it names is the wanted one, **and the venv still works**. `isReady()` runs the venv's own Python once with a
one-liner that exits 0 only if it starts and can locate `torch`
(`importlib.util.find_spec`, nothing is imported). The sentinel alone is not
enough, because a venv outlives the Python it was built from: a dangling
`bin/python3` link, a `Scripts\python.exe` whose base install was removed, or a link
that now resolves to a newer minor version and no longer looks in the old
`lib/pythonX.Y/site-packages`.

`setup()` then rebuilds a venv that **no longer works** from an empty directory
(`python -m venv --clear`; several GB are reinstalled) and logs "Existing Python
environment is broken … rebuilding it from scratch". "No longer works" means its
Python does not start, or the sentinel exists and the packages are not visible. A
venv that is only out of date (requirements changed) or was interrupted mid-install
(no sentinel yet) is updated in place. A venv is a folder with `pyvenv.cfg`: a
folder that holds the wanted-state file alone is no broken venv.

### The two states: light and CUDA

One environment, two states. The rules are headless, in
`src/import/PythonEnvPlan.{hpp,cpp}` (namespace `pyenv`), and tested in
`domain_tests`; `PythonEnvManager` reads the files and runs the commands.

- **light** (the default, and the state of every environment made before the
  switch): the packages of `requirements_import.txt` as pip installs them.
- **cuda**: the same environment with the CUDA build of the same torch version
  (from `https://download.pytorch.org/whl/cu132`, `pyenv::kTorchCudaIndex`, to
  change with the torch pin) and `onnxruntime-gpu` in place of `onnxruntime`. In
  this state `verify_model.py` runs its fp16 UNet and VAE checks on the card, so
  an import is checked in full. Sizes measured by hand on 2026-12-09: 2.1 GB to
  download, 3.7 GB on disk where the light state takes 1.1 GB.

Two files in the venv folder say where the environment is:

| File | Says | Absent or unreadable |
|---|---|---|
| `.state` | the state that is **wanted**: `light` or `cuda` (`setWantedState()`) | light |
| `.setup_complete`, second line | the state that was **installed**: `state:light` / `state:cuda` | no second line: light; no file: nothing installed |

Asking for a state writes `.state` only. The packages change at the next
`setup()`, which an import runs by itself when the environment is not ready, and
which `--headless-python-env light|cuda` runs at once.

The versions of both states are read from the pins file (`pyenv::parsePins`: the
`torch==` and `onnxruntime==` lines), so the two states always hold the same
versions. The CUDA state is refused when either is not an exact pin.

pip does not swap either package by itself (`2.15.0+cpu` satisfies
`torch==2.15.0`; `onnxruntime` and `onnxruntime-gpu` install into the same
folder), so each is uninstalled first. The commands of a setup
(`pyenv::pipCommands`), each after `python -m pip`:

| Wanted | What the files say | Commands |
|---|---|---|
| light | the switch never used, or a light state | `install -r <pins file>` (as before the switch) |
| light | a CUDA state, or the switch used and no sentinel | `uninstall -y torch onnxruntime onnxruntime-gpu`, then the plain install |
| cuda | a light state from these pins | the swap: `uninstall -y torch onnxruntime`, `install torch==<pin> --index-url <cu132>`, `install onnxruntime-gpu==<pin>` |
| cuda | anything else (first setup, changed pins, an unfinished swap) | `uninstall -y onnxruntime-gpu`, the plain install, then the swap |

The last row is why a changed pins file in the CUDA state is safe: the plain
install alone would put `onnxruntime` beside `onnxruntime-gpu`.

When a setup uninstalls anything and a sentinel is there (a state is known to
work), each of its installs is first run as a check (`pyenv::checkCommands`): the
same command with `--dry-run --ignore-installed --no-cache-dir`. pip then asks
its index for every package and reads their descriptions only; no package file
comes down (4 to 25 s on Linux, pip 26.3). `--ignore-installed` is needed because
what is installed already satisfies the pins and pip would ask nothing;
`--no-cache-dir` because an index page read some minutes before would answer in
place of a network that no longer does. When a check fails, nothing is uninstalled,
the sentinel stays, `.state` is written back to the installed state
(`pyenv::wantedAfterFailedCheck`) and the setup ends on `Nothing was changed: pip
could not get the packages (see python_env_setup.log).`: the environment is the one
of before. Without a sentinel there is no check. The reason is QA pass 28
(2026-12-09): pip was given the path of a certificate file that was gone, the
uninstall went through and the install could not, which left a CUDA environment
with no torch. A check that is cancelled leaves the packages whole and the new
wanted state written, as any cancel does.

Once the checks have passed, the sentinel is removed before the first
command: a swap that is interrupted or fails leaves no sentinel, and the next
setup starts from the rows that assume nothing. A rebuild from an empty folder
(`venv --clear`) writes `.state` back.

To uninstall a package pip first moves its folder aside in `site-packages` under a
name that starts with `~` (`torch` to `~orch`) and deletes that copy afterwards. On
Windows the copies stayed after changes that ended well (QA pass 29: four folders,
3.5 GB after two changes, nothing in pip's output; why is not known). A setup whose
last command ended well therefore deletes them
(`PythonEnvManager::removePipLeftovers`, the name rule is `pyenv::isPipLeftover`)
and names them in the setup log. The guards: only direct children of this
environment's `site-packages`, only with its `pyvenv.cfg` there, only real folders (a
link is left alone), never after a failure or a cancel (pip rolls an uninstall back
from that copy), and a folder that cannot be deleted is passed over until the next
setup. No package can have such a name: pip itself passes over them as invalid.

**Headless**: `./image_generator --headless-python-env cuda` (or `light`) writes
the wanted state, runs the setup with pip's output on the console, and says what
was installed before and after; exit code 1 when the setup fails. `cuda` is
refused outside Windows and when no NVIDIA card is detected: nothing else was
tried. It does not know whether the window is running an import at the same
time: do not run both.

**In the window**: the Settings window of the Generate screen has a row "Python
packages" (docs/70_ui/ui_architecture.md, `SettingsModal`), on Windows with an NVIDIA
card detected (`pyenv::cudaStateOffered`, the rule of the headless flag too). Written
and tested headless on 2026-12-09; **the row itself was never seen in a window**.

- `PythonEnvSwitch` (`src/import/PythonEnvSwitch.{hpp,cpp}`, no SFML) runs the setup on
  a thread of its own: `start(state)`, `cancel()` (pip is killed at once), `state()`
  (`Idle`, `Running`, `Done`, `Failed`, `Cancelled`, `Refused`), `lastLine()` (pip's
  last line, then what ended the run). Destroyed while a change runs, it cancels it and
  waits. It keeps what the environment's files said at the last `refresh()`
  (`situation()`), so the window never reads a file or starts a process while drawing.
- What the row says and what its buttons do is one headless function,
  `pyenv::switchRow()`: light → "Install CUDA packages (2.1 GB)", whose first click
  only shows the sizes (2.1 GB to download, 2.6 GB more on disk;
  `kCudaDownloadGb` / `kCudaExtraDiskGb`, to change with the torch pin) and whose
  second starts; CUDA → "Back to light"; a change that runs → pip's last line and
  "Cancel"; a change that did not finish → what happened, "The next import finishes
  it", and both buttons.
- **One user of the environment at a time** (`PythonEnvUse`, a process-wide token):
  an import holds it from its Python step to the end of its export, a change for its
  whole run. A change asked while an import runs is `Refused` with a message and
  writes nothing; an import started while a change runs waits ("Waiting for the Python
  packages to finish changing…"), and its Cancel works meanwhile. The Generate screen
  can be reached while an import runs (a click outside the import dialog), which is
  why the token is needed. Another process is not seen.

The Train screen has no button of its own: its checks refuse a training in the light
state (docs/30_lora/lora_training.md).

### Venv location (platform-specific)

The venv must be on a local filesystem. Network and shared drives (e.g. VirtualBox `sf_shared_vm`) do not support the symlinks / junctions that Python venv creation requires.

| Platform | Venv path |
|---|---|
| Windows | `%LOCALAPPDATA%\ImageGenerator\python_env\` |
| Linux | `<executableDir>/python_env/` |

### Setup log

Full command output (including the exact Python path used and all pip output) is written to:

| Platform | Log path |
|---|---|
| Windows | `%LOCALAPPDATA%\ImageGenerator\python_env_setup.log` |
| Linux | `<executableDir>/python_env_setup.log` |

Check this file first when setup fails — the modal only shows the last 8 lines.
The file is flushed after every line, so it can be followed while setup runs.

---

## Subprocess (`src/import/Subprocess.*`)

Cross-platform subprocess wrapper. Both stdout and stderr are captured via a pipe and read line by line from a background thread.

| Platform | Implementation |
|---|---|
| Linux | `fork()` + `execvp()` + anonymous pipe |
| Windows | `CreateProcess()` + anonymous pipe (`STARTF_USESTDHANDLES`) |

`kill()` ends the whole process tree (`SIGTERM` to the process group on Linux, the Job
Object terminated on Windows); see "Cancellation". On Linux the argument vector is built
before the `fork()`: between `fork` and `exec` in a process with several threads only
async-signal-safe calls are allowed, so nothing is allocated there.

---

## ModelImporter (`src/import/ModelImporter.*`)

Orchestrates the full import on a dedicated background thread. All state is accessed from the UI thread via thread-safe atomics and mutex-protected accessors.

### State machine

```
Idle → Analyzing → SettingUpPython → Exporting → Validating → Verifying → Done
                                                                        ↘ Failed
                                                                        ↘ Cancelled
```

`Failed` and `Cancelled` can be reached from any running phase. Both go through
`endRun()`, which records the phase the run was in (`getStoppedPhase()`); the modal marks
that step instead of guessing it. `Cancelled` is what `cancel()` leads to, with the status
"Cancelled."; it is not an error and nothing is registered. `isRunning()` is false in all
three end states, and `reset()` returns any of them to `Idle`.

When the export script exits non-zero the status carries the reason: the script's own
`ERROR:` line when it printed one, otherwise its last output line (the final line of a
traceback), after `Export failed (exit N)`. `getExportLogPath()` gives the full output.
A failed HTTPS certificate check (an antivirus intercepting HTTPS) gets its own short
`ERROR:` line from `import_model.py`, naming `HF_HUB_OFFLINE=1`, instead of the raw
`MaxRetryError` text.

`Verifying` runs the inference smoke test (`scripts/verify_model.py`). A hard
verification failure transitions to `Failed`, so the model is **never registered**
(`MenuController` only calls `registry_.add()` on `State::Done`). Per-check
results are parsed from `VERIFY:` lines into `ModelImporter::getVerifyChecks()`
and rendered as a colour-coded list in the modal.

### Thread responsibilities

1. Run `SafetensorsInspector` on the source file
2. Determine model ID, output path (`models/imported/<id>/`) and reuse mode — see "Model id, resume and collisions" below
3. Call `PythonEnvManager::setup()` if the venv sentinel is absent
4. Spawn `scripts/import_model.py` via `Subprocess`
5. Read stdout line by line — lines prefixed `PROGRESS:` advance the state machine; `ERROR:` lines set the status message; all other lines go to the log buffer
6. On clean exit, transition to `Done`; on non-zero exit or cancellation, transition to `Failed`

### Model id, resume and collisions (`src/import/ImportPlan.{hpp,cpp}`)

The id starts as the sanitized file stem (`import_plan::sanitizeId()`): every byte outside
`[A-Za-z0-9-]` → `_`, cut at 80 characters (`kMaxIdLength`: the id is a folder name and
Windows refuses a path over 260 characters), and a name Windows keeps for a device (`con`,
`prn`, `aux`, `nul`, `com1`-`com9`, `lpt1`-`lpt9`, in any case) gets the prefix `model_`.
It is **not unique**: `my model` and `my_model` collide, as do non-ASCII names, two long
names with the same first 80 characters, and same-named files from different folders. So an existing directory is reused
only when it is known to belong to the same checkpoint.

Before any component is written, the importer records the source in
`<id>/import_source.json` (`size`, `sha256`, and `mtime` and `path` for information).
Two imports are the same model when the **size and the SHA-256** of the file match:
its name, folder and date do not count, so a checkpoint that was moved, copied or
renamed is still the same model. The hash is the one other tools and model sites show
for a file.

- The importer reads the whole file once at the start of each import, on its own
  thread (`sha256::ofFile`, `src/import/Sha256.{hpp,cpp}`): the dialog shows `Reading
  the model file… n %`, Cancel stops it, and the app's log has an `Import: SHA-256 …
  read in … ms` line.
- A record written before 2026-12-08 has no `sha256`. For it, size and `mtime` decide
  as they did; it gets its hash the next time that model is imported. The date was
  dropped as the rule because the Windows build reads it one hour off across a change
  of summer time (it goes through the C runtime's `stat`): the same file picked in
  another season was another model, with a `_2` folder.
- `scripts/import_model.py` run by hand writes the same record when the output folder
  has none (`write_source_record`); started by the app it finds the app's and leaves
  it. Its `mtime` is in another clock than the app's and is never compared.

`import_plan::planImport()` then decides. First, by the hash: a folder of
`models/imported/`, **whatever its name**, whose record has the source's size and hash
is this checkpoint and is the one taken, with the result of the "fingerprint matches"
rows below (several such folders: the first by name; `<id>.staging` and `<id>.old`
are never looked at). That is how a model exported from the command line into
`NoobAI-XL-v1.1` is found when the dialog would name it `NoobAI-XL-v1_1`. Otherwise,
by the name the file gives:

| State of `models/imported/<id>/` | Result |
|---|---|
| absent | fresh export |
| fingerprint matches, no `model.json` | `--resume` |
| fingerprint matches, `model.json` present | re-import (same id): exported next to the model and swapped in, see below |
| fingerprint matches, export finished, id not in the registry | already exported: nothing is exported, the run ends on `Done` at once and the folder is registered (see "A finished export that is not registered") |
| fingerprint differs | a different model: try `<id>_2`, `<id>_3`, … |
| no fingerprint, `model.json` present | re-import, as above — a model imported before fingerprints existed keeps its id, so presets and "re-import to upgrade" still work |
| no fingerprint, no `model.json` | unfinished export of unknown origin: the directory is deleted and exported fresh — unless its id is in the registry, in which case it is a re-import |

The two "no fingerprint" rows apply to the base id only; a suffixed directory is
reused only on a fingerprint match. The modal log says when a suffixed id was
chosen ("A different model already uses this name").

#### A finished export that is not registered

Registration is a step of its own, done by the UI thread when it sees `State::Done`. An
export can therefore be whole on disk and out of the registry: the app closed at that
moment, the registry write failed, or `registry.json` was lost. Discovery is
registry-only, so such a folder is not shown.

"Finished" is `import_plan::exportFinished()`: `model.json` holds the `capabilities`
block, which `import_model.py` writes last, after the validation and the inference check.
`model.json` alone is not enough: it is written before them, and a model that failed the
inference check must not be registered.

- Importing the same file again: `planImport()` returns `Mode::AlreadyExported`,
  `ModelImporter` goes to `Done` without any Python, with the status
  `Import complete: <id> (already exported, added to the model list)`, and
  `MenuController` registers it as after any import. Once registered, the same file is a
  re-import again.
- A registry that cannot be read (kept as `.corrupt`, see `ImportedModelRegistry`) or
  that is absent: at start `MenuController` calls
  `ImportedModelRegistry::rebuildFromFolders()`, which registers every folder of
  `models/imported/` that holds a finished export of an SD 1.5 or SDXL model
  (`import_plan::finishedExports()`: `model.json` has its `capabilities` block), under
  its folder name, with the type read from `model.json`; one log line each. The
  fingerprint file is not asked for: a model imported from the command line
  (`scripts/import_model.py`) or before fingerprints existed has none. Only the
  `<id>.staging` and `<id>.old` folders are passed over; any other `.` in a name is the
  model's own (a command-line import keeps its file's name, `NoobAI-XL-v1.1`; until
  2026-12-07 any name with a `.` was passed over without a word, QA pass 18 C4). Each
  folder left out (`import_plan::foldersLeftOut()`: it holds a `model.json` but its
  export did not end, or its type is neither) gets one warning line that says to import
  its file again. This is a repair: with a registry that reads, no folder is ever scanned.

A resumed export says so in three places: the dialog's line (replaced at once by the
next one), the app's log (`Import: Unfinished export of this same file detected -
resuming ...`) and `export.log`, under the run's header.

`--resume` skips a component only when its completion marker
`<component>.onnx.complete` exists. `export_component_to_dir()`
(`scripts/export_common.py`) writes it as the last step, after the graph fixes,
`verify_export` and the LoRA weight dump, and removes it when a re-export of that
component starts. Non-empty files alone are not trusted: they also describe a
component killed halfway.

### Re-import: staged, then swapped

A model that exists is never written over (`Plan::exportDir`, `Plan::staged()`). Its new
export goes to `models/imported/<id>.staging/` (an id never contains a `.`), with its own
fingerprint and `export.log`. The registered model stays whole and usable during the
export, and after a cancel or a failure.

| `<id>.staging/` when the re-import starts | Result |
|---|---|
| absent | full export into it |
| fingerprint matches (left by a cancelled or failed re-import of this file) | `--resume` in it |
| other fingerprint, or none | emptied, then a full export |

When the script has exited with success (export, validation and verification done), and
only then, `import_plan::swapStaged()` renames `<id>` to `<id>.old`, `<id>.staging` to
`<id>`, and deletes `<id>.old`. If the new export cannot be moved in, the old model is
moved back and the import fails with the reason; the staging directory is kept, so
importing the same file again only verifies and retries the swap.

The swap runs inside `ModelImporter`'s replace guard, which `MenuController` sets to
`sd::withLoadedModelsReleased()`: it waits for a running generation,
unloads the cached model and drops the LoRA injectors' ONNX metadata, and only then
renames. Two reasons: the model cache is keyed by the directory, so the old weights
would otherwise stay in use after a re-import of the loaded model; and Windows refuses
to rename a directory that holds an open file.

A staging directory left by a cancelled or failed re-import is kept until the app is
closed, so the same file imported again in that session resumes. At the next start
`import_plan::removeStagingDirs()` deletes every `<id>.staging/` that holds
`import_source.json` (one log line each). That file is written before the export starts,
so a `.staging` folder without it was not made by an import and is left alone: the
ControlNet folder is a setting and may be shared with another tool.
A second instance started while another one is re-importing would delete the directory
being written.

Before that cleanup, `import_plan::recoverReplaced()` deals with each `<id>.old` an import
made (it holds `import_source.json`, `model.json` or `controlnet.json`), one log line each:

| At start | Result |
|---|---|
| `<id>.old`, no `<id>` | the app died between the two renames, or the old model could not be moved back: `<id>.old` is the only copy and is renamed to `<id>` |
| `<id>.old`, and `<id>` holds `model.json` / `controlnet.json` | the swap was done but for its last step: `<id>.old` is deleted |
| `<id>.old`, and `<id>` holds neither | an unfinished export where the model was: nothing is touched, an error line names the folder |

Both run from `MenuController::registryPathAfterCleanup()`, before the registry is read,
for the models folder and for the ControlNet folder. A `.old` or `.staging` folder that no
import made is never touched, at start or by a swap (`import_plan::madeByImport()`).

If the new export cannot be moved in and the old model cannot be moved back either,
`swapStaged()` throws `ModelLeftAside` and the dialog says where the model is (`<id>.old`)
and that the next start puts it back; the new export is deleted by that start's cleanup.

Limits: a re-import needs disk room for two copies of the model until the swap. The swap
on Windows, with the model loaded, works (QA pass 12, also with the Explorer open on the
model folder).

### A ControlNet file

A ControlNet (`SafetensorsInfo::ModelType::ControlNet`) follows the same thread and the
same script protocol, with these differences:

| | A model | A ControlNet |
|---|---|---|
| Destination | `models/imported/<id>/` | `<config.controlnetDir>/<id>/` (`ModelImporter::setControlNetDir()`, set by `MenuController` at each import) |
| Id | sanitized file stem, `_2`, `_3` when another model has it | sanitized file stem without a final `_fp16` (`import_plan::controlNetId()`); the same name **replaces** the ControlNet, there is no `_2` |
| Staging | only for a re-import | always: the export is written to `<id>.staging` and becomes `<id>` when complete (`import_plan::installStaged()`) |
| Script | `import_model.py --arch ...` | `import_model.py --kind controlnet`, which calls `export_controlnet()` |
| Steps | Analyze, Python, Export, Validate, Verify | the same without Verify: `verify_model.py` knows only full models, so the first run in the app is the test |
| After `Done` | added to the registry | nothing registered: the generator screen watches the folder (docs/10_pipeline/controlnet.md, "Where ControlNets are found") |

The id keeps no `_fp16` because the export is fp16 whatever the file was, and the two
published files of one ControlNet (`..._canny.safetensors`, `..._canny_fp16.safetensors`)
are then one ControlNet, with the id presets and the generation data of images already
use. The plan (`planControlNetImport()`) is in `domain_tests`.

Staging is what keeps a half-made folder out of the card: `controlnet::scan()` lists
every folder with a usable `controlnet.json`, and leaves out `<id>.staging` and
`<id>.old`. A staging folder left by an earlier attempt on the same file (size and
hash, as for a model) is resumed within the session; the ones left at app start are
deleted (`removeStagingDirs(config.controlnetDir)`).

The whole cleanup at start (`MenuController::registryPathAfterCleanup()`: `<id>.old` put
back or removed, staging folders deleted, for models and ControlNets) is done by the
first instance of the app only (`Logger::isPrimaryInstance()`, the instance that holds
the log). A second instance leaves everything as it is: a staging folder or an
`<id>.old` can belong to an import running in the first. Two instances started from two
working folders each hold their own log and both count as first.

Replacing a ControlNet that exists goes through the replace guard like a model: it may
be loaded with the model in use (its session is part of the cached model), so the swap
waits for a running generation and unloads first. A new ControlNet is moved in directly.

SD 1.5 and SDXL ControlNets are both imported (SDXL since 2026-12-04, evening; the
family is read again by the export script from the ControlNet's own configuration). One
of another family (SD 2, for example) reaches the export script, which refuses it with
its own sentence. An SDXL ControlNet is traced in fp32 like the others: the full-size
one (2.5 GB in fp16) needs about 12 GB of memory for two minutes.

The dialog shows `ControlNet  ·  SD 1.5  ·  F16   (auto-detected)` in the Arch row once
the file is chosen, and a list of four steps. (For a LoRA file the row says `LoRA  ·
not imported here (put it in the LoRA folder)`, and Import refuses it.) The export is one component, so the bar
does not show `1/1` (it would be full from the start): it stays at the middle of the
export step with the moving band.

Checked (2026-12-04, Linux): the script alone, `import_model.py --kind controlnet` on
`control_v11p_sd15_canny_fp16.safetensors`, ends in 48 s with a peak of 7 GB of memory.
Not checked: a whole import from the window; see `qa.md`.

### Cancellation

`ModelImporter::cancel()` sets `cancelRequested_` and calls `Subprocess::kill()` on the active subprocess immediately. The thread checks `cancelRequested_` between steps and after each line read.

- **Every step has an active subprocess, venv setup included.** `PythonEnvManager::setup()`
  takes a `RunControl` (cancel flag + `onProcess` hook); each command it runs goes through
  `runToCompletion()` (`Subprocess.hpp`), which hands the process to the importer before it
  starts and withdraws it when it ends. Cancel during "Setting up Python" therefore kills
  `pip` at once instead of waiting for it. A cancelled setup writes no sentinel: the next
  import updates the half-installed venv in place. The modal shows "Cancelled.".
- **`kill()` takes down the whole process tree.** POSIX: the child is the leader of its own
  process group (`setpgid`) and the group is signalled. Windows: the child is started
  suspended inside a Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) and
  `TerminateJobObject` is used; if the job cannot be created or assigned, it falls back to
  `TerminateProcess` on the single process. Killing only the direct child left
  `verify_model.py` (under `import_model.py`) and pip's workers running, and since they
  held the output pipe, `readLine()` kept blocking after the cancel.
- **The export goes through `runToCompletion()` too**, with the protocol lines handled in
  its `onLine` callback and the scripts folder as working directory. Before, the export
  had its own copy of that loop, which on a cancel seen after a line left without waiting
  for the process: the state said `Cancelled` while Python could still be writing, and on
  Linux the child stayed as a zombie until the next import.
- **`Cancelled` is set only once the process has ended.** After a cancel
  `runToCompletion()` calls `Subprocess::terminateAndReap()`: POSIX, `SIGTERM` to the
  tree, `SIGKILL` after about half a second for a process that ignores it, and the child
  is reaped; Windows, the job is terminated (which cannot be refused) and the process
  waited for. So the same file imported again at once plans its resume on a folder that
  no longer changes. Tested on Linux with a stand-in Python that ignores `SIGTERM` and
  keeps printing; a real import cancelled on Windows has not been seen since this change.
- `runToCompletion()` reports through `RunReport` whether a process was started (a process
  can itself exit with -1, the value of `kRunLaunchFailed`).
- `kill()` may be called from any thread; everything else on `Subprocess` belongs to the
  thread that started it.

---

## ImportedModelRegistry (`src/import/ImportedModelRegistry.*`)

JSON-backed list of successfully imported models. Stored at:

```
models/imported/registry.json
```

Schema:

```json
{
  "models": [
    {
      "id":         "animagine_xl_v3",
      "name":       "animagine_xl_v3",
      "arch":       "sdxl",
      "onnxPath":   "animagine_xl_v3",
      "importedAt": "2025-05-01T12:00:00Z"
    }
  ]
}
```

`onnxPath` is stored **relative to the directory holding `registry.json`** when the model
lives under it (always the case for in-app imports), using `/` separators, so the app folder
can be moved, mounted under another drive letter, or shared between the Windows and Linux
builds. A model outside that directory keeps an absolute path. In memory
(`ImportedModel::onnxPath`) the path is always resolved.

Registries written before this change hold absolute paths and still load. If such a path no
longer exists, the directory with the same name next to `registry.json` is used instead; the
entry is rewritten in relative form on the next `add()`.

An entry whose directory is missing (deleted, or a share that is not mounted) is left out of
`list()`, kept in `registry.json`, logged as an error and returned by `missing()` (id, name,
path). The Generate screen names it in a note on the Model card (`SettingsPanel::unavailableModels`:
`Unavailable: <name> (folder missing)`, or `N models unavailable (folders missing)`). A
generation asked for a folder that is not there fails at once with `Model folder not found:
<path>` (`runPipeline`).

A file that cannot be read (not JSON, or without a `models` list) gives an empty list,
`unreadable()` true and one error line in the log. The file is first copied to
`registry.json.corrupt` (`JsonFileIO::preserveCorrupt`, as for `config.json` and
`presets.json`; `registry.json.corrupt.2` and so on when a copy of an earlier repair is
there): the next `add()` writes a registry from the empty list, and the `.bak`
of that write only survives one save. A file that is not JSON at all is not copied to
`.bak` by that write: the `.bak` of the save before, a good list, stays. A file that is absent is a first start: nothing is
kept and nothing is logged.

`rebuildFromFolders()` registers the finished exports found next to the file; the app
calls it only when the registry was unreadable or absent ("A finished export that is not
registered").

`add()` replaces any existing entry with the same id. Registry is loaded at startup and saved
after every `add()`. `add()` reads the file again before it changes and saves the list, so a
model registered by a second instance of the app (each has its own copy of the list) is not
erased by the first one's next import; if the file has become unreadable meanwhile, the list in
memory is saved.

---

## ImportModelModal (`src/ui/widgets/ImportModelModal.*`)

Overlay modal following the `SettingsModal` action-flag pattern.

| Control | Behaviour |
|---|---|
| Browse button | Sets `browseRequested` flag; controller calls the OS file picker and writes back `filePath`, and `pickedInspection`: the file's header read at once (`SafetensorsInspector::inspect`, no tensor data, on the window's thread) |
| Arch row | Read-only: what the file is, from its header, as soon as it is chosen and then from the import's own analysis (`import_plan::archRow`, in `domain_tests`; until 2026-12-08 the row stayed on `Auto-detected from file on import` until Import ran). A file whose header cannot be read keeps that text, and Import says why |
| Import button | Sets `importRequested` when a file is selected and no import is running, also after a finished, failed or cancelled one |
| Cancel button | Sets `cancelRequested` while import is running |
| Close button | Sets `closeRequested`; ignored while import is running. During an import it is drawn disabled, with "The dialog stays open during an import. Cancel to stop it." left of the buttons |

End of a run: `Done` in green, `Failed` in red with the reason and, under it, the path of
`export.log` (both word-wrapped, the reason on up to 4 lines and the path on up to 3,
never cut to one line); `Cancelled` in a neutral colour with the step it stopped in marked
"(cancelled)". Picking another file resets the importer, which clears the previous result.

`export.log` is appended across runs, because a resumed export continues the log of its
first half. Each run therefore starts with a dated line (`import_plan::runHeader`):
`===== import 2026-12-03 21:04:05 | model.safetensors | resume =====` (`full` for any
other mode). The error of the last run is the one under the last such line.

The line under the steps shows the last line of the script output that is not a Python
warning (`import_plan::statusLine`): the export prints dozens of tracer warnings, each
followed by the source line it points at, and that source line used to be shown.

The dialog shows the elapsed time and no "time left": the steps are too uneven for an
estimate that holds (learned from the text-encoder step, it said "~14:35 left" for an
import of 1:15, QA pass 12). The bar fills step by step, and while an import runs a
lighter band sweeps the filled part, so the bar does not look stuck during the UNet
step. The band says the import is alive, not how far it is.

`MenuController::handleModalActions()` registers a `Done` import before it handles any
dialog action, because close, browse and import all reset the importer.

`syncFrom(importer)` is called by `MenuController::renderOverlay()` each frame to pull the latest log lines and status message before rendering.

---

# Import script (`scripts/import_model.py`)

Unified Python entry point wrapping the existing per-architecture export scripts.

```
python import_model.py --input <file> --output <dir> --arch auto|sd15|sdxl
```

### PROGRESS: protocol

The C++ parent reads stdout line by line and classifies each line:

| Prefix | Action |
|---|---|
| `PROGRESS:analyzing` | State → Analyzing |
| `PROGRESS:exporting_sd15`, `PROGRESS:exporting_sdxl` or `PROGRESS:exporting_controlnet` | State → Exporting |
| `PROGRESS:validating` | State → Validating |
| `PROGRESS:verifying` | State → Verifying |
| `VERIFY:ok\|warn\|fail:<check>:<detail>` | Parsed into a `VerifyCheck`; not logged |
| `PROGRESS:done` | State → Done |
| `ERROR:<msg>` | Sets status message; state → Failed after subprocess exits |
| (anything else) | Appended to log buffer |

### Verification (`scripts/verify_model.py`)

Between `validating` and `done`, the import runs a real inference smoke test that
loads the exported ONNX in ORT and gates registration. A hard failure exits the
script non-zero. See `docs/50_export/export_validation.md` for the full check
table. This is what catches an export that produces all its files but does not
actually work (e.g. fp16 text-encoder attention collapse).

### Architecture detection

If `--arch auto`, the script reads the safetensors header directly (no torch needed) and searches for `conditioner.embedders.1.` (SDXL) or `model.diffusion_model.` / `cond_stage_model.` (SD 1.5). This mirrors the C++ `SafetensorsInspector` logic and serves as a fallback when C++ detection returns Unknown.

### Capabilities block

After export completes, `import_model.py` extends `model.json` with:

```json
{
  "type": "sdxl",
  "vae_scaling_factor": 0.13025,
  "capabilities": {
    "vae_encoder_available": true,
    "lora_compatible": true,
    "hires_capable": false,
    "pixel_hires_capable": false,
    "verified": false,
    "components": {
      "text_encoder":   { "dtype": "fp32" },
      "text_encoder_2": { "dtype": "fp32" },
      "unet":           { "dtype": "fp16" },
      "vae_decoder":    { "dtype": "fp16" },
      "vae_encoder":    { "dtype": "fp16" }
    }
  }
}
```

It also writes a top-level `verification` block recording what the smoke test
really established for each component:

```json
"verification": { "text_encoder": "ok", "unet": "skipped", "vae_decoder": "ok" }
```

Values: `ok` (ran and passed), `warn` (ran with a concern, or could not be
executed — see the import log), `skipped` (deliberately not run), `not_run` (the
verifier never reported on it: crash, timeout, missing script). SDXL adds
`text_encoder_2`.

`capabilities.verified` is `true` only when every component is `ok`. In the
light state the import venv has the CPU-only `onnxruntime`, so the fp16 UNet
check is skipped and `verified` is `false`: it means "not fully checked", not
"broken". In the CUDA state ("The two states" above) the check runs on the card. Models imported before the block existed carry an unconditional
`"verified": true` that proves nothing; without a `verification` block they are
treated as unchecked.

The C++ side reads only `verification.unet` (`sd::ModelConfig::unetChecked`,
`SdModelConfig.cpp`; absent or malformed → `false`, never a load error). It is
used for one thing: when the UNet returns NaN on **every** image of a run and the
UNet was not checked, the error says the export itself may be broken and to
re-import, instead of suggesting another seed (`runPipeline()`).

`lora_compatible` is measured (`import_model.py::_detect_lora_compatible`). The
runtime `LoraInjector` patches a layer only when the ONNX graph stores it as a
named **external** initializer and the companion `<component>_weights.safetensors`
holds a base weight under exactly that name with the same element count. The
import counts, per LoRA component (`text_encoder`, `unet`, SDXL `text_encoder_2`),
the companion entries that satisfy this, reading only the graph and the
safetensors header, and logs `LoRA base weights usable for <component>: N/M`.
The flag is `true` when at least half of the **UNet**'s entries are usable (a
healthy export is near 100 %, one whose initializers were renamed is near 0 %). A
text encoder below that only warns: LoRA then applies to the UNet alone. A file
that cannot be inspected also only warns and leaves the flag `true` (fail open,
unlike the hires flags: a wrong "not compatible" hides a feature the user cannot
re-enable). Before this check the flag was always written `true`.

`hires_capable` is derived from the actual exported graphs
(`import_model.py::_detect_hires_capable`): `true` only when **both** the UNet and
VAE decoder carry dynamic H/W axes. SD 1.5 always qualifies; SDXL qualifies from
its default (dynamic-spatial) export, while a `--static` SDXL export is `false`.
The C++ side reads it into `ModelCapabilities::hiresCapable`, which **defaults
`false`** when the key is absent — models imported before this key existed are
treated as static, unlike `vae_encoder_available` / `lora_compatible` whose
absent-key default is `true`. The hires feature (pipeline + UI gate) is
arch-agnostic and keys off this flag; the SDXL pass additionally swaps per-pass
`time_ids` and caps the scale at 1.5× (VRAM ceiling).

`pixel_hires_capable` is a **second, finer** flag derived from the VAE **encoder**
graph (`import_model.py::_detect_pixel_hires_capable`, probing the `image` input for
dynamic H/W). Pixel-mode hires decodes the base, bicubic-upscales in RGB, and
**re-encodes** — so it needs a dynamic-shape encoder on top of the dynamic UNet +
decoder that `hires_capable` covers. A model can be `hires_capable` but **not**
`pixel_hires_capable`: every SDXL export before the dynamic-encoder change (static
1024 encoder) is exactly that. SD 1.5 (dynamic encoder) derives `true` automatically.
The C++ side reads it into `ModelCapabilities::pixelHiresCapable` (absent-key default
`false`); the UI gates the **Pixel** upscale-mode option on it (disabled + "re-import
for Pixel" hint when absent) and forces the requested mode to **Latent** otherwise.
The pipeline has **no silent fallback**: a pixel-mode request against a static encoder
(possible only via preset/headless, since the UI gates it) hard-errors with a named
cause — "needs a dynamic-shape VAE encoder … re-import … or switch to latent"
(`SdPipeline.cpp` runPipeline catch), preserving the reproducibility contract that
output must match the requested mode.

---

# Directory layout

```
models/
  imported/
    registry.json
    <model_id>/
      text_encoder.onnx[.data]
      text_encoder_2.onnx[.data]   (SDXL only)
      unet.onnx[.data]
      vae_decoder.onnx[.data]
      vae_encoder.onnx[.data]
      <component>.onnx.complete    (export finished for that component; gates --resume)
      import_source.json           (source checkpoint fingerprint: size, sha256, mtime, path)
      model.json                   (includes capabilities block)

<config.controlnetDir>/            (default: controlnets/)
  <controlnet_id>/
    controlnet.onnx[.data]
    controlnet.json                (kind, type, down_block_residuals)
    import_source.json, export.log
  <controlnet_id>.staging/         (an import in progress; never listed)
```

---

# Python prerequisites

Python is **not** required at runtime. It is only required when running the import pipeline.

- **Supported version**: Python 3.11 or 3.12 (3.10 was accepted until the pins of 2026-12-08: torch and accelerate of that set have no 3.10 version)
- **Unsupported**: Python 3.13+; newer dependency resolution can leave CLIP weights on the PyTorch `meta` device during export. The bound is the same on every platform (`PythonEnvManager::supportedVersion()`); until 2026-12-06 the Linux build accepted 3.13 and later.
- **Must be on system PATH** (`python` / `python3` / `py`)
- The venv and all packages are managed automatically after Python is installed

Required packages (installed automatically into the managed venv):

```
torch==2.15.0
diffusers==0.43.0
transformers==5.27.0
onnx==1.23.2
onnxscript==0.7.2
onnx_ir==1.2.0
onnxconverter-common==1.16.0
onnxruntime==1.32.0
safetensors==0.8.0
accelerate==1.16.0
```

The versions are **pinned exactly** to the set the registered exports were made and
checked with (Windows, Python 3.12). With lower bounds only, a venv rebuild pulled
torch 2.15 / onnx 1.23 / onnxruntime 1.32 and the same checkpoint exported to a
different image for the same seed (QA pass 4, F3). `onnx_ir` is a dependency of
`onnxscript`, pinned because it builds the exported graph. `onnxconverter-common`
converts the SD 1.5 UNet to fp16 after its fp32 export
(docs/50_export/export_overview.md). `onnx` is 1.23.2 and must not go back to
1.21.0: that version damages the weight files it writes on Windows (same doc). numpy, protobuf and
huggingface_hub are left to pip. The set has run on Python 3.12 only; 3.11 is accepted
and has not been tried. Changing the file changes the requirements signature, so the
next import updates the venv in place.

The set dates from 2026-12-08. Before it: torch 2.11.0, diffusers 0.34.0, transformers
4.46.3, onnxscript 0.7.0, onnx_ir 0.2.1, onnxruntime 1.25.1, safetensors 0.8.0rc0,
accelerate 1.13.0. What was seen when it changed, on Linux with one SD 1.5 checkpoint
(`perfectdeliberate_v5SD15`, the command-line script, torch on the CPU): the export
takes the same time (86 s); every weight file (`*.onnx.data`,
`*_weights.safetensors`) is the same file as before and only the four `.onnx` graphs
differ; twelve images made with both exports on the card are the same files (the
harness's five cases with a LoRA, a ControlNet, hires in both modes, an Edit with a
mask, a prompt per region, a prompt of two chunks), with the same LoRA counts. So the
goldens of an SD 1.5 model stay valid. Not seen on Linux: an SDXL export (it does not
fit in that computer's memory), a ControlNet import, the import through the dialog
(`qa.md`).

diffusers and transformers were first set to 0.39.0 and 4.57.6 (the last
transformers 4; it needs `huggingface-hub` under 1.0, which diffusers 0.40 and later
do not accept), because with 0.43.0 and 5.27.0 the import stopped at the text encoder:
`text_encoder has 196 meta tensor parameter(s)`, the check of `export_env.py`. The
cause was a patch of the export scripts themselves. transformers 5.6 and later
flattened `CLIPTextModel` (no nested `text_model`; its weights are named
`embeddings...` where they were `text_model.embeddings...`), and diffusers handles
that: it looks for a `text_model` attribute and removes the prefix from the
checkpoint's keys when there is none. `patch_clip_text_model_compat()` added that
attribute to the class, so diffusers kept the prefix, no key matched and no weight was
loaded. The patch is removed; with 0.39.0 and 4.57.6 the export without it is the same
files as with it.

A flattened text encoder would give the exported graph and the LoRA base-weights file
names without `text_model.`, and the app matches a LoRA's `lora_te_text_model_...`
keys against those names (the import's own `LoRA base weights usable` count does not
see it: it compares the export's two files with each other). So the text encoder
wrappers of both export scripts pass the model through `with_text_model_names()`
(`export_env.py`), which puts a flattened model back under a `text_model` attribute
and leaves any other as it is. Seen on Linux with the same SD 1.5 checkpoint and
diffusers 0.43.0 + transformers 5.27.0 (huggingface-hub 2.6.0 and tokenizers 0.23.3
chosen by pip): every file is the same as the 0.39.0 + 4.57.6 export's except
`text_encoder.onnx`, whose inputs, outputs and weight names are the same and whose
graph is built otherwise (1178 nodes for 1196); the golden harness's six images, the
LoRA case included, are the goldens' files. The twelve images above were made with
0.39.0 + 4.57.6, and of them only the harness's were made again. Not seen with this
set: an environment built from the pins file alone (the trial one was brought up in
place), and as before SDXL, whose two text encoder wrappers were changed the same way
and never run.

The Python `onnxruntime` sends usage data to Microsoft by default since 1.31 (Linux
package; docs/00_overview/build_system.md). `export_console.py` (imported first by
every export module) and `ort_probe.py` (the check scripts) set
`ORT_DISABLE_TELEMETRY=1` before the library is loaded; an import started by the app
also inherits the variable from the app.

---

# Invariants

- Never register a model that failed verification — `Verifying` hard-failure →
  `Failed`, and `add()` is gated on `State::Done`
- Never treat file/shape validation as proof a model works — `verify_model.py`
  runs a real forward pass for that
- Never use `.safetensors` in the inference pipeline — ONNX only
- Never place the venv on a network or shared drive — use `localDataDir()` which resolves to `%LOCALAPPDATA%` on Windows
- Never call `ImportedModelRegistry::add()` before `ModelImporter::getState() == Done`
- Never read `getOutputDir()` / `getModelId()` before `State::Done`
- Never add a ControlNet to the registry: it is found by its folder
- Never export a ControlNet straight into `<controlnetDir>/<id>/`: the folder would be listed before it is complete
- Never regenerate the sentinel file manually — it is written only by `PythonEnvManager::setup()` on full success
- Never change the environment's packages, or run its Python for an export, without holding a `PythonEnvUse`
- Never read the environment's state files or call `isReady()` from the UI thread while drawing — the row uses `PythonEnvSwitch::situation()`
- Never write the pip commands of a state change in `PythonEnvManager` or a caller — they come from `pyenv::pipCommands()`
- Never install `onnxruntime` and `onnxruntime-gpu` side by side, and never hard-code a torch or ONNX Runtime version for the CUDA state — both states read the pins file
