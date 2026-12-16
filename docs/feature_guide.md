# Feature guide

What the app can do and how to do it, in the window and from the command line. Written
for someone, or an agent, who has the built app and not the source. A copy is put in
the app folder at each deploy, as `FEATURES.md`.

This guide says how to use a feature. How a feature works, and what was measured, is in
the doc named at the end of its section (`docs/` of the source tree).

The app generates images on the computer itself with Stable Diffusion models (SD 1.5
and SDXL). Nothing is sent anywhere. Python is needed to import a model, not to
generate.

The supported build uses an NVIDIA graphics card through CUDA (CUDA Toolkit 13 and
cuDNN 9 for CUDA 13 installed). `PATH` must lead to the cuDNN for CUDA 13 only: a
cuDNN for CUDA 12 has the same file names, is loaded without a word when it comes
first, and gives slightly different images. The prompt enhancer runs on the processor
when its model's `genai_config.json` names no provider (the usual model) and then needs
nothing of CUDA; a model set up for CUDA has been tried by nobody. If the CUDA libraries are not found the app still runs, on the
processor and about twenty times slower: the log then has an `ERROR` line `CUDA EP
unavailable, falling back to CPU` with the reason, and `Session EP : CPU`. On the
processor an SD 1.5 model gives a correct image (about 4 s a step); an SDXL model
takes about 25 s a step and nobody has looked at its image for a full prompt. A DirectML
build, for other cards, can be made but is not supported for now: it is not tested.

---

# Where things are

All paths are relative to the app folder (the folder of the executable), which is also
the working directory of every run, whatever folder it was started from.

| What | Where |
|---|---|
| Executable | `image_generator.exe` (Windows), `image_generator` (Linux) |
| Log | One file per run in the `logs` folder beside the executable, never written over: `logs/<date>_<time>_<kind>_<process>.log`, the kind being `window` or the command's name (`2026-12-13_18-09-48_import_143990.log`). A command prints the path of its log as its last line (`Log: ...`); one that logs nothing (`help`, `--version`, `list`, a command line that is refused: `bad command line: ...`, printed once, on the error output only) makes no file. The first line has the time and the process, the second names the build, as `--version` does; a third says when another Image Generator of the same folder is running beside it. A run that writes more than 20 MB goes on in `<same name>.tail.log`, which starts again each time it is full: the first file keeps the start of the run, the tail its end. At each start the logs of earlier runs are removed past the 30 newest, past 14 days, or past 200 MB in all, the 5 newest always kept and never one whose run is still going; other files of the folder are not touched. The `Image_generator.log` of earlier versions is removed from the app's folder. A crash ends the log with a `[CRASH]` line: on Linux the signal (`[CRASH] SIGSEGV`), on Windows the exception, the module and the offset it came from (`[CRASH] exception 0xC0000005 (access violation, writing 0x0) in nvcuda64.dll+0x1a2b3c, thread 4321; minidump <run>.dmp`), with a minidump `<same name>.dmp` beside the log, and the exit code is the exception's (`-1073741819` for `0xC0000005`); a log line `Crash trace: the crash filter had been replaced` says a library had put its own in its place. A crash that Windows ends at once (heap corruption `0xC0000374`, a stack buffer overrun) leaves no line: the Application Error of the event log has it. A line is `[date time.milliseconds][INFO] text` (or `WARN`, `ERROR`); a line written by a job carries its name after the level: `[INFO][job 3]` for the third generation, upscale, detail, sheet or recolour of the window's session, `[import]`, `[train]`, `[python]` (the Python setup), `[sheet]` (the sheet of the epochs), `[llm]` |
| Settings | `config.json` (folders, last model, per-model defaults). It can be edited by hand while the app runs: the window reads it again the next time it changes a setting itself (another model selected, Save in Settings...) and keeps the edit; restart the app to have it at once. An edit that leaves a file the app cannot read is put aside as `config.json.corrupt` and the settings in use are written back. If the file cannot be written, a banner **Settings not saved** says so once; the settings stay in use until the app is closed, and the banner goes when a later change is written |
| Presets | `presets.json`. A preset that could not be written to it is said in the banner ("Preset not saved", after the generation when one is running): it is in the menu until the app is closed |
| Imported models | `models/imported/<id>/`; the list the app shows is `models/imported/registry.json` |
| ControlNets | `controlnets/<id>/` |
| Detectors (pose, depth) | `detectors/<id>/`, each with a `detector.json` |
| Upscalers | the upscaler folder of the settings window (default `upscalers/`; `.onnx` with a `.json` beside it) |
| LoRA files | the LoRA folder of the settings window (default `loras/`) |
| When these lists follow the disk | A model imported, a LoRA, an upscaler, a ControlNet or a detector put in its folder (or removed) while the window is open shows within a second or two, each list on its own; Save in Settings reads them all again |
| Generated images | the output folder of the settings window (default `assets/generated/`), as `img_<timestamp>.png`; a batch writes `img_<timestamp>_1.png` to `_N.png` |

A model is listed only when it is in `registry.json`: copying a folder into
`models/imported/` is not enough. A command takes any model folder with `--model-dir`.

---

# The window

Start the executable without arguments. The first screen has **Generate Images**,
**Import Model** and **Train a LoRA**.

The Generate screen has a rail of cards on the left and the result on the right.

| Card | What it holds |
|---|---|
| `MODEL & LORA` | the model, and a LoRA button that opens the list of LoRA files of the model's family, each with a tick and a strength |
| `PROMPT` | the positive and negative prompts; **Classic** (one field) or **Blocks** (Character, Outfit, Pose, Scene, Lighting, Style); the token count; under the positive field, a grey line starting with "→": the prompt as the model gets it, with the model's quality boosters |
| `EDITING SOURCE` | only after **Edit** on an image: strength, mask tools, Recolour, "Extend the image" |
| `SIZE` | five named sizes and two fields, width × height |
| `SAMPLING` | sampler, schedule, steps, CFG scale, number of images, the Contact sheet switch |
| `HIRES FIX` | a second pass at a larger size: scale, strength, mode (Pixel, Latent, Upscaler) |
| `CONTROLNET` | an image that guides the composition (edges, pose, depth) |
| `SEED` | the seed and its lock |

The **Generate** button is at the bottom of the rail; `Ctrl+Enter` does the same from
anywhere. It reads **Edit Image**, **Inpaint** or **Outpaint** when an editing source,
a mask or a side to extend is set. During a run the result panel shows the image
forming and a **Cancel** button.

Under the image, the action bar acts on the selected image: **Edit**, **Delete**,
**Info**, **Reuse**, **Detail**, **Upscale** (with a ×2 / ×4 button). Under it, the
gallery of the output folder, newest first: click selects, the wheel scrolls, **Grid
view** shows a wall, `Ctrl+click` marks images for a contact sheet. The Left and Right
arrows go to the previous and the next image, Up and Down move by a row in the grid,
Home and End go to the newest and the oldest; while a text field has the focus the keys
stay with it.

**Delete** acts at once and moves the image to the `trash` folder of the output folder.
**Undo**, beside the buttons until another image is selected or a run starts, brings it
back. An image stays 30 days in the trash, then is removed for good when the app
starts. `trash\deletions.jsonl` keeps one line per deletion (when, the file, its
generation data) and is never emptied.

The gallery's thumbnails are kept in the app's data folder (`thumbs`, on Windows under
`%LOCALAPPDATA%\ImageGenerator`), so a start does not read every image again. The
folder can be removed at any time: it is made again.

The top bar has the presets (apply, **Save**), **Settings** (output folder, LLM folder,
LoRA folder, upscaler folder) and a meter of the graphics card's memory. On Windows with an NVIDIA card, Settings also has a row **Python packages**: "Install CUDA packages" (2.1 GB to download, asked twice) makes every import check the model on the card, "Back to light" undoes it; the same as `python-env`.

`Escape` closes what is open (a list, a field, a dialog) and only then goes back to the
menu; never during a generation.

---

# The command line

Every feature that makes an image can run without the window:

```
image_generator COMMAND [flags]
image_generator help              the commands
image_generator help COMMAND      the flags of one command (also COMMAND --help)
image_generator --version         which build this is: its commit, its day, CPU or CUDA
```

Without anything after it, `image_generator` opens the window. A command prints its log
to the console and to its file of the `logs` folder (named on its last line), and ends
with exit code 0 when it worked, 1
on an error (the last `ERROR` lines of the log say why). `detail` alone has a
third one, 2, when it found nothing to redraw and wrote no file.

**A graphics card already in use.** `generate`, `sequence`, `upscale`, `sharpen` and `detail` read
the card before they load anything. When other programs hold 3 GB of it or more (the
window with a model loaded, another command, a game), the command does not start: it
prints `<command> not started: The graphics card is already in use. 9.8 of 12.0 GB are
taken by other programs. This run may be slow or fail. --allow-busy-card runs it
anyway.` and ends with exit code 3. With `--allow-busy-card` the same text is a
`warning:` line and the run starts. `train start` has the same flag for its own check
of the card (`CANNOT START: The graphics card is in use: ...` without it). The CPU build
never looks at the card, nor does `detail --boxes-only`.

**Ctrl+C** stops a command, which prints `<command>: stopped` and ends with exit code
130. A generation, a sequence, an upscale, a sharpen, a training, an import and `enhance` stop as
with Cancel or Stop in the window (no image is written; the training's record says
stopped; an import leaves a folder a later import of the same file resumes) and print
`stopping (Ctrl+C again ends it at once)` first; a second Ctrl+C, or ten seconds
without an end, ends the process at once. `enhance` stops at the next word of the
answer: a Ctrl+C while the model is still reading the request takes a few seconds.
The other commands are ended at the first.
A file a command had finished before the stop stays: the `--boxes` image of `detail`,
written at the detection, is there after a Ctrl+C during the redraw.

A bad command line stops the run before anything is loaded, with `bad command line:`,
what is wrong and the help line to type: a word that is no command (`unknown command
generat`), a flag the command does not have (`unknown flag --cfg for generate`: the flag
is `--guidance`; a flag of another command is refused too), a value flag without its
value, a number that is not one (`--steps: a whole number from 1, not abc`), and a
word that is the value of no flag (`unexpected word "stone" after --prompt a: a value
with spaces needs quotes`): a prompt of several words goes between quotes, and the
script that starts the app must keep them.

Until 2026-12-10 the commands were flags (`--headless-generate`, `--headless-train`...).
Such a command line is refused with a message that says so. What changed with them:
- `--model` is the id of a model of the list in every command and `--model-dir` a
  folder; in the same way `--lora` is the name of a LoRA of the LoRA folder and
  `--lora-file` a file, `--controlnet` the name of a ControlNet of the ControlNet
  folder and `--controlnet-dir` a folder;
- the folder of a whole list has a plural flag: `--loras-dir`, `--upscalers-dir`,
  `--detectors-dir`, `--controlnets-dir` (before: `--lora-dir`, `--upscaler-dir`,
  `--detector-dir`);
- the commands read the app's settings (below), so a `generate` without `--steps` or
  `--guidance` takes those of the settings and adds the model's quality boosters to
  the prompt: it no longer makes the image it made before;
- `generate` needs `--out`; a path that is not absolute is counted from the folder the
  command is typed in ("Paths" below); a value that is not a number, and a
  `--hires-mode` that does not exist, are refused;
- `--input` and `--output` are gone (`--in`, `--out`); the thresholds of the edges are
  `--canny-low` and `--canny-high` everywhere; `--max` of `detail` is `--max-regions`,
  `--cell` of `sheet` is `--cell-size`; `info` and `train delete` take their file or
  name right after the command.

| Command | What it does |
|---|---|
| `generate` | one generation (or a batch), with everything the window can set. For testing, `--debug-gpu-error-exit` makes it leave as after a GPU error: `Exit after a GPU error: nothing more is released, the process ends now.` in the log, `Log: ...` last, nothing released, the process ended at once with the run's exit code. `--debug-ort-profile PREFIX` turns ONNX Runtime's profiler on for each session of the model: one file per session, `PREFIX_<session>_<time>.json` (Chrome trace format, the time of every node of every call), written when the session ends |
| `upscale` | enlarges an image |
| `detail` | redraws the small faces of an image made by the app |
| `sharpen` | enlarges an image made by the app and redraws its detail at the larger size: the hires pass, given to a finished image, with the model, the prompt, the settings, the LoRAs and the seed recorded in it (`--in FILE --out FILE`). The size is the app's choice, at most ×1.5 and what the graphics card runs well; `--scale N` and `--strength N` (0.5) set it by hand. It enlarges with the upscaler chosen in the window, `--upscaler ID` for another, `--no-upscaler` for a plain resize. A plain image sharpened is the one `generate --hires` makes with the same seed, scale and mode. Refused, with the reason, for an image without the app's data, already sharpened, upscaled, or of which only a part was redrawn: one line `sharpen: <file>: <reason>`, exit code 1, nothing written |
| `recolour` | gives a masked area a new colour |
| `sheet` | makes one image of several, side by side |
| `info FILE` | prints the generation data of an image |
| `enhance` | rewrites a prompt with the language model, as **Enhance** in the window (`--model ID --prompt "TEXT"`, and `--negative "TEXT"`, `--instruction "TEXT"`, `--llm-dir DIR`, `--json FILE`, `--allow-busy-card`). The model gives the family the rewrite is written for and, without `--instruction`, its own hint of the settings; the language model is the one of the settings (Settings, LLM folder, with Enhance on) or the folder `--llm-dir` names. It prints `positive: ...` and `negative: ...`, the two texts the window would put in its fields (the answer's negatives are added to `--negative`; one that is a sentence or names the subject is left out and printed as `negative left out: ...`), then `enhance OK`; `--json FILE` also writes them (`model`, `instruction`, `positive`, `negative`, `leftOut`). Each call starts from nothing: it does not know the earlier ones. `enhance failed: this build has no language model` on a build without it (the Linux ones), `the language model could not be loaded from ...` for a folder that is not one. It needs the build with the language model: not run yet, its first run is the next Windows pass |
| `list WHAT` | prints what is installed, to choose from before a run: `models`, `loras`, `controlnets`, `upscalers`, `detectors` or `presets`. It reads the app's settings as the other commands do (each folder has its flag; `--presets FILE` for another presets file) and writes nothing in the app's folder. After `Settings:` and `From:` (the file or folder read) and the count, one line per thing: first what a command takes to name it (`--model ID`, `--lora NAME`, `--controlnet NAME`, `--upscaler ID`, `--detector ID`), then `key: value` pairs. A model: its name, family (`sd15`, `sdxl`), `runs` (no for a family this version does not know), `inputImage` (img2img, inpainting, Detail), `loras`, `anySize` (another size than its own, hires), `pixelHires`. A LoRA: family, the words it is called with, `wordsExact` (yes: written at its training; no: the most used tags of its training images, a hint). A ControlNet: family and what it `reads` (edges, pose, depth). An upscaler: scale, `inUse` (the one a run takes without `--upscaler`), tags, description. A detector: its task. A preset: its id, model, steps, guidance, sampler, schedule, size, ControlNet. A file or folder that is there and not usable is a line `not listed: NAME (why)`. `--json FILE` also writes the list as one JSON document (`list`, `from`, `items`, `notListed`), with the paths and a preset's prompts as well. Ends with `list OK` |
| `delete --in FILE...` | moves images of the output folder to its trash, as **Delete** in the window: only a file directly in the output folder (the one of the settings, or `--output-dir DIR`), with a line in the record of deletions; it comes back for 30 days. One line per image (`Deleted: ... (in the trash as ...)`, or `NOT DELETED: ... (why)`: not an image of the output folder, the file is not there), then `delete OK: N images in the trash` or `delete FAILED: K of N not deleted` (exit code 1; those that could be deleted are). `delete --undo` brings the last deleted image back under its name, as the window's **Undo**, and can be repeated back through the deletions; `delete FAILED: nothing restored (why)` when there is none or an image of that name is there again. The command never empties the trash |
| `detect` | runs a pose or depth detector on a photo |
| `canny` | makes the edge image of a photo |
| `window` | opens the window, as the program without a command does. For testing, `--debug-crash-after MS` crashes it on purpose that long after its first frame, to see what a crash leaves |
| `gpu-info` | prints what the app reads of the graphics card's memory |
| `python-env light` or `cuda` | brings the Python environment of the import to that state: `cuda` (Windows, NVIDIA card; about 2.1 GB to download) lets an import check the model on the card, `light` goes back |
| `import FILE` | imports a checkpoint (SD 1.5, SDXL) or a ControlNet as **Import Model** does: the Python environment set up when needed, the export, the checks, and the model added to the list of the Generate screen (an open window shows it by itself). It prints each phase, the status line and the export's steps, the checks of the model, then `import OK: <id> in <folder>` or `import FAILED: <why>`. `--controlnets-dir DIR` is where a ControlNet goes (the folder of the settings without it). Ctrl+C cancels it; the same file imported again resumes. A LoRA is refused, as in the window. One import at a time for an app folder: while another Image Generator (a window or a command) imports, it ends at once with `import FAILED: Another import is running in another Image Generator (a window or a command): wait for it to end.`; and no process started meanwhile removes what that import has written (its `.staging` folder) |
| `train start` | trains a LoRA on a folder of images with their captions, for an SDXL model of the list (`--dataset DIR --model ID --name NAME`, and `--trigger WORD`, `--preset character` or `outfit`, `--loras-dir DIR`, `--checkpoint FILE`, `--config FILE`, `--replace`). A name that is taken (its LoRA or the files of its training are there) stops it with `CANNOT START` and a line that says what `--replace` would take (`The name "..." is taken: --replace replaces the LoRA and removes the files of its training.`); with `--replace` the earlier training's files go at the start, as in the window. The LoRA folder and the model's original `.safetensors` are the app's own, read from `config.json` (the folder of Settings, the file chosen on the Train screen, else the one the import recorded); `--loras-dir` and `--checkpoint` come before them, and `--config FILE` reads another settings file, which is never written to. It first prints the settings file and the LoRA folder it uses, then its checks (`CANNOT START: …` stops it, `WARNING: …` does not, except a card that other programs use, which needs `--allow-busy-card`), the number of steps and about how long; `--check-only` stops there and makes no file. The training is 2,300 steps whatever the number of images, or the number `--length N` gives (`--length 10` for a short trial), and writes ten files along the way. It needs the CUDA Python packages. The LoRA goes to the LoRA folder as `NAME.safetensors`, the file of each epoch and the log to `NAME_epochs\` beside it. Run on Windows with `--length 10` only; the full length was run from the window |
| `train list` | prints the trainings of the LoRA folder, as the training page lists them: for each its name, what became of it (in the LoRA list and with which file, stopped or failed and at which step, how many files are left) with the size it takes, then the day, the number of images, the length and the model, then its dataset. `--dataset DIR` gives those of that dataset, then those whose dataset is not known; without it, all of them. `--loras-dir` and `--config` as for `train start` |
| `train delete NAME` | removes a training, as **Delete** on the training page: the files of its epochs, its sheet, its log and record, and the LoRA of that name in the LoRA folder. It prints each file it removes; the command itself is the yes. `--keep-lora` removes the files of the epochs and the sheet only and leaves the LoRA of the list (as **Remove its files**). A name that has no `NAME_epochs\` folder stops it with exit code 1: a LoRA that comes from elsewhere is never removed. A file in that folder that the app did not write stays, and the folder with it. `--loras-dir` and `--config` as for `train start` |

The file a command reads is `--in`, the one it writes `--out`.

**A thing of a list** is named in one of two ways: by its name in the app's list, or by
a path with another flag. A wrong name is refused with the names there are.

| | In the app's list | By a path |
|---|---|---|
| the model (`generate`, `detail`) | `--model ID` | `--model-dir DIR` |
| a LoRA | `--lora NAME` (the file's name, with or without `.safetensors`) | `--lora-file FILE` |
| a ControlNet | `--controlnet NAME` (its folder's name) | `--controlnet-dir DIR` |
| an upscaler, a detector | `--upscaler ID`, `--hires-upscaler ID`, `--then-upscale ID`, `--detector ID` | |

**The settings.** `generate`, `upscale`, `detail`, `detect` and the `train` commands are
the window without the window: they read the app's `config.json` and never write to it.
The order is always the same: a flag wins over the settings, the settings win over the
built-in value. Taken from the settings:

- the folders of the LoRAs, the upscalers, the ControlNets and the detectors (each has
  its flag: `--loras-dir`, `--upscalers-dir`, `--controlnets-dir`, `--detectors-dir`),
  and the upscaler chosen in the window;
- the steps and the CFG scale the model starts from in the window, when `--steps` or
  `--guidance` is left out: the model's own (`modelConfigs`), else the global ones;
- the model's quality boosters, added at the end of `--prompt` when it does not have
  them, as the window adds them at a generation. `--no-boosters` leaves them out.

The image's data keeps the prompt as the app read it, not letter for letter as it was
typed: without the boosters, an empty part between two commas dropped, a weight written
with two decimals (`a house,, (snow:1.234)` is kept as `a house, (snow:1.23)`). `info`,
the Info column and Reuse show that text, in the window as from a command.

The log says which settings file is read (`Settings: ...`) and what was taken from it
(`Defaults: steps 25; guidance 7; added to the prompt: ...`). With `--from-image` the
image's own values are the start, not the settings'; with `--preset` the preset's are.
`--config FILE` reads another
settings file. `--no-config` reads none and takes the built-in values (25 steps, CFG 7,
no booster, the folders next to the app): for a script whose images must not change
when a setting does.

**Paths.** A file or a folder given on the command line that is not absolute is counted
from the folder the command is typed in (`--out out.png` lands there), as for any
program. Before 2026-12-10 it was counted from the app's folder: a script that is not
started from the app's folder and gives paths counted from it has to be changed. The
folders written in `config.json` are still counted from the app's folder.

On Windows, in PowerShell 5.1, an empty `""` argument is dropped: leave `--neg` out for
an empty negative prompt. Run one heavy command at a time: two runs at once do not fit
on a 12 GB card.

---

# Generating an image

**Window.** Choose a model, write a prompt, Generate.

**Command line.**

```
image_generator generate --model <id> --prompt "<text>" --out out.png
    [--neg "<text>"] [--seed N] [--steps N] [--guidance N] [--images N] [--no-boosters]
    [--width W --height H] [--sampler NAME] [--schedule NAME] [--cfg-rescale N]
```

A `generate` follows the window's rules for a run. What they change of what was asked
is run as the window would run it and said as a `warning:` line and in the log: a size
rounded, a size or a hires pass on an Edit (an Edit has the size of its source), Pixel
or Upscaler hires on a model whose VAE encoder has a fixed size (run as Latent), an
extension on a model exported at a fixed size, a value out of its range (steps 1 to 150,
CFG and negative CFG 0 to 30, CFG rescale and hires strength 0 to 1, hires steps 0 to
150; a record read by `--from-image` is not bounded by a control: `Steps: 100000` is run
at 150). `--mask` and `--extend` without `--init`
are refused. Without `--seed` a seed is drawn; `generate OK` gives the seed of the run.

| Setting | Window | Flag | Notes |
|---|---|---|---|
| Prompt | `PROMPT` card | `--prompt`, `--neg` | `(text:1.3)` gives a weight (0 to 2), `(text)` is 1.1. A long prompt is cut into chunks of 75 tokens at commas; past three chunks the end is not read and the count turns red. The command line reads `--prompt` and `--neg` as the card does: an empty part between two commas is dropped, a weight keeps two decimals |
| Seed | `SEED` card | `--seed N` | Unlocked, the window draws a new seed for each run and shows it. Typing a seed locks it. The same seed and settings give the same image |
| Steps | slider | `--steps N` | 1 to 50 in the window. Without the flag: the model's in the settings, as the window starts from. Below about 10 only a few-step model or LoRA gives a clean image |
| CFG scale | slider | `--guidance N` | Without the flag: the model's in the settings, as in the window (7 unless the settings say otherwise). At 1 the negative prompt is not used and a step costs half |
| Images | slider | `--images N` | A batch: seeds follow each other |
| Size | `SIZE` card | `--width`, `--height` | Rounded to multiples of 64 and kept within what the model family takes; the log says so when the size run differs from the one asked. Named sizes: SD 1.5 512 × 512, 512 × 768, 768 × 512, 448 × 768, 768 × 448; SDXL 1024 × 1024, 832 × 1216, 1216 × 832, 768 × 1344, 1344 × 768. When the model is changed to one of the other family, a named size becomes the size of that name (Portrait stays Portrait) and a typed size goes to the new family's scale with its shape (1536 × 1024 on SDXL becomes 768 × 512 on SD 1.5) |
| Sampler | buttons | `--sampler dpmpp_2m\|euler\|euler_a\|lcm` | Default DPM++ 2M |
| Schedule | buttons | `--schedule karras\|normal\|sgm_uniform` | Default Karras |

Few-step models and LoRAs (Lightning, LCM) give an image in 4 to 8 steps: Euler (or LCM
for an LCM LoRA), SGM uniform, CFG 1.

# LoRA

**Window.** The LoRA button of the model card: tick files, set a strength for each. The
list shows the files of the model's family only. Going to a model of the other family
and back gives the ticks and strengths back (until the app is closed).

A file that says which words call it has a `words` mark on its row. A click on the mark
opens the words beside the list; a click on a word copies it (a line `Copied: ...`
says so), to be pasted in the prompt with Ctrl+V. A LoRA trained in the app shows its
trigger word. A LoRA whose author wrote its trigger words in the file (the
`modelspec.trigger_phrase` key some newer trainers write) shows those, each phrase
between commas as one word. Any other LoRA shows the 12 most used tags of its training images
with their counts, when its file has them: the trigger word is usually among the first,
the others say what the images showed. A file with neither (a few-step LoRA) has no
mark. The mark again, Escape, or closing the list closes the words.

**Command line.** `--lora <name> [--lora-scale N]` for a LoRA of the LoRA folder, or
`--lora-file <file.safetensors>` for a file from elsewhere. One LoRA per run: a second
one stops the run. The list's rules hold for a file given by its path, and for the
LoRAs an image's data names with `--from-image`: a file that is not there, over 2 GB,
that is a checkpoint, a VAE or a ControlNet, or that is not a safetensors file at all
(`not a safetensors file`; the list leaves such a file out too) stops the command
before anything is loaded, with the reason the list gives (`--lora-file FILE: a
Checkpoint, not a LoRA`). What the file is comes first: a checkpoint over 2 GB is
refused as a checkpoint, and the size is the reason only for a file that is not known
to be something else.

**A LoRA file that cannot be read.** A LoRA of the run whose file is no longer there
(removed, or on a share that went away) stops the run before the model is loaded:
"Could not read the LoRA file: ...". A file that is there and is not readable as a LoRA
stops it during the load: "The LoRA file NAME could not be read." A model whose own
weights file for LoRAs (`unet_weights.safetensors`, beside `unet.onnx`) is missing or
cannot be read stops a run with a LoRA too: "This model cannot take a LoRA: ... Import
the model again."; without a LoRA the same model runs. No image is made without a LoRA
that was asked for.

**Training one in the window.** **Train a LoRA** on the first screen opens the
Train screen, where a dataset is put together: a folder of images with a `.txt` caption
beside each.
- **Open a folder...** takes any folder (a new, empty one too), but not the output
  folder itself. The folders opened last are listed on the left and the last one comes
  back with the screen.
- **Add from output...** shows the output folder's images; tick some and **Add N images**
  copies them into the dataset (the originals stay). The caption of the first one copied
  then opens.
- **Add files...** opens the file chooser, where several images from anywhere can be
  selected at once (Ctrl or Shift + click). They are copied into the dataset; a `.txt`
  of the same name selected with an image comes in as its caption. Anything that is not
  an image is left, and a line says how many. An empty dataset shows a box to click that
  does the same.
- On Windows, files can also be **dropped on the dataset page** from the Explorer, with
  the same rules: the page shows "Drop to add to this dataset" while they are held over
  it. Nothing can be dropped on the other pages. A folder dropped is not looked into.
- A click on an image opens its caption: the image shown large, a field to write in,
  and the number of tokens under it (the training reads the first 75, and puts the
  trigger word first). **Start from the image's prompt** fills the field with the prompt
  the image was made with, to correct: a prompt says what was asked, not what came out.
  The caption is saved when you leave the image by a button; Escape leaves without
  saving. **Next without** goes to the next image that has no caption.
- An image without a caption is greyed, marked `No caption` and not used; the line above
  the images counts them. The tick in an image's corner takes it out of the trainings or
  back in. Nothing here deletes an image file.

- **Train...** opens the training's page: a name for the LoRA, a trigger word, the SDXL
  model to train on, the kind (a character, or an outfit or object) and a length in steps
  (2,300 unless changed; the page says how many times each image is seen and about how
  long it takes). The model's original `.safetensors` file is needed: when the app does
  not know where it is, **Choose...** names it. The name proposed is the dataset
  folder's, or the first of `<name>_2`, `<name>_3`... when a LoRA or a training of that
  name is already there, so a training replaces nothing unless a taken name is typed.
- The right side lists what was found before the training: "Cannot start" lines must be
  put right (the CUDA Python packages missing, no usable image, the original file not
  found, or one that is not a `.safetensors` model of the model's family: a `.ckpt`, a
  LoRA, an SD 1.5 file for an SDXL model...), "To know" lines do not stop it (images without a caption, a caption too
  long, the card or the memory short...). When the list of models itself cannot be read
  (`registry.json`), the page says so under the fields in place of showing no model.
- **Start the training** runs it. Under a name that is taken the right side says what
  goes ("A LoRA named ... is already there: it will be replaced, and the files of its
  training and their sheet removed") and the button asks once more (**Click again to
  replace "..."**; a click anywhere else takes the question back). The files of the
  earlier training and their sheet go when the new one starts; the LoRA of the list is
  replaced only when the new one ends well. The page shows the step, the time left and the files
  written, and cannot be left until the run ends; no image can be generated meanwhile.
  **Stop**, clicked twice, ends it at once and keeps the files written so far.
  Every button of this page that asks once more (**Stop**, **Start the training**
  under a taken name, **Delete**, **Remove its files**) takes its question back by
  itself after 4 seconds, as after a click elsewhere: the second click has to follow
  the first within that time.
- The LoRA goes to the LoRA folder as `<name>.safetensors` and is then in the LoRA list
  of the Generate screen (the list follows the folder: a file added while the app runs
  shows within a second or two, and the ticks already made stay); the file of each tenth of the way is in `<name>_epochs\`
  beside it.
- **Sheet...** opens the sheet of the epochs: one image per file of the training named
  on the page, on the same prompt and seed, side by side, to see which file is best.
  The prompt (proposed: the trigger word and a plain scene) and the seed are on that
  page; the steps, guidance, sampler and size are those of the Generate screen for the
  model. An empty seed field means a seed drawn for the whole sheet, written into the
  field. **Make the sheet** takes about half a minute per image on a 12 GB card, most
  of it loading the model with the file; **Stop** ends it within a few seconds, during
  the load too. A sheet made again replaces the one before only once all its images are
  made: stopped before that, the earlier sheet stays. The
  images and `<name>_sheet.png` go to `<name>_epochs\`, not to the output folder. The
  tick **Then make the sheet of its files**, set before a start, makes it when the
  training ends. The page says which file the LoRA list has (the last one after a
  training) and frames it in green; a click on an image then **Keep the selected file**
  puts that file in the LoRA list instead, under the same name (the training's files
  stay, so another can be kept later). **Try it** opens the Generate screen with the
  model selected, the LoRA ticked and its trigger word in the prompt. The prompt and
  the seed typed stay for that LoRA until the app is closed; the page of another LoRA
  opens on its own proposed prompt and seed 777.

- **The trainings that were run** are listed on the right of the training page, under
  the checks, the newest first: those of the open dataset, then those whose dataset is
  not known (trainings made before the app kept a record, when their log does not say).
  A training of another dataset is on that dataset's page. Each row has the name, what
  became of it (`in the LoRA list (file 8 of 10)`, `stopped at step 460 of 2,300, 2
  files, not in the LoRA list`...) with the size it takes on the disk, then the day,
  the number of images, the length and the model. The wheel moves the list when it is
  longer than the page. **Check again** reads the folder again.
  - **Sheet** opens the sheet of that training, with the model it was trained on when
    the list has it, whatever the Name field holds.
  - **Try it** opens the Generate screen with that LoRA ticked, as on the sheet's page.
  - **Delete** removes the training: the files of its epochs, its sheet, its log and
    record, and its LoRA in the LoRA list. The button asks once more (**Click again to
    delete "..." (935 MB)**; a click anywhere else takes the question back).
  - **Remove its files** (a training whose LoRA is in the list) removes the files of the
    epochs and the sheet, about 850 MB, and keeps the LoRA usable; it asks once more
    too. The row stays, without **Sheet**: another file can no longer be kept.
  - Only files the app wrote are removed: a file of yours in the `<name>_epochs\` folder
    stays, and the folder with it (the page says so). The images of the dataset are
    never touched, and a LoRA that comes from elsewhere has no row. Nothing is removed
    while a generation runs.

The same training from the command line: `train start --dataset <that folder>`;
the list and the removal: `train list`, `train delete NAME`.
Trainings from the window and sheets were run on Windows on one dataset (23 images, Animagine XL 4.0, a 12 GB card: 2,300 steps in about 34 minutes, a sheet of ten images in about five and a half).

# Hires fix

A second pass at a larger size, for more detail than the model's own size gives.

**Window.** The `HIRES FIX` switch, then scale (by steps of 0.05), strength and mode. A line under the
scale gives the size of the second pass, and warns when that size is known to be slow
on the card (SD 1.5, 12 GB or less). **Upscaler** mode
enlarges with an upscaler model between the two passes; it may ask a question first
when the card's memory is short. A line under the modes names the upscaler it runs: the
one chosen beside the **Upscale** button (see Upscale).

**Command line.** `--hires [--hires-scale N] [--hires-strength N] [--hires-steps N]
[--hires-mode pixel|latent|upscaler] [--hires-upscaler ID] [--hires-upscaler-cpu]`.

On a 12 GB card SDXL hires fits up to about ×1.125.

The first large second pass after the app starts can be ten times slower than the
next ones (SD 1.5 at 768 × 1152: 7 to 10 s per step, then about 0.45), with the same
image: see "A run that crawls on an NVIDIA card" under "When something goes wrong".

# Editing an image (img2img)

A new image made from an existing one: the strength says how far it may move from it.

**Window.** Select an image, **Edit**. The `EDITING SOURCE` card appears; set the
strength, write the prompt, **Edit Image**. The result has the size of its source: hires
fix is not applied to an Edit. The `×` of the card leaves Edit.

**Command line.** `--init <image.png> --strength N` (0.05 to 1). As in the window the
result has the size of its source and no hires pass: `--width`, `--height` and `--hires`
are not used, with a warning.

The same source, settings and seed give the same image, and the result can be edited
again with the seed kept. An Edit made before 2026-12-17, run again, gives another image.

The model needs a VAE encoder (`vae_encoder.onnx`); without it Edit is greyed and the
headless run stops with an error.

# Inpainting

Only a painted area of the image is redrawn.

**Window.** Edit an image, **Paint mask**, paint the area (left button paints, right
button erases, a slider sets the brush), write what should be there, **Inpaint**. Two
more settings:

- "The painted area starts from": **The image** (what is there now), **Its
  surroundings** (the colours around it, to remove an object), **A colour** (a plain
  colour, typed as six hex digits), **Noise** (random pixels, for something entirely
  new).
- **Soft edge**: the width of the blend between the redrawn area and the rest; "Auto"
  follows the size of the image.

Inpaint again gives another try of the same area. Inside the soft edge the image goes
from the source to the new content: the nearer the kept image, the less it changes.

**Command line.** `--init <image.png> --mask <mask.png> --strength N
[--mask-fill original|surroundings|colour|colour:RRGGBB|noise] [--mask-feather 0..64]`.
The mask is an image of the source's size, white where the image is redrawn.

# Extending an image (outpainting)

The image gets more room on one or more sides, and the run draws what is added.

**Window.** Edit an image; under "Extend the image" click **Left**, **Right**, **Top**
or **Bottom** (several can be on), set "Added on each side", write what the new part
should show, **Outpaint**. A line shows the size before and after. A painted mask is
redrawn in the same run.

**Command line.** `--init <image.png> --extend left=256,right=128 --strength 0.9` (any
of `left`, `right`, `top`, `bottom`, in pixels).

The extended image has to fit what the model takes (SDXL: 1536 × 1024 at most); a
model exported at a fixed size cannot extend.

# Recolour

A painted area gets a new colour and keeps its lighting and folds, fainter when the new
colour is darker than the area. Nothing of its old colour stays: a pattern of two colours
becomes two shades of the new one. No model runs: it is immediate.

**Window.** Edit an image, Paint mask over the area, type a colour in the Recolour row,
**Recolour**. A new image is made from the source.

**Command line.** `recolour --in x.png --mask m.png --colour RRGGBB --out
y.png [--mask-feather N]`.

# ControlNet

A control image guides the composition: its edges, the pose of a person, or its depth.
Each needs a ControlNet of that kind, imported for the model's family.

**Window.** The `CONTROLNET` switch, `Type` (the ControlNet), **Choose image**, a
strength. The button under the preview says what is made of the photo, following the
ControlNet: "Photo: detect its edges", "Photo: detect the pose", "Photo: estimate its
depth"; a click switches to "Already a control image" (the file is used as it is). A
photo of another shape than the run is shown whole, with black bars; for depth it is
cut to the run's shape instead, centred (bars would read as "far away"), and so is a
depth map given as it is to a depth ControlNet. With a few-step
model or LoRA (8 steps or fewer) a strong ControlNet gives a flat, grey image: the card
then says to try a strength near 0.5. The card keeps one ControlNet for the SD 1.5
models and one for the SDXL models: a change of model, a preset or Reuse on one family
leaves the other family's choice as it was.

**Command line.**

```
--controlnet <id> --control-image <image.png> [--control-strength N]
    [--control-canny [--canny-low N --canny-high N]]
    [--control-pose [--control-pose-hands]] [--control-depth]
    [--detector ID] [--detectors-dir DIR]
```

Without `--control-canny`, `--control-pose` or `--control-depth` the image is used as
it is: it must already be an edge image, a skeleton or a depth image.

To make the control image alone:

```
image_generator canny --in photo.png --out edges.png [--canny-low N --canny-high N] [--width W --height H]
image_generator detect --in photo.png --out skeleton.png [--json joints.json] [--hands] [--face]
image_generator detect --task depth --in photo.png --out depth.png
```

Pose and depth need their detector in `detectors/` (`dwpose`,
`depth_anything_v2_small`).

# A prompt per region

Two subjects in one image, each with its own description: with one prompt the traits of
one often go to the other (the elf gets the knight's armour). Here each part of the image
has its own text; the prompt says what is common (the place, the light, the style).

**Window.** The **REGIONS** card, under the prompt: turn it on, choose **Left | Right**,
**3 columns** or **Top | Bottom**, and write what is drawn in each part. A part left
empty follows the prompt alone. The card says what a step costs: one more pass per
text, so two regions take about one and a half times as long. When the layout is
changed the texts follow their part: Left and Right stay Left and Right from three
columns to two (the middle text is put aside and comes back with three columns).

**Command line.** On `generate`: `--region "left,top,right,bottom:text"`,
once per region, the four numbers in fractions of the image (`0,0,0.5,1` is the left
half), four regions at most. `--region-base 0.2` gives the prompt alone a weight over
the whole image, for one more pass per step.

Good to know:

- It works best with a pose ControlNet that puts each figure in its part. Without one,
  the subjects tend to be drawn near the middle, and one may be missing.
- LoRAs act on the whole image, whatever the region.
- Seen on Linux only so far, mostly on SD 1.5.

# Upscale

An image enlarged four times (or two) by an upscaler model.

**Window.** Select an image, **Upscale**; the small button beside it switches ×2 / ×4.
The `v` button after it opens the list of the upscalers of the upscaler folder, each
with its name and what it is good at (photos and painted styles, drawings with line
art, a small fast one). A click on one chooses it: the one in use is lit in the list,
the choice is kept in `config.json` (`upscalerId`) across restarts, and the hires mode
**Upscaler** uses the same one. Escape or a click elsewhere closes the list.

**Command line.** `upscale --in a.png --out b.png [--upscaler ID] [--scale N]
[--upscalers-dir DIR]`. Also `--then-upscale ID` on a `generate`: the image is
upscaled in the same run, to `<out>.upscaled.png`; an id that is not in the upscalers
folder stops the command before anything is loaded.

# Detail

The small faces of a finished image are redrawn at the model's size and laid back; the
rest of the image does not change.

**Window.** Select an image made in the app, **Detail**. It runs with the model and
the settings saved in the image, not with the selected model. "Nothing to detail" when
no face is found or the faces are large enough.

**Command line.** `detail --in image.png --out detailed.png [--strength 0.5]
[--max-regions N] [--boxes boxes.png] [--boxes-only] [--hands] [--no-faces]`. `--boxes` writes
the image with what was found drawn on it. Exit code 2 and no file when nothing was
redrawn. An image without generation data needs `--model` (or `--model-dir`) and `--prompt`.
With a model that takes no LoRA the image's LoRAs are left out, said in a `warning:` line.

Needs the `dwpose` detector and a model with a VAE encoder.

# Contact sheet

Several images side by side in one, each with a label.

**Window.** For a batch: the **Contact sheet** switch of the `SAMPLING` card, with
Images above 1; the sheet is `img_<t>_sheet.png`. For any images: Grid view,
`Ctrl+click` the images in the order wanted, **Sheet (N)**.

**Command line.** `--images N --contact-sheet` on a `generate` (writes
`<out>_sheet.png`), or `sheet --in a.png b.png c.png --out sheet.png
[--cell-size 512]`.

# What an image remembers

Each PNG made by the app holds its own generation data: prompts, seed, steps, sampler,
size, model, LoRAs, hires, the regions of a prompt per region, the source of an Edit, the
ControlNet, an upscale or a detail. An image whose data could not be written is saved all
the same, and said: a banner "Saved without its generation data" names the file in the
window, a line `note: NAME was saved without its generation data (the log has the
reason).` on the terminal, where the command still ends as a success.

**Window.** **Info** shows it in a column (its `×`, or the Info button again, closes
it), and under it `HISTORY`: the images this one was made from, step by step. **Reuse** puts the settings back in the rail; Generate
then gives the same image. The source image and the mask of an Edit are not restored.

**Command line.**

- `info <file.png> [--chain]` prints the data, and with `--chain` the history.
- `generate --from-image <file.png> --out again.png` runs with the image's
  settings. Any other flag still applies and wins; `--seed +1` is the next seed;
  `--no-hires` turns a hires pass off. What the image names but does not hold has to be
  given again: `--init` for an Edit, `--mask`, `--control-image`; `--model` when the
  model is not in the registry.
  The LoRAs, the ControlNet and the model the image names are looked for in their
  folder by file name only: a name with a folder in it (`../`, `C:`) stops the command.
- `--no-generation-data` writes a PNG without the data.
- `generate --preset NAME --out a.png` starts from a preset of the window, as picking
  it in the menu: its model, prompt (with the model's quality boosters), steps, CFG
  scale, sampler, schedule, size, REGIONS card and CONTROLNET card. NAME is the
  preset's name as the menu shows it, or its id (`list presets` prints both); two
  presets of the same name stop the command, which then gives their ids. Any other
  flag still applies and wins: `--prompt` takes the place of the preset's positive
  prompt and `--neg` of its negative one, `--model` runs it on another model (the size
  is then fitted to that model's family, as in the window), `--region` replaces its
  regions, `--control-strength` and the other ControlNet flags change its card. What
  the preset cannot restore is a `warning:` line and the run goes on without it (its
  ControlNet is not installed or is for the other family, its control image is gone, its
  detector is not installed). Its model not being installed stops the command: give
  `--model`. `--presets FILE` reads another presets file than the app's. Not with
  `--from-image`: a run has one start.

**An image made by another tool.** A PNG from A1111, Forge or a tool that writes the
same `parameters` text (as many images downloaded from Civitai do) is read too: the
prompt and negative, steps, sampler, CFG scale, seed, size, the hires pass, the model's
name and the `<lora:name:weight>` tags of its prompt. Info shows it with a first row
`MADE BY another tool`; the model is the name that tool gave it, never looked for
among yours.

- **Reuse** fills the prompts and the settings and keeps the model selected; the
  size is fitted to it. A sampler the app does not have (`DPM++ 2M SDE`...) leaves
  the one selected, a LoRA that is not in the LoRA folder is not ticked, a hires
  upscaler is the one chosen here: the line under the buttons and the log say each.
- `info` prints it, `generate --from-image` takes it with `--model` or `--model-dir`
  (without, it is refused: the file cannot say which of your models it is); a LoRA
  that is not in the folder, or named with its subfolder (`style/foo`), is left out
  with a line on the error output, a sampler
  the app does not have is said and replaced by the image's default (`--sampler`
  chooses).
- **Detail** is not offered for it (it needs the image's own model).
- The same picture does not come out: each tool makes its noise from the seed in its
  own way. What comes is the recipe.
- Not read: JPEG and WebP (their data is elsewhere in the file), ComfyUI's graph, an
  image whose text was lost in a copy or a screenshot.

# Presets

A preset keeps the settings of the rail (model, prompt, regions, steps, CFG, sampler,
schedule, size, ControlNet) under a name; not the seed, the LoRAs or hires. Window only:
**Save** in the top bar, and the list beside it to apply one.

Applying one replaces those settings and keeps the model's own steps and CFG out of it.
Its size follows its model's family (SD 1.5's Portrait becomes SDXL's). What cannot be
put back is said in a note beside the image's buttons, as for Reuse, starting with
`Preset:`: a model that is not installed (the selected one stays), a ControlNet not
installed or its image not found (the CONTROLNET card is turned off), a Pose or Depth
detector not installed (the first one installed is used).

# Enhance (optional)

A language model on the computer rewrites the prompt from a short instruction, in the
window or with the `enhance` command (above). In the window it shows as a bar at the bottom of the Generate screen when the build has it and
an LLM folder is set in Settings. It works on a Classic prompt, not on Blocks.

# Importing a model or a ControlNet

**Import Model** on the first screen, **Browse** to a `.safetensors` checkpoint (or a
ControlNet file), Import; or the command `import FILE` (above), which does the same. As soon as the file is chosen the Arch row
says what it is (`SD 1.5  ·  F16`, `ControlNet  ·  …`; a LoRA is not imported here, it
goes in the LoRA folder). The first import sets up a Python
environment by itself, which takes a while and needs the network. After that an import
of an SD 1.5 or SDXL model or of a ControlNet needs no network: what it needs to know
about the family comes with the app. An SD 1.5 model takes
about a minute and a half, an SDXL model about four. The dialog stays open during an
import; Cancel stops it, and importing the same file again resumes.

An import starts by reading the whole file (`Reading the model file… n %`): the file
is known by its content, so the same file under another name, in another folder or
with another date is the same model, imported again under the same id, and a file of
the same name with other content is another model (`<id>_2`). A model exported with
`scripts/import_model.py` is recognised the same way when its file is picked in the
dialog. A model imported before 2026-12-08 is known by its size and date until it is
imported again.

A model lands in `models/imported/<id>/` and in the list of the Generate screen; a
ControlNet in `controlnets/<id>/`. When an import fails, the reason is in the dialog
and the whole output in `python_env_setup.log` of the app's local data folder
(`%LOCALAPPDATA%\ImageGenerator\` on Windows).
"Import complete" means the model is in the list. If the list cannot be written, the
import fails with "the model is exported but could not be added to the model list";
importing the same file again adds it without exporting it again.

If the model list (`models/imported/registry.json`) is lost or damaged, the models
whose import ended are listed again at the next start of the app, or of a command that
reads the list (`generate`, `detail`, `sequence`, `train start`); the log names each.

A model of the list whose family is not SD 1.5 or SDXL (a list written by a newer
version of the app, or by hand) is shown at the end of the model menu, greyed, with
"unknown family" and what the list says; it cannot be selected, and the Train screen
does not offer it.

---

# When something goes wrong

- Read `Image_generator.log`: an error is a line with `ERROR`, and the line before it
  with the same job name (`[job 3]`, `[import]`...) usually says what was being done.
  The log's second line says which build wrote it.
- "The graphics card is already in use", with **Run anyway** and **Cancel**: asked at
  a click on Generate, Upscale or Detail when the app has no model loaded yet and other
  programs hold 3 GB of the card or more (another window of the app, a command, a
  game). The figure is the whole card's: the driver does not say which program holds
  it. Cancel, or Escape, starts nothing. It is asked once per model load: while the
  app keeps its model, the next runs start without it.
- A run that suddenly takes several seconds per step has filled the graphics card's
  memory (the meter in the top bar is red). Close what else uses the card, or use a
  smaller size.
- A run that crawls on an NVIDIA card (Windows). When a run needs about the whole
  card, the NVIDIA driver may move part of it into the computer's ordinary memory
  rather than refuse; the run then goes on several times slower (the card reads
  "100 % busy" and draws a third of its usual power). It happens most on the first
  large run after the app starts: a hires second pass on SD 1.5 from 768 × 768 pixels
  up, with or without a ControlNet, or SDXL at 1536 × 1024. The driver has a setting
  for it: NVIDIA Control Panel, "Manage 3D settings", "Program Settings", add
  `image_generator.exe`, set **CUDA - Sysmem Fallback Policy** to **Prefer No Sysmem
  Fallback**, and start the app again. Measured on a 12 GB card: the SD 1.5 second
  pass at 768 × 1152 went from 7 to 10 s per step to about 1. The other side of that
  setting: a run that really does not fit then stops with "Out of GPU memory" instead
  of crawling to its end; the app goes on, and a smaller size or scale passes.
- "Out of GPU memory during the upscale" / "during the detail pass": neither has a
  size to lower (an upscale works by tiles, a detail at the model's own size). Close
  the other programs that use the card and run it again.
- "This model cannot redraw an image": the model has no VAE encoder; Edit, inpainting,
  outpainting and Detail need one.
- A button that is greyed has its reason written next to it.
