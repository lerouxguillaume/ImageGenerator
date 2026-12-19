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
| Settings | `config.json` (folders, last model, per-model defaults). It can be edited by hand while the app runs: the window reads it again the next time it changes a setting itself (another model selected, a folder changed in Settings...) and keeps the edit; restart the app to have it at once. An edit that leaves a file the app cannot read is put aside as `config.json.corrupt` and the settings in use are written back. If the file cannot be written, a notice **The settings were not saved** says so; the settings stay in use until the app is closed |
| Imported models | `models/imported/<id>/`; the list the app shows is `models/imported/registry.json` |
| ControlNets | `controlnets/<id>/` |
| Detectors (pose, depth) | `detectors/<id>/`, each with a `detector.json` |
| Upscalers | the upscaler folder of Settings (default `upscalers/`; `.safetensors` with a `.json` beside it) |
| LoRA files | the LoRA folder of Settings (default `loras/`) |
| When these lists follow the disk | A model imported, a LoRA, an upscaler, a ControlNet or a detector put in its folder (or removed) while the window is open shows within a second or two, each list on its own; a folder changed in Settings is read at once |
| Generated images | the images folder of Settings (default `assets/generated/`), as `img_<timestamp>.png`; a batch writes `img_<timestamp>_1.png` to `_N.png` |
| Favourites | `favourites.json` of the images folder. Nothing is written in the images: one renamed or moved outside the app loses its heart, one deleted and restored has it again |

A model is listed only when it is in `registry.json`: copying a folder into
`models/imported/` is not enough. A command takes any model folder with `--model-dir`.

---

# The window

Start the executable without arguments. The window opens on **Create**. It can be made
as small as 980 × 640.

## The frame

An icon bar on the left changes screens: **Create**, **Train**, **Library**, **Models**,
**Settings**. A screen stays as it was left while another is shown. The bar's first
entry opens the assistant's panel, which is empty: there is no assistant yet.

The top bar has:

- **The search** (`Ctrl+K`, or its button in the middle): type a few letters of an
  action ("upscale", "open library"), choose with the arrows and Enter or with the
  mouse. An action that is not offered is faint, with its reason, and is not picked.
  Escape or a click outside closes it. It lists the window's actions that take nothing;
  not the images or the models.
- **The meter of the graphics card's memory**: green, orange from 75 %, red from 90 %,
  the figures in its tip; empty and dim without an NVIDIA card.
- **Activity**: the job that runs, the requests that wait behind it (a cross on each,
  **Clear** for all), the image engine while it starts, an import, a training or a
  change of the Python packages with their Cancel or Stop, then what the notices said, the latest first with their time,
  until the app is closed. The number on the button counts the jobs that run and the
  errors not looked at yet. It closes by its cross, its button, Escape or a click on
  the page.

**Notices** say what happened. One of a job that ended well leaves by itself after a
few seconds; an error stays until it is closed; one with an action (**Undo** after a
Delete) stays about 12 seconds. None leaves while the mouse is on it.

A control that is not offered is faint and says why in its tip. A question asked in
place (`Forget it?`, **Replace it and start**, a row's **Delete**) takes itself back
after 4 seconds, but not while the mouse is on it.

`Escape` closes what is open (a menu, the search, Activity, an image opened large, a
field being typed in). It never cancels a run. A key alone (`Delete`, `F`, `[`, `]`)
acts on the screen shown only, and never while a text field has the keyboard.

## Create

The prompt panel is on the left; the image is in the middle, with its tools on its left,
a row above it, a toolbar over its foot and a strip of images under it.

| Part of the panel | What it holds |
|---|---|
| Prompt | **Simple** (one text) or **Blocks** (Character, Outfit, Pose, Scene, Lighting, Style); the count of tokens against the 225 that are read; **What to keep out** (the negative prompt) behind a fold |
| Model | the models of the list that can run; the others are on the Models screen, with why |
| LoRAs | a chip for each LoRA in use, with its strength; **+ LoRA** lists the others of the model's family |
| Size | the five named sizes of the model's family |
| Fine-tune | a fold that says its values when closed: **Steps**, **Guidance**, **Seed** with its lock, **Sharpen during the run (latent)**. What is changed here is kept for that model until the app is closed. **From the image**: what an image opened in Create was made with and Create has no control for (a sampler, a size without a name...), each with a cross that lets it go |
| Generate | with the count of images of a press (1 to 4, or typed up to 64) and the tick of their sheet, both back to one image at each start of the app |

**Generate** (`Ctrl+Enter`, from any screen: Create is shown first) is not offered with
no word in the prompt ("Type a prompt first."). It reads **Redraw**, **Redraw painted
area** or **Extend** when a tool has given the run an image to start from. During a run
the image forms in its place and a card says the image, the step and the time left of
the whole run, with **Cancel**.

**The waiting line.** Generate, and every tool that makes an image, is offered during a
run: a press adds the request behind the one that runs, whole, with the prompt and the
choices of that moment. The button says how many wait and Activity lists them. Cancel
stops the one that runs and the next starts; one that fails does not stop those behind
it. The line is not kept when the app is closed.

**The strip** has the images made since the app was opened, the newest first; a click
shows one, during a run too. **All in Library**, at its end, opens the Library.

**The toolbar** acts on the image shown, each tool making a new file: **Vary** (one
more image with this image's own settings and a new seed; the panel is not touched),
**Redraw from this image**, **Sharpen detail**, **Fix faces**, **Upscale** (its small
arrow: the upscaler, ×2 or ×4), **Favourite** (`F`), **Copy**, **Info and history**,
**Show in the Library**, **Delete**.

**The tools** on the left of the image: **Paint**, **Extend**, **Guide**, **Regions**.
A click takes one in hand and its settings show in the row above the image; a second
click puts it down. What a tool has set counts with another tool in hand too, and a
chip of the row says so. Each is described in its section below.

An image file dropped on the image is shown; with Guide in hand it becomes the guide.

**Delete** acts at once and moves the image to the `trash` folder of the images folder;
its notice has **Undo**, which can be repeated back through the deletions of the
session. An image stays 30 days in the trash, then is removed for good at a start of
the app. `trash\deletions.jsonl` keeps one line per deletion (when, the file, its
generation data) and is never emptied.

## Library

The images of the images folder, the newest first, with their count. A change of the
folder shows within a second.

- **Keys in the grid**: the arrows, Home, End; Enter opens the image large.
- **Search** (`Ctrl+F`, "Search prompts") acts as it is typed, on the prompt, the texts
  of the regions and the file's name: each word typed must start a word of them ("cat"
  does not find "education"). Not on the negative prompt.
- **Filters**: one model, one LoRA (those the images were made with, installed or not,
  with their counts), **Favourites**, **From other tools**. They add up with the search
  and last until the app is closed; **Show all images** takes them all away.
- **An image opened large** (a click, or Enter) shows its data and, under **MADE
  FROM**, the images it was made from, each of which opens. **Newer image**, **Older
  image**, **Favourite**, **Copy**, **Open in Create**, **Delete** (which goes on to
  the next older). Escape, **Close** or a click on the dark around it closes it.
- **The selection**: the tick of a tile, `Ctrl+click`, `Shift+click` for a range,
  Space, `Ctrl+A`; Escape or **Select none** lets go. What a search hides is no longer
  selected. The bar of the selection has **Sheet**, **Compare** (two to four images),
  **Add to a dataset** and **Delete**: several images deleted are one deletion, with
  one Undo.
- **Compare** shows two to four images side by side, the oldest on the left. **Show
  the settings** turns them all over: every setting at the same height on each, what
  is not the same in all of them lit (in a prompt, the words). The wheel, a drag and a
  double click zoom them all at the same place of the picture. Each has its heart and
  its Delete.
- **The trash**: an icon beside the search while it holds something. The last deleted
  first, with how long ago; a click ticks one, **Restore** puts those ticked back. A
  name taken since is not replaced.

The thumbnails are kept in the app's data folder (`thumbs`, on Windows under
`%LOCALAPPDATA%\ImageGenerator`), so a start does not read every image again. The
folder can be removed at any time: it is made again.

## Models

A tab per kind, with its count: **Checkpoints**, **LoRAs**, **Guides** (the ControlNets,
with the detectors under them), **Upscalers**. Each tab names the folder it is read
from, with **Open folder**, and has a card per thing:

- a checkpoint: its family, the day of its import, what its files allow, **Use in
  Create**. A model Create's list leaves out is here, faint, with why (a family this
  version does not run, a folder that is not there); one whose folder is missing can be
  taken out of the list with **Forget** (asked once more; nothing on the disk is
  touched);
- a LoRA: its family, the words that call it or the tags of its training images, **Use
  in Create** (not for a LoRA of the other family than Create's model, which says so);
  the files of the folder that are left out, with why;
- an upscaler: its factor, what it is good at, **Use this one**.

**Import a model…** opens the import (see "Importing a model or a ControlNet").
Nothing here removes or renames a model.

## Settings

- **Folders**: Images, LoRAs, Upscalers, Guides, Detectors. Each is typed (Enter) or
  chosen with **Choose…**, and **Open** shows it in the file manager. A folder that is
  not there is refused with its reason and the one in use stays (Escape puts it back in
  the field). A change is made at once, there is no Save, and the lists are read again.
- **Python packages**: what an import, an image and a training run on, as a status
  line: installed, not installed yet, an install not finished, or to update. Which
  packages is the computer's: on Windows with an NVIDIA card the ones for the card
  (2.1 GB more to download), which the first import installs with the rest. Nothing
  is chosen. A button is there only when they are missing or not the app's any more
  (**Install**, **Update**; the same as the `python-env` command). The install shows
  in Activity, with Cancel, and the image engine is stopped meanwhile. Not offered
  while an import or a training runs.
- **This computer**: the graphics card and the build.

Not in Settings: the steps and the guidance a model starts from (`modelConfigs` of
`config.json`, by hand).

## Train

See "Training one in the window", under LoRA.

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
stopped; a first import leaves a folder a later import of the same file resumes, a re-import starts over) and print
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
| `enhance` | rewrites a prompt with the language model; the window has no Enhance yet (`--model ID --prompt "TEXT"`, and `--negative "TEXT"`, `--instruction "TEXT"`, `--llm-dir DIR`, `--json FILE`, `--allow-busy-card`). The model gives the family the rewrite is written for and, without `--instruction`, its own hint of the settings; the language model is the one of the settings (Settings, LLM folder, with Enhance on) or the folder `--llm-dir` names. It prints `positive: ...` and `negative: ...`, the two texts the window would put in its fields (the answer's negatives are added to `--negative`; one that is a sentence or names the subject is left out and printed as `negative left out: ...`), then `enhance OK`; `--json FILE` also writes them (`model`, `instruction`, `positive`, `negative`, `leftOut`). Each call starts from nothing: it does not know the earlier ones. `enhance failed: this build has no language model` on a build without it (the Linux ones), `the language model could not be loaded from ...` for a folder that is not one. It needs the build with the language model: not run yet, its first run is the next Windows pass |
| `list WHAT` | prints what is installed, to choose from before a run: `models`, `loras`, `controlnets`, `upscalers`, or `detectors`. It reads the app's settings as the other commands do (each folder has its flag) and writes nothing in the app's folder. After `Settings:` and `From:` (the file or folder read) and the count, one line per thing: first what a command takes to name it (`--model ID`, `--lora NAME`, `--controlnet NAME`, `--upscaler ID`, `--detector ID`), then `key: value` pairs. A model: its name, family (`sd15`, `sdxl`), `runs` (no for a family this version does not know), `inputImage` (img2img, inpainting, Detail), `loras`, `anySize` (another size than its own, hires), `pixelHires`. A LoRA: family, the words it is called with, `wordsExact` (yes: written at its training; no: the most used tags of its training images, a hint). A ControlNet: family and what it `reads` (edges, pose, depth). An upscaler: scale, `inUse` (the one a run takes without `--upscaler`), tags, description. A detector: its task. A file or folder that is there and not usable is a line `not listed: NAME (why)`. `--json FILE` also writes the list as one JSON document (`list`, `from`, `items`, `notListed`), with the paths as well. Ends with `list OK` |
| `delete --in FILE...` | moves images of the output folder to its trash, as **Delete** in the window: only a file directly in the output folder (the one of the settings, or `--output-dir DIR`), with a line in the record of deletions; it comes back for 30 days. One line per image (`Deleted: ... (in the trash as ...)`, or `NOT DELETED: ... (why)`: not an image of the output folder, the file is not there), then `delete OK: N images in the trash` or `delete FAILED: K of N not deleted` (exit code 1; those that could be deleted are). `delete --undo` brings the last deleted image back under its name, as the window's **Undo**, and can be repeated back through the deletions; `delete FAILED: nothing restored (why)` when there is none or an image of that name is there again. The command never empties the trash |
| `detect` | runs a pose or depth detector on a photo |
| `canny` | makes the edge image of a photo |
| `window` | opens the window, as the program without a command does. For testing, `--debug-crash-after MS` crashes it on purpose that long after its first frame, to see what a crash leaves |
| `gpu-info` | prints what the app reads of the graphics card's memory |
| `python-env` | installs the app's Python packages, or brings them to the app's versions, and says what was installed and what is: on Windows with an NVIDIA card the ones for the card (about 2.1 GB more to download). It takes nothing: `python-env light` and `cuda` are refused with the reason |
| `import FILE` | imports a checkpoint (SD 1.5, SDXL) or a ControlNet as **Import a model…** of the Models screen does: the Python environment set up when needed, the conversion, and the model added to Create's list of models (an open window shows it by itself). It prints each phase, the status line and the conversion's steps, then `import OK: <id> in <folder>` or `import FAILED: <why>`. `--controlnets-dir DIR` is where a ControlNet goes (the folder of the settings without it). Ctrl+C cancels it; the same file imported again resumes a first import, and starts a re-import over. A LoRA is refused, as in the window. One import at a time for an app folder: while another Image Generator (a window or a command) imports, it ends at once with `import FAILED: Another import is running in another Image Generator (a window or a command): wait for it to end.`; and no process started meanwhile removes what that import has written (its `.staging` folder) |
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
the image's data and Open in Create show that text, in the window as from a command.

The log says which settings file is read (`Settings: ...`) and what was taken from it
(`Defaults: steps 25; guidance 7; added to the prompt: ...`). With `--from-image` the
image's own values are the start, not the settings'.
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

**Window.** On Create: choose a model, write a prompt, **Generate**.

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
| Prompt | the prompt panel | `--prompt`, `--neg` | `(text:1.3)` gives a weight (0 to 2), `(text)` is 1.1. A long prompt is cut into chunks of 75 tokens at commas; past three chunks (225 tokens) the end is not read. The command line reads `--prompt` and `--neg` as the panel does: an empty part between two commas is dropped, a weight keeps two decimals |
| Seed | Fine-tune, **Seed** | `--seed N` | With the lock open, the window draws a new seed for each run and the field shows, faint, the seed of the image shown; closing the lock keeps that one. Typing a seed closes the lock. While it is closed a press makes one image, and a chip says "Seed locked". The same seed and settings give the same image |
| Steps | Fine-tune, **Steps** | `--steps N` | Without the flag: the model's in the settings, as the window starts from. Below about 10 only a few-step model or LoRA gives a clean image |
| CFG scale | Fine-tune, **Guidance** | `--guidance N` | Without the flag: the model's in the settings, as in the window (7 unless the settings say otherwise). At 1 the negative prompt is not used and a step costs half |
| Images | the count beside Generate | `--images N` | A batch: seeds follow each other |
| Size | **Size** | `--width`, `--height` | The window offers the named sizes only: SD 1.5 Square 512 × 512, Portrait 512 × 768, Landscape 768 × 512, Tall 448 × 768, Wide 768 × 448; SDXL 1024 × 1024, 832 × 1216, 1216 × 832, 768 × 1344, 1344 × 768. When the model is changed to one of the other family the size of the same name is taken (Portrait stays Portrait). A size typed on the command line is rounded to multiples of 64 and kept within what the model family takes; the log says so when the size run differs from the one asked |
| Sampler | not in the window | `--sampler dpmpp_2m\|euler\|euler_a\|lcm` | Default DPM++ 2M, which the window always runs, unless an image opened in Create brings its own ("From the image") |
| Schedule | not in the window | `--schedule karras\|normal\|sgm_uniform` | Default Karras; as the sampler |

Few-step models and LoRAs (Lightning, LCM) give an image in 4 to 8 steps: Euler (or LCM
for an LCM LoRA), SGM uniform, CFG 1.

# LoRA

**Window.** **+ LoRA**, under the model, lists the LoRA files of the model's family;
one chosen becomes a chip with its strength. A click on a chip opens its card: the
strength, **Remove**, and the words that call it. Going to a model of the other family
and back gives the LoRAs and their strengths back (until the app is closed). The Models
screen has every file of the folder, with why one is left out.

A click on a word of the card puts it at the end of the prompt (in Blocks, of
Character); the word is lit while the prompt has it. A LoRA trained in the app shows
its trigger word. A LoRA whose author wrote its trigger words in the file (the
`modelspec.trigger_phrase` key some newer trainers write) shows those, each phrase
between commas as one word. Any other LoRA shows the 12 most used tags of its training
images, when its file has them: the trigger word is usually among the first, the others
say what the images showed. A file with neither (a few-step LoRA) shows no word.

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

**Training one in the window.** The **Train** screen puts a dataset together (a folder
of images with a `.txt` caption beside each) and trains on it. Its header has the
dataset and four steps: **Images**, **Captions**, **Train**, **Pick the best**.

- **The dataset**, in the header: the six opened last, **Open a folder…** (any folder,
  a new, empty one too, but not the images folder itself), **New dataset…** (a name; it
  is made beside the dataset opened last, or where the chooser says when there is
  none), **Show the folder**. The last one comes back with the screen.
- **Images** shows the dataset. An image with a caption has a tick: ticked, it goes
  into the trainings; unticked, it is left out. One without a caption is not used; the
  line above the images counts them. **Add images…** opens the file chooser, where
  several images from anywhere can be selected at once; they are copied into the
  dataset, and a `.txt` of the same name selected with an image comes in as its
  caption. Files dropped on the page are added the same way. Anything that is not an
  image is left, a folder too, and a notice says how many. When images came in without
  a caption the notice offers **Caption them**. Nothing here deletes an image file.
- **From the Library**: select images there, **Add to a dataset**, then a dataset of
  the menu or **Choose a folder…**. They are copied without a caption (the originals
  stay).
- **Captions** (a click on an image, the header's step, or **Next: Captions**, which
  opens the first image without one): the image large, its name and "3 of 23", a field
  to write in and the number of tokens under it (the training reads the first 75, and
  puts the trigger word first). **Start from its prompt** fills the field with the
  prompt the image was made with, to correct: a prompt says what was asked, not what
  came out. **Previous**, **Next** (Page Up and Page Down, while typing too) and **Next
  without a caption**. The caption is written on every way out of the image, when it
  changed; an emptied field takes the caption away. Escape puts back the caption of the
  file; a second Escape goes back to Images.
- **Train** has the training's fields: **Name** (the LoRA's file name; the one proposed
  is the first that is free, `<name>_2`, `<name>_3`..., so a training replaces nothing
  unless a taken name is typed), **Trigger word**, **Train on** (an SDXL model) with
  its original `.safetensors` file (**Choose…** names it when the app does not know
  where it is), **It learns** (a character, or an outfit or an object) and **Length**
  in steps (2,300 unless changed). The trigger word and It learns start as the last
  training of the dataset had them.
- **The checks** run by themselves, again after a pause in the typing and on **Check
  again**, and show as rows: what stops the training (the Python packages for the graphics card missing,
  no usable image, the original file not found, or one that is not a `.safetensors`
  model of the model's family: a `.ckpt`, a LoRA, an SD 1.5 file for an SDXL model...),
  what is only to know (images without a caption, a caption too long, the card or the
  memory short...) and what is fine. A row's details show when the mouse is on it.
- **Start training** says why when it is not offered. Under a name that is taken it
  asks once more (**Replace it and start**): the files of the earlier training and
  their sheet go when the new one starts; the LoRA of the list is replaced only when
  the new one ends well. The page then shows the step, the time left and the files
  written. **Stop…** asks ("Stop now? The files made so far are kept.", **Stop** or
  **Keep going**). The training goes on while another screen is shown: Activity has it,
  with Stop, and a notice tells its end. Closing the window stops it.
- **The graphics card is the training's.** While a training runs, Generate and every
  other job are refused, with why. While a job runs or waits, Start is not offered and
  says why; the checks run again once the line is empty. A training, an import and a
  change of the Python packages refuse each other.
- The LoRA goes to the LoRA folder as `<name>.safetensors` and is then in Create's
  LoRAs; the file of each tenth of the way is in `<name>_epochs\` beside it.
- **Then make the sheet of its files**, under Start (ticked at first, and kept), asks
  for the sheet of Pick the best when the training ends well.
- **Earlier trainings**, under the fields: those of the open dataset, the newest
  first, then those whose dataset is not known. Each row has the name, what became of
  it and the size it takes on the disk.
  - **Pick the best** opens that training in the next step.
  - **Delete** removes the training: the files of its epochs, its sheet, its log and
    record, and its LoRA in the LoRA list. It asks in place.
  - **Remove its files** (a training whose LoRA is in the list) removes the files of
    the epochs and the sheet, about 850 MB, and keeps the LoRA usable; it asks in place
    too. Another file can then no longer be picked.
  - Only files the app wrote are removed: a file of yours in the `<name>_epochs\`
    folder stays, and the folder with it. The images of the dataset are never touched,
    and a LoRA that comes from elsewhere has no row.
- **Pick the best** is on one training: the dataset's last that has files, the one of
  a row, or one of the step's menu. Its sheet is one image per file of the training,
  on the same prompt and seed, to see which file is best. The prompt (proposed: the
  trigger word and a plain scene) and the seed (777) are on the page, and a line says
  what the images will be made with: Create's settings when its model is the
  training's, else the model's own steps and guidance. **Make the sheet** is a job of
  the waiting line, as a generation is: **Stop** ends it, **Take it out of the line**
  while it waits. It takes about half a minute per image on a 12 GB card, most of it
  loading the model with the file, and the images show one by one. A sheet made again
  replaces the one before only once all its images are made. The images and
  `<name>_sheet.png` go to `<name>_epochs\`, not to the images folder.
- The file the LoRA list has is marked **In use**. A click picks an image, a double
  click opens it large (the arrows, Escape). **Use this one** puts the picked file in
  the LoRA list instead, under the same name; the notice has **Undo**, which puts back
  the file the list had. When the LoRA of that name in the list is none of the
  training's files, the page asks first (**Replace it** or **Keep it**), and there is
  no Undo. **Try it in Create** shows Create with the model selected, the LoRA in use
  and its trigger word in the prompt.

The same training from the command line: `train start --dataset <that folder>`;
the list and the removal: `train list`, `train delete NAME`.
Trainings from the window and sheets were run on Windows on one dataset (23 images, Animagine XL 4.0, a 12 GB card: 2,300 steps in about 34 minutes, a sheet of ten images in about five and a half).

# Hires fix

A second pass at a larger size, for more detail than the model's own size gives.

**Window.** **Sharpen during the run (latent)**, in Fine-tune: each image of the run
gets the second pass, enlarged in the latent. For an image that is already made,
**Sharpen detail** of the toolbar makes a new, larger file with the image's own model,
prompt, settings, LoRAs and seed; it enlarges with the upscaler in use, plainly when
none is installed. In both the app chooses the size, which the tool's tip says: at most
×1.5, lowered to what runs well on the card. Sharpen detail is faint, with its reason,
for an image that was already sharpened or upscaled, or that had a part redrawn. The
scale, the strength and the mode of the pass can be set from the command line only.

**Command line.** `--hires [--hires-scale N] [--hires-strength N] [--hires-steps N]
[--hires-mode pixel|latent|upscaler] [--hires-upscaler ID] [--hires-upscaler-cpu]`.

On a 12 GB card SDXL hires fits up to about ×1.125.

The first large second pass after the app starts can be ten times slower than the
next ones (SD 1.5 at 768 × 1152: 7 to 10 s per step, then about 0.45), with the same
image: see "A run that crawls on an NVIDIA card" under "When something goes wrong".

# Editing an image (img2img)

A new image made from an existing one: "How much may change" says how far it may move
from it.

**Window.** **Redraw from this image**, in the toolbar. The row above the image then
has the image it starts from (a click shows it), **How much may change** (0.5 at first)
and **Stop**; Generate reads **Redraw** and uses the panel's prompt. The source stays
from run to run, so each press is another try from the same image. The result has the
size of its source and is not sharpened. Stop, or the button again on the source, ends
it; so does deleting the source.

**Command line.** `--init <image.png> --strength N` (0.05 to 1). As in the window the
result has the size of its source and no hires pass: `--width`, `--height` and `--hires`
are not used, with a warning.

The same source, settings and seed give the same image, and the result can be edited
again with the seed kept. An Edit made before 2026-12-17, run again, gives another image.

The model needs a VAE encoder (`vae_encoder.onnx`); without it the tools that start
from an image are faint ("This model cannot start from an image.") and the headless run
stops with an error.

# Inpainting

Only a painted area of the image is redrawn.

**Window.** **Paint**, on the left of the image: the image shown becomes the source.
Paint the area (the left button paints, or erases with **Erase** chosen; the right
button always erases; `[` and `]` change the brush's size; `Ctrl+Z` takes back a
stroke, the last 20), write what should be there, **Redraw painted area**. With Paint
in hand and nothing painted, the button waits for an area. The row above the image has
the brush, **Clear** and:

- what the painted area starts from: **From the image** (what is there now), **From
  its surroundings** (the colours around it, to remove an object), **From a colour** (a
  plain colour, chosen in the picker or typed as six hex digits), **From noise** (random
  pixels, for something entirely new);
- **Soft edge**: the width of the blend between the redrawn area and the rest; "Auto"
  follows the size of the image;
- **How much may change** (0.75 at first).

Another press gives another try of the same area: the area belongs to its source, and
stays until Clear or Stop. A stroke on a result makes that result the source, with an
area of its own; **Show the source** goes back to the one before. Inside the soft edge
the image goes from the source to the new content: the nearer the kept image, the less
it changes.

**Command line.** `--init <image.png> --mask <mask.png> --strength N
[--mask-fill original|surroundings|colour|colour:RRGGBB|noise] [--mask-feather 0..64]`.
The mask is an image of the source's size, white where the image is redrawn.

# Extending an image (outpainting)

The image gets more room on one or more sides, and the run draws what is added.

**Window.** **Extend**, on the left of the image: the image shown becomes the source.
In the row, turn on **Left**, **Right**, **Top** or **Bottom** (several can be on), set
how many pixels each adds (64 to 512, 256 at first; one amount for all the sides),
write what the new part should show, **Extend**. The row shows the size before and
after, and the room added is drawn around the image. How much may change is 0.9 at
first. A painted area is redrawn in the same run, and what the added part starts from
is Paint's choice.

**Command line.** `--init <image.png> --extend left=256,right=128 --strength 0.9` (any
of `left`, `right`, `top`, `bottom`, in pixels).

The extended image has to fit what the model takes (SDXL: 1536 × 1024 at most); a
model exported at a fixed size cannot extend.

# Recolour

A painted area gets a new colour and keeps its lighting and folds, fainter when the new
colour is darker than the area. Nothing of its old colour stays: a pattern of two colours
becomes two shades of the new one. No model runs: it takes a moment.

**Window.** With **Paint** in hand, paint the area, choose a colour in the Recolour
card of the row (a picker: a square, a hue bar, ten ready colours, six hex digits),
**Recolour**. A new image is made from the source, at its full size; the area stays on
the source, for another colour. It waits in the line as any job.

**Command line.** `recolour --in x.png --mask m.png --colour RRGGBB --out
y.png [--mask-feather N]`.

# ControlNet

A control image guides the composition: its edges, the pose of a person, or its depth.
Each needs a ControlNet of that kind, imported for the model's family. The window calls
it a guide.

**Window.** **Guide**, on the left of the image. Give it a picture: **Choose a
picture**, **Use the image shown**, or a file dropped on the image with Guide in hand.
A picture means the guide is on, for every run until **Remove the guide**; it comes
back at the next start of the app. The row has what is read in the picture (**Pose**,
**Edges**, **Depth**), the ControlNet, how the picture is taken ("A photo: find the
pose", "A photo: find its edges", "A photo: find its depth", or "Already a drawn pose",
"Already drawn edges", "Already a depth map": the file is used as it is), **Strength**,
and for edges **Detail** (how many edges are read). With Guide in hand the middle shows
the picture as the model will read it, at the run's size; with another tool a chip says
the guide is on. It goes with Redraw, Paint and Extend.

A photo of another shape than the run is shown whole, with black bars; for depth it is
cut to the run's shape instead, centred (bars would read as "far away"), and so is a
depth map given as it is to a depth ControlNet. With a few-step model or LoRA (8 steps
or fewer) a strong ControlNet gives a flat, grey image: the row then says to try a
strength near 0.5. The guide keeps one ControlNet for the SD 1.5 models and one for the
SDXL models; with a family that has none installed it is on hold, and a notice says so.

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

**Window.** **Regions**, on the left of the image. Draw up to four boxes on what the
run will make, move and size them, or start from **Left | Right**, **3 columns** or
**Top | Bottom** and change the boxes after. A click on a box selects it and its text
is written in the row; `Delete` removes the selected box, **Remove all** every one.
Generate waits while a box has no text ("Write a text for each box first."). The row
says what the boxes cost: one more pass per text ("About 1.5 times as long" for two).
The boxes count with the other tools, and go when the app is closed.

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

**Window.** **Upscale**, in the toolbar, enlarges the image shown into a new file. Its
small arrow has ×2 or ×4 (×2 at each start of the app) and the upscalers of the
upscaler folder; the one chosen is kept in `config.json` (`upscalerId`) across
restarts, and Sharpen detail uses the same one. The Models screen lists them with what
each is good at (photos and painted styles, drawings with line art, a small fast one)
and has **Use this one**.

**Command line.** `upscale --in a.png --out b.png [--upscaler ID] [--scale N]
[--upscalers-dir DIR]`. Also `--then-upscale ID` on a `generate`: the image is
upscaled in the same run, to `<out>.upscaled.png`; an id that is not in the upscalers
folder stops the command before anything is loaded.

**The files.** An upscaler is a `.safetensors` file in the upscaler folder, of any
kind the app's upscaler library knows (Real-ESRGAN and many others); a `.json` of the
same name beside it gives its name, what it is good at and how many times it
enlarges (`"scale"`, 4 when there is none). An upscaler whose file enlarges another
number of times than its description says is refused, with the line to write. A
`.pth` file is not listed: the app opens no file of that kind. Upscale is run by the
image engine and needs the app's Python packages, as a model does. An `.onnx` file of
the same name beside an upscaler is used only by a model imported by an earlier
version of the app.

# Detail

The small faces of a finished image are redrawn at the model's size and laid back; the
rest of the image does not change.

**Window.** **Fix faces**, in the toolbar, on an image made in the app. It runs with
the model, the prompt, the settings and the LoRAs saved in the image, not with those of
the panel, and makes a new file. It is faint, with its reason, when it cannot run (no
settings in the image, a LoRA of the image that is not there...). "Nothing to detail"
when no face is found or the faces are large enough. Hands and the strength of the
redraw are the command's only.

**Command line.** `detail --in image.png --out detailed.png [--strength 0.5]
[--max-regions N] [--boxes boxes.png] [--boxes-only] [--hands] [--no-faces]`. `--boxes` writes
the image with what was found drawn on it. Exit code 2 and no file when nothing was
redrawn. An image without generation data needs `--model` (or `--model-dir`) and `--prompt`.
With a model that takes no LoRA the image's LoRAs are left out, said in a `warning:` line.

Needs the `dwpose` detector and a model with a VAE encoder.

# Contact sheet

Several images side by side in one, each with a label.

**Window.** For a batch: the tick of the sheet beside the count of images, with a
count above 1; the sheet is `img_<t>_sheet.png`, and Create shows it at the end of the
run. For any images: select them in the Library, **Sheet**. A sheet waits in the line
as any job.

**Command line.** `--images N --contact-sheet` on a `generate` (writes
`<out>_sheet.png`), or `sheet --in a.png b.png c.png --out sheet.png
[--cell-size 512]`.

# What an image remembers

Each PNG made by the app holds its own generation data: prompts, seed, steps, sampler,
size, model, LoRAs, hires, the regions of a prompt per region, the source of an Edit, the
ControlNet, an upscale or a detail. An image whose data could not be written is saved all
the same, and said: a notice "Saved without its generation data" names the file in the
window, a line `note: NAME was saved without its generation data (the log has the
reason).` on the terminal, where the command still ends as a success.

**Window.** **Info and history**, in Create's toolbar, or the image opened large in the
Library, shows the data and, under **MADE FROM**, the images this one was made from,
step by step. **Open in Create** puts the prompt, the model, the LoRAs, the size, the
steps, the guidance, the seed, the guide and the regions back in the panel; Generate
then gives the same image. What Create has no control for (a sampler, a size without a
name, a guidance rescale, a pass of other figures) is kept too and shown in Fine-tune
under "From the image", each with a cross. A notice says what could not be put back.
The source of a redraw is not restored, nor what was done to the finished image (faces,
upscale, sharpen).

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

**An image made by another tool.** A PNG from A1111, Forge or a tool that writes the
same `parameters` text (as many images downloaded from Civitai do) is read too: the
prompt and negative, steps, sampler, CFG scale, seed, size, the hires pass, the model's
name and the `<lora:name:weight>` tags of its prompt. The Library shows its data as
made by another tool; the model is the name that tool gave it, never looked for among
yours. The filter **From other tools** lists these images.

- **Open in Create** fills the prompts and the settings and keeps the model selected.
  A sampler the app has is kept under "From the image"; one it does not have (`DPM++
  2M SDE`...) is left, and a LoRA that is not in the LoRA folder is not put in use: the
  notice and the log say each.
- `info` prints it, `generate --from-image` takes it with `--model` or `--model-dir`
  (without, it is refused: the file cannot say which of your models it is); a LoRA
  that is not in the folder, or named with its subfolder (`style/foo`), is left out
  with a line on the error output, a sampler
  the app does not have is said and replaced by the image's default (`--sampler`
  chooses).
- **Fix faces**, **Sharpen detail** and **Vary** are not offered for it (they need the
  image's own model).
- The same picture does not come out: each tool makes its noise from the seed in its
  own way. What comes is the recipe.
- Not read: JPEG and WebP (their data is elsewhere in the file), ComfyUI's graph, an
  image whose text was lost in a copy or a screenshot.

# Enhance (optional)

A language model on the computer rewrites the prompt from a short instruction. For now
it is the `enhance` command only (above): the window has no place for it yet, and
Settings has no LLM folder (`--llm-dir` names it).

# Importing a model or a ControlNet

**Import a model…** on the Models screen, **Choose…** a `.safetensors` checkpoint (or a
ControlNet file), **Import**; or the command `import FILE` (above), which does the
same. As soon as the file is chosen the page says what it is; a LoRA is not imported
(it goes in the LoRA folder, which **Open the LoRA folder** shows), and a file that
cannot be read as a model is refused with why. The first import sets up a Python
environment by itself, which takes a while and needs the network. After that an import
of an SD 1.5 or SDXL model or of a ControlNet needs no network: what it needs to know
about the family comes with the app. The page shows the three steps of a model
(Analyze the file, Set up Python, Convert) or the four of a ControlNet (Export in place
of Convert, then Validate the files), the one it is in, and the importer's last line.
A model is converted part by part (the UNet, the VAE, the text encoders), each checked
as it is saved: every weight is the file's, none is damaged. No image is made during an
import. The import goes on while another screen is shown:
Activity has it, with **Cancel**, and a notice tells its end. At the end the page has
**Use in Create** for a model. Importing the same file again resumes a first import
that was stopped; a re-import of a model that is there (and a ControlNet) starts over,
the model kept as it was, and the line of a stopped import says which. One import runs
at a time, and not during a training or a change of the Python packages.

An import starts by reading the whole file (`Reading the model file… n %`): the file
is known by its content, so the same file under another name, in another folder or
with another date is the same model, imported again under the same id, and a file of
the same name with other content is another model (`<id>_2`). A model imported with
`scripts/import_model.py` is recognised the same way when its file is chosen on the
page. A model imported before 2026-12-08 is known by its size and date until it is
imported again.

A model lands in `models/imported/<id>/` and in Create's list of models; a
ControlNet in `controlnets/<id>/`. When an import fails, the reason is on the page,
**Open the log's folder** shows where the whole output is: `python_env_setup.log` of the
app's local data folder (`%LOCALAPPDATA%\ImageGenerator\` on Windows).
"Import complete" means the model is in the list. If the list cannot be written, the
import fails with "the model is converted but could not be added to the model list";
importing the same file again adds it without converting it again.

If the model list (`models/imported/registry.json`) is lost or damaged, the models
whose import ended are listed again at the next start of the app, or of a command that
reads the list (`generate`, `detail`, `sequence`, `train start`); the log names each.

A model imported by a version of the app of before this one (its folder holds ONNX
files) is not in Create's list: the Models screen shows it, faint, as "Imported by an
earlier version". Importing its `.safetensors` file again replaces it under the same
name; until then nothing of it is removed. `list` names it under `notListed`.

**For now an imported model makes an image from a prompt, with a second pass at a
larger size or not, or from an image as a whole, with LoRAs**: this version
imports models for the new image engine, which is being built. Generate works with the
size, the steps, the guidance, the seed, several images and their sheet, with every
sampler and schedule, and with LoRAs, several at once, each at its strength. An Edit of
an image as a whole works too (**Redraw from this image** in the window, `--init` with
`--strength` from the command line), and so does "Sharpen during the run" (`--hires`,
with `--hires-mode pixel` or `latent`). Upscale works on any image. Anything
else on such a model is refused with a sentence that names it and says it is not built
yet: a redrawn part, an extension, a hires pass with an upscaler (`--hires-mode
upscaler`), a ControlNet, regions, the faces fixed, an image sharpened. A weight on a word, as in
`(word:1.2)`, counts as it always did. A LoRA is put into the model once: the first
image with it, or with another strength, waits a few seconds more (the bar says the
model is loading), the next ones do not. A LoRA that gives values that are not numbers
in a model stops the run with "The LoRA ... gives values that are not numbers in this
model": no image is made with a part of it. No image forms in Create during the run. The
engine is a second process;
it needs the app's Python packages, which an import installs, and on Windows the CUDA
ones for the card. The window starts it once it is shown, when the list has a model
(Activity has "Image engine: Starting" for those few seconds); a command starts it at
its first run. An engine that stopped during a run is started again by the next one.
One that cannot be started (it stopped three times in a row, its packages are not
the app's) is said in a notice, with **Try again**. While the Python packages are
installed or changed the engine is stopped, and Generate on such a model answers
that an image can be made once that has ended; it is started again after. The command line still runs an
ONNX model of an earlier import given with `--model-dir`.

A model of the list whose family is not SD 1.5 or SDXL (a list written by a newer
version of the app, or by hand) is not in Create's list: the Models screen shows it,
faint, with "This version of the app does not run it" and what the list says, and the
Train screen does not offer it.

---

# When something goes wrong

- Read the log of the run (the newest file of the `logs` folder, see "Where things
  are"): an error is a line with `ERROR`, and the line before it with the same job name
  (`[job 3]`, `[import]`...) usually says what was being done. The log's second line
  says which build wrote it. The window's errors are also in Activity until it is closed.
- "The graphics card is already in use", with **Run anyway** and **Cancel**, over the
  image: asked at a press on Generate or on a tool that makes an image, with nothing
  running, when the app has no model loaded yet and other
  programs hold 3 GB of the card or more (another window of the app, a command, a
  game). The figure is the whole card's: the driver does not say which program holds
  it. Cancel starts nothing. It is asked once per model load: while the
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
- "This model cannot start from an image": the model has no VAE encoder; Redraw, Paint,
  Extend and Fix faces need one.
- A control that is faint has its reason in its tip.
