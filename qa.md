# QA

Things that are built but that nobody has seen working yet: what to do, and what should
happen. An item is removed once it has been checked; what a check finds wrong goes to
`backlog.md`. Planned features are in `roadmap.md`.

This file does not grow with the passes. A pass gets no paragraph here: what it checked
and measured is its report (`qa-report-<n>/report.md` on the share) and the commit that
follows it (`git log --grep "QA pass"`). The paragraphs of passes 23 to 33 are this
file at `e3b5a5d`; the checks pass 34 ran are this file at `11bb38f`,
those of pass 35 (both runs) this file at `e0b9390`, those of pass 36 this file at
`01bed87`, those of pass 37 this file at `41e4869`, those of pass 38 this file at
`74f8e9d`, those of pass 39 this file at `c0de95b`, those of pass 40 this file at
`057b429`.

"Window" means the app's own window, on Linux (`./build-cuda/image_generator`) or on
Windows. "Windows" means it has to be seen there.

## Written after QA passes 28 and 29 (Windows)

1. The row's text when an install fails after its check passed (the network cut
   during the download of the CUDA torch, for instance: the pass has to find a way).
   Expected: `change to CUDA not finished`, then `Package installation failed (see
   python_env_setup.log). The next import finishes it.` whole on the row's two lines
   (pass 28 saw the older text, with the log's full path, cut to `The next ...`).

## Left from QA pass 34 (Windows, build `11bb38f`)

The pass ran the checks of the trainings' list, of the command line as commands and of
what was written after pass 33; these are the ones it did not run.

1. The training page of a dataset with more trainings than fit.
   Expected: `n more below (the wheel)` and the wheel, by hand, moves the rows (the
   pass never had more than three rows).
2. `train list --dataset DIR` and the training page, for a dataset that has a training
   made before the record (no `run.json`, its `train.log` naming that folder), and with
   a `<name>_epochs\` folder without a log in the LoRA folder.
   Expected: the first under `Trainings of this dataset`, with the images, the length
   and the day of its log and no model; the second under the trainings whose dataset
   is not known. (The pass used a copy of the dataset: every earlier training named
   another folder, and none was without a log.)

## A LoRA given by its path (written 2026-12-10)

A checkpoint over 2 GB given to `--lora-file` is named as a checkpoint (QA pass 36,
B1). Left, not run by the pass:

1. Windows: the same checkpoint `.safetensors` over 2 GB copied into the LoRA folder.
   Expected: it is in no list, and `list loras` names it as not listed, with `a
   Checkpoint, not a LoRA`.

## An image made by another tool (written 2026-12-10)

On Linux: the domain tests (this app's own text read back, an A1111 text written by
hand from the format), `info` and `--from-image` on a hand-made PNG, Info and Reuse in
the window on it. Never on a real file from another tool.

1. Windows: a PNG made by another tool whose `parameters` text is the A1111 form (the
   prompt, `Negative prompt:`, then `Steps: ..., Sampler: ...`), copied into the output
   folder, then selected; Info, then Reuse; then `info` on it.
   Expected: Info starts with `MADE BY another tool`, the prompt has no `<lora:...>`
   tag, the LoRAs are LORA rows, the model is the name the other tool gives with
   "(as the other tool names it)"; Reuse fills the prompts, steps, CFG and seed, keeps
   the model selected, and the line under the buttons names what it did not take;
   Detail is greyed with "Detail needs an image made in the app". `info` prints the
   same. (QA pass 35b had a Civitai PNG whose `parameters` holds JSON: `No generation
   data in this file`, which is the roadmap's "more sources". A file in the A1111 form
   has still not been seen.)

## Failures said in the app's words: what is left (written 2026-12-11)

The rest of audit R17. Changed for the user: an out-of-memory error during an upscale
or a detail has its own words; an image saved without its generation data is said; the
"Preset not saved" banner waits for the end of a generation. Not changed for the
user: the other failure texts (they are now sorted in the code into the user's doing,
a mistake of the code, and a model that misbehaves), the import's messages when a new
export cannot be moved in. Ran on Linux: the domain and runtime tests, golden `verify`
exact 6/6 on SD 1.5 and SDXL with their LoRA (CUDA build). Not run: the
window, Windows, a real out-of-memory error in an upscale or a detail, an image saved
without its data (no way was found to make one on purpose: check 2 says what to
report if one is seen).

1. An out-of-memory error during an **Upscale** and during a **Detail**, if one can be
   made (another program holding most of the card).
   Expected: "Out of GPU memory during the upscale. Close other programs that use the
   card and try again." / "Out of GPU memory during the detail pass. ...", not a text
   that speaks of hires, and not the runtime's own words. The next generation works.
   To report if it cannot be made: nothing.
2. To report whenever seen: a banner "Saved without its generation data", or a line
   `note: ... was saved without its generation data` on the terminal, with the log's
   "Generation data not written (...)" line.

## After QA pass 36 (written 2026-12-12)

Two log lines the pass found wrong, changed on Linux, that need the Settings and Train
screens of `main`'s window (the two others were seen by pass 37).

1. Windows: an output folder typed in Settings as `C:/<folder>/out`, Save, a restart.
   Expected: the log's `Config loaded: outputDir=C:\<folder>\out`, with backslashes
   (`config.json` keeps the folder as typed). The pass read `C:/...` there.
2. The window, a model loaded by a generation, then the Train page opened.
   Expected: the log's `Image model unloaded for the Train page (loaded again by the
   next generation)`; it said `for a LoRA training`, with no training started.

## Left from QA pass 39 (branch `qt`)

The app folder is `image-generation-qt`.

1. To report if seen: Ctrl + the number pad's Enter in the prompt field, a prompt
   typed, starting no run (pass 39 saw it once; it worked when tried again by hand;
   pass 40 did not have that case), with NumLock's state.

## The logs folder (branch `qt`, written 2026-12-13)

Parts B to D of the log's design, seen by pass 40 but for this one.

1. To see once if it can be had: a run past 20 MB (a long session of generations).
   Expected: `<same name>.tail.log` beside it, which starts with the name of the
   first file; on Windows, when the tail is emptied it goes on writing (the emptying
   of a file the app holds open is not seen on Windows yet).

## After QA pass 40 (branch `qt`, written 2026-12-13)

What the pass found, changed on Linux.

1. `window --debug-crash-after 3000`, the window started by hand or through WMI.
   Expected: no dialog; exit code -1073741819; the run's log ends with
   `[CRASH] exception 0xC0000005 (access violation, writing 0x0) in
   image_generator.exe+0x..., thread N; minidump <run>.dmp`, and that `.dmp` is
   beside it (a few MB). Pass 40 saw `[CRASH] SIGSEGV`, exit code 1 and no dump:
   the signal handlers of before ran first; they are no longer set on Windows for
   SIGSEGV and SIGFPE.
2. After any crash with no `[CRASH]` line: the event log's entry, with
   `Get-WinEvent -FilterHashtable @{LogName='Application'; Id=1000} -MaxEvents 5 | Format-List`.
   Its code and module say what Windows ended (a heap corruption 0xC0000374 has no
   line of ours). A full dump of such a crash needs Windows Error Reporting's
   LocalDumps key on the machine (administrator): not set, to decide by Guillaume.
3. A `generate`.
   Expected: its last console line is `Log: <its path>`, after `ModelManager:
   releasing 1 cached model(s) on request.` (pass 40 saw the release's line last).
4. The search opened, Down twice, Escape; opened again.
   Expected: the current row is the first (pass 40 saw the third, the row run or left
   last).
5. `generate` of one step with `--debug-gpu-error-exit` (no command runs the LLM and a
   generation in one process: the case of an LLM on the card is not reachable here).
   Expected: the log's `generate: the process leaves as after a GPU error` and, last,
   `Exit after a GPU error: nothing more is released, the process ends now.`; the
   console's last line `Log: <its path>`; exit code 0; no Application Error in the
   event log (Id 1000) and no `[CRASH]` line.

## Create: model, size, Fine-tune (branch `qt`, written 2026-12-15)

For the pass at the end of step 4 (`roadmap_ui.md`). Seen on Linux under
Xephyr: the list, a change of family, the steps and guidance coming back with their
model, a model of one size, an SD 1.5 image with the pixels of the command's.

1. The window made as low as it goes (550), Fine-tune open, the wheel over the panel.
   Expected: what is above Generate scrolls, Generate stays in sight.
2. An SDXL model chosen, Portrait, its steps changed, Generate; the window closed and
   opened. Expected: an image of 832 x 1216; the same model is selected at the start,
   with the steps of the settings.

3. The LoRA folder on its usual disk, the window left open and used for a few minutes
   (a text typed, a slider dragged). Expected: no hitch each second (the folders are
   looked at once a second on the window's thread), and the log's `the folders' lists
   read in N ms` at the start: note N.
4. An SDXL model with a LoRA of its family at 0.8, Generate.
   Expected: the log's `Generation: with <file> at 0.8`, and the look of the LoRA.
5. Blocks, three blocks filled, Simple, Blocks again; then the window closed and opened.
   Expected: the blocks come back as they were written; the window opens in Blocks, its
   fields empty.
6. A long prompt pasted in Simple (more than 225 tokens).
   Expected: the field follows the cursor and the wheel; the count is red and says that
   the end is not read.
7. An SDXL model, ×4 and "One sheet of them", Generate. (Seen on Linux on SD 1.5 with 3
   images, which have the pixels of `generate --images 3`.)
   Expected: the image forms in its place, with no empty or black flash between two
   images nor at the end; the time left goes down and is about right (note what it says
   at the half and what was left in fact); the sheet is shown at the end, and the folder
   has the four images and the sheet.
8. The same, Cancel during the third image.
   Expected: the second image is shown, no sheet is made.
9. With no model loaded yet, another program holding 3 GB or more of the card (a game, or
   a `generate` running beside): Generate; then Cancel; Generate again, Run anyway.
   Expected: a card over the image says how much is taken, and Generate is faint;
   Cancel starts nothing; Run anyway starts the run. A second run with the model loaded
   asks nothing. (`window --debug-busy-card` shows the same card without the other
   program; only that was seen on Linux.)
10. A run of 4, an earlier image of the strip clicked during it, then the run's own
   square (the first). Expected: the image is shown with its toolbar, then the run with
   its progress card; left on the image, the end of the run does not change the view.
11. Copy, then a paste into Paint and into a chat program. Expected: the image.
12. Delete twice, then Undo twice on the notice. Expected: both images back in their
   places, in the folder too, with their dates; no "file in use" error.
13. Keep on an SDXL image, one word of the prompt changed, Generate; then Vary on an
   image made with a LoRA, with another model selected in the panel.
   Expected: the same composition; then another image in the look of the first, made
   with its model and LoRA (the log's `Generation from the window`), the panel as it was.
14. Thirty images or more in the strip, the wheel over it. Expected: it scrolls, with
   no hitch when a new image joins.
15. An SDXL run; during it, two more presses of Generate with another prompt and another
   model, then Cancel on the one that runs. Expected: "Generate · 2 waiting", both in
   Activity; the next starts at once with its own prompt and model (the log's
   `Waiting line: request N starts`), the memory of the first model given back.
16. Ctrl+Enter held down for two seconds during a run. Expected: one request added, not
   several. (On Linux under Xephyr four came of it.)
17. Four SDXL requests in the line and the app left alone to the end, then a close of the
   window with two waiting. Expected: four images; the window closes at once, no process
   left, no image of the two.
18. Fix faces on an SDXL image with small faces, then on the result of an Upscale.
   Expected: the card counts the faces ("Face 1 of 2 · step 3 of 12") over the image, the
   rest of the picture is unchanged, the result joins the strip.
19. Upscale ×2 then ×4 with each of the upscalers, right after an SDXL run, and a
   generation asked behind it. Expected: the seconds it took before in the old window
   (about 9 s for an SDXL image), not minutes; the generation behind loads its model again.
20. A pose detector's folder and an upscaler's file moved away while the window is open,
   then put back. Expected: Fix faces and the upscaler's row follow within two seconds, the
   tip of Fix faces saying "No pose detector is installed."
21. Sharpen detail on an SDXL image of 1024 x 1024 and on a Portrait, each right after its
   run, then a generation. Expected: the tip says 1152 × 1152 and 896 × 1344; the card
   counts the tiles ("Enlarging, tile 2 of 9"), then "Sharpening, step n of N"; the new
   image is larger and finer, its composition the same, no head or feet cut; no
   out-of-memory error and no step of several seconds. Note the time of each and of a step.
22. The same on an image with a LoRA, on the result of Fix faces, and Cancel during the
   tiles, then during the steps. Expected: the look of the LoRA, the fixed faces kept; a
   Cancel leaves no file and the next run works.
23. "Sharpen during the run (latent)" ticked on an SDXL model, two images. Expected: both
   are 1152 × 1152, softer than by the tool; Sharpen detail is faint on them ("Already
   sharpened."); another model chosen: not ticked there.

## The weights are no longer graph inputs (branch `qt`, written 2026-12-14)

The export kept every weight as a graph input, and ONNX Runtime printed one
`Initializer ... appears in graph inputs` warning per weight at each session it made
(`export_trace.py`). Seen on Linux on SD 1.5 (`perfectdeliberate_v5SD15`): a `generate`
with a LoRA printed 1,138 `[W:onnxruntime` lines before, 24 after (13 for the
ControlNet inputs, which stay inputs; 11 Memcpy and node-placement lines); the LoRA
changes the image as before; a plain image moves by a mean of 0.6 of 255, along edges.
SDXL was not imported on Linux (not enough memory).

1. Import `juggernautXL_ragnarokBy` again from its safetensors, under another id (the
   one of before kept beside it).
   Expected: the import ends; its log says the LoRA base weights of the UNet are all
   usable (as many as the import of before says).
2. `generate` on each of the two, same prompt and seed, with the JesscaTG LoRA, the
   console kept.
   Expected: the new one's console has no `appears in graph inputs` line but those of
   the ControlNet inputs (`down_block_residual_*`, `mid_block_residual`); the old one's
   has about a thousand more. The two images look the same.
3. The same two without the LoRA.
   Expected: each LoRA image differs from its plain one about as much on both models.

## The list command (written 2026-12-11)

"Before the port" 8, first part: `list WHAT` prints what is installed. Ran on Linux
(CPU build, a scratch app folder): the six lists (2 models and one whose folder is
missing, 4 LoRAs with their words, 7 ControlNets, 3 upscalers with the one in use, 2
detectors, 1 preset), `--json FILE` for each, `list things` (refused with the six
names, exit code 1), `help list`. Not run: Windows, the real app folder, an empty
folder, a model list that cannot be read.

1. Windows: `list models` on a copy of the app folder with no `registry.json`.
   Expected: `models: 0`, `list OK`.

## Left from QA pass 20

1. An image made before 2026-12-08 with a depth ControlNet and a photo of another shape
   than the run (black bars), run again with `--from-image` and no other flag.
   Expected: the same file as then, with its bars. Not run in passes 20 and 21: the
   reports of passes 17 and 18 keep only square depth images, so such an image has to
   be found or made with an older exe. (The rule is in the domain tests.)

## Left from QA pass 25

1. The recovery after an out-of-memory error on ONNX Runtime 1.32.0, as in pass 19
   (SDXL, the driver's Sysmem Fallback off by the user's hand): the next plain run
   after the error.
   Expected: it runs at its normal speed. (Not run in pass 25: the driver setting was
   declined. Pass 19 saw it on 1.24.4.)

## Not reachable

1. "Browse" of the import dialog during a generation cannot be reached (the way back to
   the menu is closed during a run): nothing to check, kept here so it is not asked
   again.
2. The text shown when no supported Python is found (`Install Python 3.11 or 3.12 …`):
   the test computer has one, so it is seen only if the app can be made not to find it.
3. A click on `LoRA (n)` while the model menu is open: the open menu lies over the
   button, so the click picks a model (pass 34).
4. An out-of-memory error made on purpose with hires (SDXL, in the window and with
   `generate`), to read the banner, the recovery and the log's line for the test of
   `sd::classifyOrtFailure`: the app's own limits prevent it. The slider stops before
   the size that does not fit, and `--hires-scale 2` on 1536 x 1024 is brought down to
   1.22 and ends well (pass 35b, K6). The path is run by `runtime_tests` (`testCardFull`,
   a toy UNet that asks for a tensor nothing holds). A real error's lines go into the
   test the day a log has one.

## To judge by eye (the passes made the images)

This is a question of taste, not a check.

1. `qa-report-16/img/F_app_sheet.png`: whether Recolour replaces the three inpainting
   tries of the wishlist (no. 18). Pass 16 found the folds and the light kept, the
   colour lighter than typed.
