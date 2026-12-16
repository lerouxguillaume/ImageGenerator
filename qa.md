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
`057b429`, those of pass 41 this file at `3c2397f`. The file was sorted on 2026-12-15:
the checks that wait for a screen of the Qt window are in its step of `roadmap_ui.md`,
what no pass can make is under "To report if ever seen", and what was dropped (two
covered by the tests, two of `main`'s window only) is this file at `0ed7e3a`.

"Window" means the app's own window, on Linux (`./build-cuda/image_generator`) or on
Windows. "Windows" means it has to be seen there.

## For the next pass

1. On an SDXL model, `generate --hires --hires-scale 1.125 --hires-mode upscaler
   --hires-upscaler realesrgan_x4plus` at 1024 × 1024, nothing else on the card.
   Expected: `Upscale done: 25 tiles ... in` a few seconds (pass 41: 120.7 s, the
   base pass's memory not given back before the upscaler; on Linux after the change
   5.7 s, the file the same byte for byte); no `Hires: the upscaler ... does not fit`
   line; `sharpen` of the plain image still has its pixels.
2. `sharpen` of an image already sharpened.
   Expected: on the error output `sharpen: <file>: Already sharpened.`, no
   `bad command line:` and no help line (pass 41 had both); exit code 1; no file.
   The same for a plain image whose model is not installed (its id changed in a copy
   of `registry.json`, or the model moved away): `sharpen: <file>: Its model is not
   installed: <name>.`, not "give --model or --model-dir" (`sharpen` takes none).
3. Copy on Create's toolbar, then a paste into a chat program (pass 41 pasted into
   Paint only). Expected: the image.
4. `list models` on a copy of the app folder with no `registry.json`.
   Expected: `models: 0`, `list OK`.
5. A checkpoint `.safetensors` over 2 GB copied into the LoRA folder.
   Expected: it is in no list, and `list loras` names it as not listed, with `a
   Checkpoint, not a LoRA` (given to `--lora-file` it is named so since pass 36, B1).
6. A PNG made by another tool whose `parameters` text is the A1111 form (the prompt,
   `Negative prompt:`, then `Steps: ..., Sampler: ...`), then `info` on it. Never seen
   on a real file (pass 35b had a Civitai PNG whose `parameters` holds JSON: `No
   generation data in this file`, the roadmap's "more sources").
   Expected: `MADE BY another tool`, the prompt without its `<lora:...>` tags, the
   LoRAs as LORA rows, the model as the other tool names it, "(as the other tool names
   it)". The window's Info and Reuse on it: `roadmap_ui.md`, step 6.
7. `config.json`'s `outputDir` written by hand as `C:/<folder>/out`, then the window
   started. Expected: the log's `Config loaded: outputDir=C:\<folder>\out`, with
   backslashes, `config.json` unchanged (pass 36 read `C:/...`).
8. `train list --dataset DIR` for a dataset that has a training made before the record
   (no `run.json`, its `train.log` naming that folder), and with a `<name>_epochs\`
   folder without a log in the LoRA folder. Expected: the first under `Trainings of
   this dataset`, with the images, the length and the day of its log and no model; the
   second under the trainings whose dataset is not known. (Every earlier training named
   another folder and had a log: a copy of the dataset is needed.) The Train page's
   side: `roadmap_ui.md`, step 8.

9. Step 5 of `roadmap_ui.md`, the tools of Create (Redraw, Paint, Recolour, Extend,
   Guide, Regions), on SD 1.5 and SDXL. Expected: the window's runs have the pixels of
   the commands' (seen on Linux on SD 1.5 only); an SDXL run with a guide or with boxes
   stays out of the shared memory; the Windows file chooser gives a guide its picture.
10. By Guillaume's hand, as the QA tool cannot drag: a stroke and its undo, `[` and `]`
    on a French keyboard, a box drawn, moved and sized, a picture dropped with Guide in
    hand.

## To report if ever seen

A pass cannot make these on purpose; each is said in the report when it happens.

1. A crash with no `[CRASH]` line: the event log's entry, with
   `Get-WinEvent -FilterHashtable @{LogName='Application'; Id=1000} -MaxEvents 5 | Format-List`
   (its code and module say what Windows ended; a heap corruption 0xC0000374 has no
   line of ours). A full dump needs Windows Error Reporting's LocalDumps key
   (administrator): not set, to decide by Guillaume.
2. An install that fails after its check passed (a network cut during the CUDA torch's
   download): the row should read `change to CUDA not finished`, then `Package
   installation failed (see python_env_setup.log). The next import finishes it.`, whole
   on its two lines (pass 28 saw the log's full path, cut).
3. An out-of-memory error during an Upscale or a Fix faces: "Out of GPU memory during
   the upscale. Close other programs that use the card and try again." / "... during
   the detail pass. ...", not the runtime's words; the next generation works.
4. The next plain run after an out-of-memory error, on ONNX Runtime 1.32.0 with the
   driver's Sysmem Fallback off: at its normal speed (pass 19 saw it on 1.24.4; the
   driver setting is changed only at Guillaume's word).
5. A banner "Saved without its generation data", or `note: ... was saved without its
   generation data` on the terminal, with the log's "Generation data not written
   (...)" line.
6. A run's log past 20 MB: `<same name>.tail.log` beside it, starting with the name of
   the first file; on Windows, writing goes on once the tail is emptied.
7. Ctrl + the number pad's Enter in the prompt field starting no run (pass 39, once;
   with NumLock's state).
8. The text when no supported Python is found (`Install Python 3.11 or 3.12 …`).
