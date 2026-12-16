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
`057b429`, those of pass 41 this file at `3c2397f`,
those of pass 42 this file at `04691e8`. The file was sorted on 2026-12-15:
the checks that wait for a screen of the Qt window are in its step of `roadmap_ui.md`,
what no pass can make is under "To report if ever seen", and what was dropped (two
covered by the tests, two of `main`'s window only) is this file at `0ed7e3a`.

"Window" means the app's own window, on Linux (`./build-cuda/image_generator`) or on
Windows. "Windows" means it has to be seen there.

## For the next pass

1. `sharpen` of a plain image whose model is not installed (its id changed in a copy
   of `registry.json`, or the model moved away). Expected: `sharpen: <file>: Its model
   is not installed: <name>.`, not "give --model or --model-dir" (`sharpen` takes none);
   exit code 1; no file.
2. An SDXL run with a guide: the shared memory of the card, read during the run.
   Expected: it stays flat (pass 42 read the card's own only: 11.79 of 12.0 GB at the
   most; with boxes and no guide the shared one stayed under 160 MB).
3. `list models` on a copy of the app folder with no `registry.json`.
   Expected: `models: 0`, `list OK`.
4. A checkpoint `.safetensors` over 2 GB copied into the LoRA folder.
   Expected: it is in no list, and `list loras` names it as not listed, with `a
   Checkpoint, not a LoRA` (given to `--lora-file` it is named so since pass 36, B1).
5. A PNG made by another tool whose `parameters` text is the A1111 form (the prompt,
   `Negative prompt:`, then `Steps: ..., Sampler: ...`), then `info` on it. Never seen
   on a real file (pass 35b had a Civitai PNG whose `parameters` holds JSON: `No
   generation data in this file`, the roadmap's "more sources").
   Expected: `MADE BY another tool`, the prompt without its `<lora:...>` tags, the
   LoRAs as LORA rows, the model as the other tool names it, "(as the other tool names
   it)". The window's Info and Reuse on it: `roadmap_ui.md`, step 6.
6. `config.json`'s `outputDir` written by hand as `C:/<folder>/out`, then the window
   started. Expected: the log's `Config loaded: outputDir=C:\<folder>\out`, with
   backslashes, `config.json` unchanged (pass 36 read `C:/...`).
7. `train list --dataset DIR` for a dataset that has a training made before the record
   (no `run.json`, its `train.log` naming that folder), and with a `<name>_epochs\`
   folder without a log in the LoRA folder. Expected: the first under `Trainings of
   this dataset`, with the images, the length and the day of its log and no model; the
   second under the trainings whose dataset is not known. (Every earlier training named
   another folder and had a log: a copy of the dataset is needed.) The Train page's
   side: `roadmap_ui.md`, step 8.
8. After QA pass 42, in the window:
   - Guide in hand without a picture, then Regions with a box without a text. Expected:
     under the faint Generate, `Choose a picture to guide by first.`, then `Write a text
     for each box first.`
   - A `Pose` guide on an SD 1.5 model, then an SDXL model, and back. Expected: Pose
     stays, each time with the family's own ControlNet.
   - The window as small as it goes (980 x 640), each tool in hand and none, with and
     without a source. Expected: nothing lies over the tools, the four can be clicked.
   - Ctrl K: about eight rows, the wheel and the arrows go to the others; opened again,
     it is on its first row.
   - An image deleted, its notice gone, then Activity. Expected: Undo on the latest
     `Image deleted`, which brings the image back; no Undo once nothing is left.
   - By Guillaume's hand: an area painted and redrawn, then a stroke on the result.
     Expected: the stroke follows the mouse from its first point, the image does not
     move, the area before is gone, and the next run starts from that result (its row's
     tile shows it). A right-button stroke on a result does nothing; `Show the source`,
     before any stroke, shows the area again.
   - The bar beside the image has four tools, none lit at the start. Expected: a tool
     pressed again is put down, the image's toolbar is back, and what it made (the area,
     the sides, the guide, the boxes) stays and counts; its tip says `Put Paint down`.
     Paint or Extend put down with nothing painted and no side: the button reads
     `Generate` again and the row says no source; after `Redraw from this image` the
     source stays.
   - The colour picker, in Paint's `Recolour` and, with `From a colour`, under the colour's
     square. Expected: a drag in the square or on the hue bar, and a click on a ready
     colour, change the square of colour and the six digits at once; digits typed move the
     handles; through grey or black the hue stays. Recolour gives the area that colour:
     navy (`1a2050`) on a red cloth is navy in its folds and in its lights, not violet.
   - The count beside Generate: `Other`, under ×1 to ×4. Expected: 12 and Enter: the
     button says ×12 and a run makes 12 images; 100 gives 64; a word or 0 changes nothing.
     Cancel in the middle: the images made so far are in the strip and the folder, and
     there is no sheet.
   - Fine-tune's Seed line. Expected: `Random` at each start; a number typed there, or
     `Use this image's seed`, gives every run that seed, the chip `Seed locked` is above
     the image, Fine-tune closed says `seed locked` and the count of images is faint at
     1; the cross of the field or of the chip goes back to `Random`. A seed typed and
     Ctrl+Enter at once: the run has it; so for the steps and the guidance, whose field
     then shows the value as it is taken. No `Keep` in the image's toolbar.
9. The Library (step 6 of `roadmap_ui.md`; the pass waits for its last piece), on the
   main app's output folder, about 300 images:
   - Opened from the icon bar, and by "All in Library" under Create's image. Expected:
     the newest first, with their count; the log's `Library: ... read in ... ms`; the
     tiles in sight have their image in a moment, and at once the second time.
   - Scrolled down, then an image copied into the folder and another removed by hand.
     Expected: both are seen within about a second, and the page does not go back to
     its top.
   - An image opened by a click, and by the arrows then Enter. Expected: its data at the
     right, whose text can be selected; Left and Right go to the newer and the older
     one; Escape goes back to the grid, on that image, also after a click in the data.
   - An image that was upscaled, sharpened or had its faces fixed. Expected: "MADE FROM"
     lists each image before it, the first one first, and a click opens it; one that was
     deleted is said "Not in this folder".
   - Delete (the button, then the key) in the open view, then Undo. Expected: the next
     older image is shown, then the deleted one again. The same with Undo from Create
     (the search, "Undo the last delete"): Create keeps the image it shows.
   - In Create, a box of Regions drawn, then the Library opened and Delete pressed with
     no image open. Expected: the box is still there.
   - The heart: on a tile under the mouse, in the open view, under Create's image, and
     the key F in each. Expected: the three agree at once; kept after a restart (in
     `favourites.json` of the output folder); an image deleted then restored has it
     still. F in a text types an f.
   - "Open in Create" on images of the app before, then Generate at once: one with
     another sampler, one with the hires pass (pixel, latent, upscaler), one with a
     LoRA, one with regions, one with a ControlNet. Expected: the same image again
     (seed locked); what Create has no control for is under "From the image", and its
     cross takes it away; a notice says what could not be put back, one line each.
     Faint for a file without data.
   - The search (Ctrl+F) and the chips under "Library". Expected: the images change as
     the words are typed, with "38 of 305 images"; the menus list the models and LoRAs of
     the images, with their counts; the filters add up, and `All` lets go of everything,
     the search too. To report: the log's `Library: the data of ... images read in ... ms`.
   - With `Favourites` on, an image opened and its heart taken away. Expected: it stays
     until it is left, then it is gone from the list. An image of "MADE FROM" that the
     filters hide opens too, with its neighbours.
   - A search that hides the image Create shows, then "Show in the Library" in Create.
     Expected: the search is emptied and the image is marked.
   - Several images selected: by the round tick, Ctrl and a click, Shift and a click,
     Space, Ctrl+A. Expected: the bar says how many; a search that hides some lets go of
     them; Escape selects none. Delete, then Undo: they all go and all come back, at
     their places.
   - `Sheet` on two images or more, also while a generation runs. Expected: it waits in
     Activity, then "Sheet saved" with `Show`; Create's image and strip do not change.
     Faint for one image, and for more than 64.
   - The trash: the chip `Trash 3` after three images are deleted, none when it is empty.
     Expected: the last deleted first, with how long ago; a click ticks, `Restore` puts
     them back at their places, with their hearts; an image whose name is taken since
     stays there, with a notice. Escape leaves it.
   - `Compare` with two images selected: an image and its upscale, its sharpened one, two
     prompts, two LoRA strengths. Expected: the older at the left; only what differs is
     listed, the words of one side lit; the wheel, a drag and a double click act on both
     and the same place is seen in each. `Delete` under one sends it to the trash and goes
     back to the grid, nothing selected; the Delete key does nothing there.
   - Under Create's image, "Info and history" and "Show in the Library", also just after
     a run. Expected: that image, open or marked in the grid. Faint for an image dropped
     from another folder.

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
