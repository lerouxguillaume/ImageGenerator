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
those of pass 42 this file at `04691e8`, those of pass 43 this file at `d828f38`. The file was sorted on 2026-12-15:
the checks that wait for a screen of the Qt window are in its step of `roadmap_ui.md`,
what no pass can make is under "To report if ever seen", and what was dropped (two
covered by the tests, two of `main`'s window only) is this file at `0ed7e3a`.

"Window" means the app's own window, on Linux (`./build-cuda/image_generator`) or on
Windows. "Windows" means it has to be seen there.

## For the next pass

1. `list models` on a copy of the app folder with no `registry.json`.
   Expected: `models: 0`, `list OK`.
2. `train list --dataset DIR` for a dataset that has a training made before the record
   (no `run.json`, its `train.log` naming that folder), and with a `<name>_epochs\`
   folder without a log in the LoRA folder. Expected: the first under `Trainings of
   this dataset`, with the images, the length and the day of its log and no model; the
   second under the trainings whose dataset is not known. (Every earlier training named
   another folder and had a log: a copy of the dataset is needed.) The Train page's
   side: `roadmap_ui.md`, step 8.
3. After QA pass 43, what was changed:
   - Paint, the strength set to 1, `Redraw painted area`, then a stroke on the result.
     Expected: the strength is still 1, and so on the result after it; the same with 0.6.
   - Paint with the colour panel of Recolour open, then a stroke on the image; the same
     with the list `From the image` open. Expected: it closes and the stroke is there
     whole, from its first point; a click inside the panel paints nothing.
   - An image of another tool whose text has `Denoising strength: 0` and no hires pass
     (`qa43_other.png` of `qa-report-43\lib\`), in the window and by `info`. Expected: no
     SOURCE row. Its Open in Create: the prompts, steps, guidance and seed are put back, a
     notice says what was not; Fix faces, Vary and Sharpen are faint with their reason.
   - All the images shown in Create deleted at once from the Library. Expected: no
     `QFSFileEngine::open: No file name specified` in the log.
   - The icon bar: Library directly under Create, then Train and Models. The trash is an
     icon at the left of the Library's search. Expected: no count, the tip `Trash`; not
     there while the trash is empty, and the search does not move when it comes.
   - An image opened in the Library: it is over the grid, seen through the dark, with its
     data in a card at the right. Expected: a click on the dark, the cross and Escape close
     it, on that image in the grid; a click on the image, on the card or on a faint arrow
     does not; the wheel and Tab reach nothing behind. The same from Create's `Info and
     history`, also with Compare left open in the Library: the grid is behind, not the two
     images. After a Delete, the notice covers no button of the card.
     A double click on an image of the grid opens it and nothing more, also on one that is
     where the dark, `Open in Create` or `Delete` comes.
   - Compare with two, three and four images selected (one and five: faint, `Select two to
     four images.`). Expected: the oldest at the left; the wheel, a drag and a double click
     move them all, at the same place. `Show the settings` turns them all over: every
     setting, at the same height on each, what is not the same in all of them lit, in a
     prompt its words only; they scroll together. `Show the images`: back, the zoom as it
     was. With a sheet among them: `No generation data in this file` on its back, and the
     others are compared without it.
   - In Compare, `Delete` under one of four. Expected: the three others stay side by side,
     on the face that was shown; under one of two: the grid, the other one marked and
     nothing selected.
   - Fine-tune's Seed, the lock open: generate twice, then pick the first image in the strip.
     Expected: another seed each time, and the field shows, faint, the one of the image
     shown. The lock closed there: that seed, and the next run has it (one image, `Seed
     locked` over the image). Opened again, or the field emptied: a new seed. A seed typed
     closes the lock.
   - Paint on a plain background, strength 0.5, the seed locked: `Redraw painted area`,
     then the same area again on the result, twice. Expected: what the prompt asks each
     time, no large shape of coloured specks. The same on a face with `Fix faces` run
     twice (on Linux it was tried on a helmet only).
4. Compare, an image of 512 and its upscale, by Guillaume's hand: a double click on the
   smaller one. Expected: both zoom. (Pass 43: nothing happened on that side, twice; on
   Linux the same two images zoom from both sides.)
5. What passes 42 and 43 left of Create and of Compare:
   - The bar beside the image: what Paint, Extend, Guide or Regions made stays and counts
     once the tool is put down. Paint or Extend put down with nothing painted and no side:
     the button reads `Generate` again and the row says no source; after `Redraw from this
     image` the source stays.
   - The window as small as it goes (980 x 640), each tool in hand and none, with and
     without a source. Expected: nothing lies over the tools, the four can be clicked.
   - Regions in hand with a box without a text. Expected: under the faint Generate,
     `Write a text for each box first.` (The guide's reason was seen.)
   - A box of Regions drawn, then the Library opened and Delete pressed with no image
     open. Expected: the box is still there.
   - A right-button stroke on a result does nothing; `Show the source`, before any stroke,
     shows the area again.
   - Compare at 980 x 640 with four images, turned over, one with regions, a guide and a
     long prompt. Expected: the settings scroll, each name under its label.
6. Settings (`roadmap_ui.md`, step 7, piece 1), on Windows:
   - Each folder's `Choose…`: the system's chooser opens at the folder in use (a relative
     one from the app's folder); a folder chosen is written with backslashes and taken at
     once: a LoRA put in the new LoRA folder is in Create's list within a second.
   - The images folder typed as `C:/<folder>/out` (a folder that is there), Enter, the app
     closed and started again. Expected: `config.json` has it as typed, the log's
     `Config loaded:` line has backslashes, the Library shows that folder.
   - A folder that is not there typed in any row. Expected: under it, `There is no folder
     at ...` in red; the folder in use stays (the log says `not taken`).
   - `Open` on each row: Explorer opens the folder; on a folder that is not there yet
     (the images folder before the first image): a notice says so.
   - An image deleted in the Library, the images folder changed in Settings, then
     `Undo the last delete` (the notice's Undo, or the search). Expected: the image is
     back in the first folder, not in the new one, and the Library of the new folder
     does not show it.
   - The row `Python packages`: the state; `Install CUDA packages` asks again before it
     starts, `Not now` leaves it; started, Activity shows `CUDA packages for the import`
     with pip's last line, `Cancel` stops it; at the end a notice. (On a box where the
     change is not wanted: only the ask and `Not now`.)
   - `This computer`: the card's name and memory, and the build as `--version` prints it.
7. Models (`roadmap_ui.md`, step 7, piece 2), on Windows, with the real model folder:
   - Each tab: the counts, the cards, `Read from` the folder of the settings; `Open
     folder` opens it in Explorer.
   - A model's `Use in Create`: Create shown with it, its steps and guidance. A LoRA of
     the other family: no button, why under its words; one of the model's family: ticked
     in Create, its card says `In use`. `Use this one` on an upscaler: Upscale in Create
     uses it, and after a restart too.
   - A model whose folder is renamed while the app is open, then Models opened again
     (another screen and back): faint, `Not found`, `Forget`; the folder named back and
     the page opened again: a model again. `Forget`, then
     `Forget it?` within 4 seconds: gone from the page and from Create's list,
     `registry.json` without it, its folder untouched; the first click alone, 4 seconds:
     back to `Forget`.
8. The lists read from folders on a thread of their own (`roadmap_ui.md`, step 7):
   a LoRA copied into the LoRA folder on the share while a slider of Create is dragged.
   Expected: the drag does not stop; within a second or two the LoRA is in `+ LoRA` and
   on Models; the log has `the folders' lists read again in N ms` (say N). A LoRA
   removed: gone from the lists the same way. The app closed: it ends as before.
9. Import (`roadmap_ui.md`, step 7, piece 3), on Windows: `Import a model…` on Models.
   - `Choose…`: the system's chooser, `.safetensors` only; the next time at the folder of
     the last file. An SDXL checkpoint: `SDXL · F16` (or its type) at once.
   - Import an SDXL model never imported: the steps lit one after the other, the
     export's `UNet 3 of 5`, the time; Create shown during it, then Activity: `Import of
     <file>` with its step and `Cancel`; at the end a notice, the checks under `Check the
     model`, `Imported: it is in the model list`; `Use in Create` selects it.
   - The same model imported again while it is the model of Create, after a generation
     with it: the import ends, and the next generation runs on the new files.
   - A ControlNet file: four steps, `Imported: it is in the guides`, in Guides of Models.
   - A LoRA file: `A LoRA is not imported: put it in the LoRA folder.`, Import not
     offered, `Open the LoRA folder` opens it.
   - An import cancelled during the export: `Set up Python` or `Export (cancelled)`,
     `Stopped. ...`; imported again: it resumes.
   - While it runs, `Install CUDA packages` in Settings: refused, `An import is running`.
   - The app closed during an import: it ends; the next start lists no half model.
10. Train, the Images step (`roadmap_ui.md`, step 8, piece 1), on Windows, with the real
    dataset (`kael`):
    - Train opened: the dataset opened last is open, its images with a dot each, the
      count above them; the tick of an image unticked and ticked again: `dataset.json`
      follows, the count too.
    - The chip's menu: the datasets opened last with their folders; `Open a folder…` at
      the open one's folder; the output folder itself chosen: a notice says why, the
      dataset in use stays; `Show the folder` opens it in Explorer.
    - `New dataset…` with a name: the folder made beside the dataset opened last, open,
      empty; a name with `:` or one already there: a notice, nothing made.
    - `Add images…`: three images and the `.txt` of one chosen at once: copied, that one
      with its caption, a notice `3 images added to ...`. The same files dropped from
      Explorer: copied again as `_2`. A folder dropped: nothing, a notice.
    - An image copied into the dataset's folder in Explorer, then the window clicked:
      it is in the grid.
    - In the Library, two images selected, `Add to a dataset`, a dataset of the menu:
      copied (no caption), the notice's `Open` shows Train on that dataset; `Choose a
      folder…` asks which.
11. Train, the Captions step (`roadmap_ui.md`, step 8, piece 2), on Windows, with `kael`:
    - `Next: Captions`: the first image without a caption, the keyboard in the field;
      a caption typed, `Page Down`: the `.txt` written, the next image; `Page Up` back:
      the caption there. The count of tokens follows the typing, yellow past 75.
    - A caption changed, then `Escape`: the one of the file back; `Escape` again: the
      grid, nothing written.
    - A caption typed, then the Library: written; another dataset of the chip: written.
      One typed, the window closed: written.
    - An image made by the app copied into the dataset: `Start from its prompt`, its
      prompt in the field; `Ctrl+Z`: gone again. An image without a record: no button.
    - The field emptied on an image with a caption, `Next`: its `.txt` empty, the image
      `Needs a caption` in the grid.
    - The image shown deleted in Explorer, the window clicked: the grid, a notice naming
      it.
    - `Add images…` with images without a caption: the notice's `Caption them` opens
      the step.
    - The `.txt` of the image shown made read-only, a caption typed, `Next`: a notice,
      the image stays.
12. Train, the Train step (`roadmap_ui.md`, step 8, piece 3), on Windows, with `kael`
    and Animagine XL 4.0:
    - The step: the name proposed replaces nothing (`kael_tw_2` beside `kael_tw`), the
      trigger word and It learns those of the last training; the checks, each with its
      details on hover; a name typed, then the length: the checks again after a pause.
    - `kael_tw` typed: a warning that it is there, and Start asks once more ("Replace it
      and start"); a length `abc`: refused under the field, Start says why.
    - With a model loaded by a generation, the step opened: the log's `Image model
      unloaded for the Train page (loaded again by the next generation)`. A generation
      running, the step opened: the card's line, Start refused; at its end the checks
      run again by themselves.
    - A short training (`10` steps): the bar, the step and the time left, the files
      written; Activity has it with Stop; Create's Generate, Upscale and the Library's
      Sheet refused with `A LoRA training is using the graphics card.`; Import and the
      Python packages refused too. Its end: a notice, the LoRA in the list, the row
      first in the earlier trainings, the checks again.
    - Another short one, Stop asked then confirmed: stopped, its files kept, a notice.
    - The window closed during a training: the log's `training ended (stopped)`.
    - An earlier training's `Remove its files` and `Delete`: each asks in place, goes back
      by itself after 4 seconds, and removes on the second click (notice, the list).
    - Left from QA passes 34 and 36: a dataset with more trainings than fit: the rows
      scroll; the list of a dataset with a training made before the record and an
      `_epochs` folder without a log, as `train list` shows it.
    - On Captions: the trigger word's chip above the field.
13. Train, Pick the best (`roadmap_ui.md`, step 8, piece 4), on Windows, with `kael` and
    Animagine XL 4.0:
    - The step from the header, from "Next: Pick the best" and from a row's Pick the
      best; the menu of the trainings; the prompt proposed with the trigger word, seed 777;
      the line of what the images will be made with, Create on Animagine, then on another
      SDXL model (the model's own steps and guidance).
    - Make the sheet: the bar and "Image 3 of 10 · ...", the images as they come, Activity
      has it with Cancel; Create's Generate during it waits behind it in the line. Its
      end: the images, "In use" on the file of the list, the file with all of them in
      `kael_epochs`. A double click: one large, the arrows, Escape.
    - Stop during the third image, with a whole sheet made before: the one before is
      shown again; without one: the two made stay.
    - Start a training while a sheet waits or runs: refused with why; a sheet asked during
      a training: refused with `A LoRA training is using the graphics card.`
    - Use this one on another file, with a model loaded by a generation: the log's
      `Image model unloaded before a LoRA file was replaced`; the notice's Undo puts back
      the file before; Create with the LoRA ticked makes the image of the file in use.
    - The LoRA `kael.safetensors` replaced by hand by another file: Use this one asks once
      more ("none of these files"), no Undo after.
    - Try it in Create: Animagine selected, the LoRA ticked at 1, the trigger word in the
      prompt.
    - A short training with "Then make the sheet of its files" ticked: its sheet starts
      at its end; unticked, kept unticked after a restart.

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
