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
those of pass 42 this file at `04691e8`, those of pass 43 this file at `d828f38`, those of pass 44 this file at `9142096`. The file was sorted on 2026-12-15:
the checks that waited for a screen of the Qt window went with its step,
what no pass can make is under "To report if ever seen", and what was dropped (two
covered by the tests, two of `main`'s window only) is this file at `0ed7e3a`.

"Window" means the app's own window, on Linux (`./build-cuda/image_generator`) or on
Windows. "Windows" means it has to be seen there.

## For the next pass

1. After QA pass 44, what was changed:
   - Settings, `Python packages`: a status line (`installed, with CUDA for the
     graphics card` on a box with an NVIDIA card), no button once the packages are
     the app's. On a new install: `not installed yet`, with `Install`; the first
     import installs the CUDA packages with the rest. An import started from Models,
     then Settings at once (while it reads the file): the button, when there is one,
     faint, `An import is running.`
   - Train, the Train step: a name typed, nothing else touched: the checks run again
     after a pause (the field keeps the keyboard). Escape puts the name back, the
     checks again. A short training done: the name proposed is the next free one
     (`qa44_kael_2` after `qa44_kael`).
   - Library, two images selected, `Add to a dataset`, `Choose a folder…`: the
     chooser opens; a dataset chosen: copied, a notice.
   - Models, `Import a model…`: a re-import of a model there, cancelled during the
     export: `Stopped. The model is kept as it was; importing the file again starts
     over.`; a first import cancelled during the export: `... resumes.`; one
     cancelled while it reads the file: `Stopped.`
   - A notice with Undo (a delete): it stays about 12 seconds, and while the mouse is
     on it; it leaves a few seconds after the mouse has gone. A question in place
     (`Forget it?`, `Replace it`, `Replace it and start`, `Stop`, a row's `Delete`)
     stays while the mouse is on it.
   - The Train step open, a generation started from Create: the row `The graphics
     card is free` goes, `A job is running on the graphics card...` is said; at its
     end the checks again.
   - A folder dropped on Train's images: `1 folder was left (only images are taken)`;
     files that are not images: the notice leaves by itself.
   - Settings, a folder that is not there typed in a row, Enter, then Escape: the
     folder in use is back, the red line gone.
   - Pick the best, Make the sheet: the images come one by one; the log has no
     `QML Image: Cannot open`.
2. Left from passes 42 to 44:
   - Create's `Info and history`, also with Compare left open in the Library: the
     grid is behind, not the two images. After a Delete, the notice covers no button
     of the card.
   - Compare with a sheet among them: `No generation data in this file` on its back,
     the others compared without it; `Show the images`: back, the zoom as it was.
   - `Fix faces` run twice on a face, the seed locked: no large shape of coloured
     specks.
   - After `Redraw from this image` the source stays; a right-button stroke on a
     result does nothing; `Show the source`, before any stroke, shows the area again.
   - The same model imported again while it is the model of Create, after a
     generation with it: the next generation runs on the new files.
   - Settings, `Install` (or `Update`) started: Activity shows `Python packages`
     with pip's last line, `Cancel` stops it (no `python.exe` of the install left), a
     notice at the end. Only on a box whose packages are missing or to update.
   - Train: a dataset with more trainings than fit: the rows scroll. An earlier
     training whose LoRA is in the list: `Remove its files` asks in place, removes on
     the second click (notice, the list).
2. The image engine, seen on Windows from the command line only (`b636ca6`; two
   models are imported there, `hassakuSD15_v13` and `dreamshaperXL_lightningDPMSDE`).
   The app makes an image from a prompt only; a LoRA, an edit, a guide, hires and
   the rest are refused by name until they are built.
   - The window opened: Activity shows `Image engine`, `Starting`, for a few
     seconds, then nothing; no notice.
   - `Generate` with each model: the image. `Generate` again with the same prompt:
     no wait before the steps on the SDXL model (the log: `Text ready in 0 ms`).
   - `Cancel` during the steps: stopped at once, and the next `Generate` makes its
     image without the engine starting again.
   - `python.exe` ended from the task manager during a run: a notice says the
     engine stopped, and the next `Generate` starts it again.
   - The window closed, during a run and with none: no `python.exe` left, the
     card's memory given back. The same with the app ended from the task manager
     while no run is on (on Linux this left the engine with its model on the card).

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
