# QA

Things that are built but that nobody has seen working yet: what to do, and what should
happen. An item is removed once it has been checked; what a check finds wrong goes to
`backlog.md`. Planned features are in `roadmap.md`.

"Window" means the app's own window, on Linux (`./build-cuda/image_generator`) or on
Windows. "Windows" means it has to be seen there.

QA pass 22 (2026-12-08, exe `f98e882` of `main`, report `qa-report-22/report.md` on the
share) checked on Windows what was written after pass 21: the preview of a control
image following the ControlNet's kind, the SIZE card's name following what is typed,
the chips' boxes and the `Window sizes:` line of the log. All passed and are removed;
seven images of pass 21 made again are the same files (7 of 7). The row of pixels lost
at three heights of the maximized window is still there, measured and not explained,
and the rail was seen to jump: both are in `backlog.md` (the `Edge detail` item, and
"From QA pass 22").

## Left from QA pass 20

1. An image made before 2026-12-08 with a depth ControlNet and a photo of another shape
   than the run (black bars), run again with `--from-image` and no other flag.
   Expected: the same file as then, with its bars. Not run in passes 20 and 21: the
   reports of passes 17 and 18 keep only square depth images, so such an image has to
   be found or made with an older exe. (The rule is in the domain tests.)

## Written after QA pass 22 (Windows)

Built on Linux and seen in no window; not in a Windows exe yet.

1. CONTROLNET card on an SD 1.5 model at 768 × 512, a square image, the button on
   "Already a control image", the Type on the canny ControlNet; drag the rail to its
   bottom. Click Type until the depth ControlNet, and on until canny is back; then
   choose another control image; then set the button on the pose method with a photo
   of a person.
   Expected: the rail does not move at any of these: the Type row stays on the same
   screen rows, and so do the cards under the CONTROLNET card. While a pose or a
   depth is being made the preview's place is an empty frame with `Detecting pose...`
   or `Estimating depth...` in it, then the preview. With a photo where no pose is
   found the frame goes and `No pose found in this image` is on a line of its own
   (the card is shorter then, and the rail may move). (In pass 22 a click on Type
   that reached depth, or another image chosen, drew the card about 190 rows lower.)

2. Start the app with `--debug-frames` (it opens maximized). CONTROLNET card on, canny,
   an image chosen, the rail placed so that the `Other image...` button crosses the
   middle of the window (screen row 526; pass 22, B4). Press F12, then capture the
   screen without moving anything. Un-maximize, and do both again.
   Expected: the log has a `Debug frames:` line at the start, with the card that
   draws the window, and a `Debug frame:` line at each F12; a file
   `Image_generator.frame_<n>.png` is beside the log each time. Without the flag F12
   does nothing and no file is written.
   To report: the `Debug frames:` and `Debug frame:` lines, copied whole; the size of
   each saved frame; the rows of the button, counted as in pass 22, in the saved
   frame and in the capture of the screen, maximized and not; whether the saved
   frame of the maximized window has the app's bottom band on its last rows.
   Then, only if the saved frame of the maximized window is 1920 × 1009 with the
   button 22 rows high: in the NVIDIA control panel, for this exe, set
   "Vulkan/OpenGL present method" to the value it does not have (`Prefer native` or
   `Prefer layered on DXGI Swapchain`), start the app again, count the first and
   last screen row the app draws on and the rows of the button; put the setting
   back. (`backlog.md`, the `Edge detail` item.)

3. Import dialog, a model file not imported yet (SD 1.5, then SDXL).
   Expected: the import starts on `Reading the model file… n %` and goes on as
   before; `import_source.json` of the model has a `sha256` of 64 characters, the
   same as `Get-FileHash -Algorithm SHA256` gives for the file (in lowercase); the
   app's log has an `Import: SHA-256 … read in … ms` line.
   To report: that line for each file (the time is not known yet), and whether Cancel
   during the reading ends the import at once and leaves no folder.

4. The same file picked again after its date was changed (`(Get-Item file).LastWriteTime
   = (Get-Item file).LastWriteTime.AddHours(1)`), and a copy of it under another name
   in another folder.
   Expected: both are the same model: a re-import under the same id, no `<id>_2`
   folder, one entry in the model list.

5. A model imported before this exe (its `import_source.json` has no `sha256`), its
   file picked again with its date unchanged.
   Expected: a re-import under the same id, and the record has a `sha256` afterwards.

6. `scripts\import_model.py --input <file> --output models\imported\<a name with a
   '.'>` run by hand with the app closed (a file not imported yet); then the app
   started and the same file picked in the import dialog.
   Expected: the script prints `Source record written: …` and the folder has an
   `import_source.json` with `sha256`; in the dialog the import ends at once on
   `already exported, added to the model list` under the script's folder name, and
   nothing is exported again. A ControlNet file run by hand with `--kind controlnet`
   gets the record too.

## Not reachable

1. "Browse" of the import dialog during a generation cannot be reached (the way back to
   the menu is closed during a run): nothing to check, kept here so it is not asked
   again.

## To judge by eye (the passes made the images)

These are questions of taste, not checks.

1. `qa-report-16/img/F_app_sheet.png`: whether Recolour replaces the three inpainting
   tries of the wishlist (no. 18). Pass 16 found the folds and the light kept, the
   colour lighter than typed.
2. `qa-report-17/img/`: the extensions (`B1_sbs.png`, `E1_sbs_lr.png`, `E1_sbs_tb.png`)
   and the painted masks (`A3_edge_zoom.png`, `B4_join_zoom.png`, `E3_zoom.png`) with
   the graded soft edge: whether the extensions are good enough as they are, and how
   bad the painted masks look (decided 2026-12-08: the graded edge stays for both;
   what is wrong waits for the inpainting ControlNet, `roadmap.md`, "Inpainting and
   outpainting: what is left").

## Left to the hand

1. Paint a mask by hand on a 1024 px image (SDXL).
   Expected: the ring and the stroke follow the hand without lag. (The passes painted
   with synthetic mouse moves only; those were fluid.)
2. The mouse wheel over a long prompt field, in Classic and in a block, by hand.
   Expected: the text scrolls. (The wheel events of the QA tool reach nothing in the
   app; in pass 16 the wheel by hand did scroll the Info column.)
3. The mouse wheel over a long Info column, by hand, at a normal width and at the
   narrowest and lowest window.
   Expected: the rows scroll and do not pass over the `INFO` header; at the narrowest
   window every row can be reached (pass 17 saw them cut after STEPS there, without a
   wheel to try).
