# QA

Things that are built but that nobody has seen working yet: what to do, and what should
happen. An item is removed once it has been checked; what a check finds wrong goes to
`backlog.md`. Planned features are in `roadmap.md`.

"Window" means the app's own window, on Linux (`./build-cuda/image_generator`) or on
Windows. "Windows" means it has to be seen there.

QA pass 23 (2026-12-08, exe `7619970` of `main`, report `qa-report-23/report.md` on the
share) checked on Windows what was written after pass 22: the rail staying still when
the preview of a control image is made again, `--debug-frames` and F12, and a model
file known by its SHA-256 (another date, a copy under another name, a record of
before, the script's export, a ControlNet by script). All passed and are removed;
seven images of pass 21 made again are the same files (7 of 7). The saved frames show
that the rows of pixels lost in the maximized window are lost after the app (the
`Edge detail` item of `backlog.md`); the driver's present method was not tried and is
not in the scope. What the pass found is in `backlog.md`, "From QA pass 23".

QA pass 24 (2026-12-08, exe `7a6766e`, report `qa-report-24/report.md`) stopped at its
first check: the CUDA 12 package of ONNX Runtime 1.32.0 did not load on the test
computer's CUDA 12.4 and every model ran on the processor
(docs/00_overview/build_system.md). It saw an unknown command-line flag refused on
Windows (removed from here) and no connection during one SD 1.5 run on the processor.
The build then went to CUDA 13.

QA pass 25 (2026-12-08, exe `1d56a6a`, report `qa-report-25/report.md`; CUDA 13.5 and
cuDNN 9.29 on the test computer) ran that pass again on the card. All passed and are
removed: the three sessions on CUDA at 81.7 ms a step for SD 1.5, the seven images of
pass 21 the same pictures (mean difference 0.35 to 0.93 on 255) and the same files
when made twice, the steps as fast as in pass 23 and the models loaded about twice as
fast, the peaks of the card 4557 and 11837 MiB, every thing that runs a model, the
LLM, an import and its model, no connection headless or in the window, and the
reading of the file shown as `Reading the model file… n %` (it starts at once, so
`Analyzing file…` is never seen, and the last value seen is 94 %). The loud fallback
to the processor was seen by accident. Not run: the recovery after an out-of-memory
error (below). Its one finding, an SDXL image on the processor that did not follow the
prompt, was the pass's own script: the prompt had lost its quotes and the run used its
first word, `a` (the run's log). What it showed is that a word belonging to no flag was
passed over without a message; that is written (below).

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

## Written after QA pass 25 (Windows)

Built on Linux, in the domain tests; the binary not run, not in a Windows exe yet.

1. A headless run with a prompt that has lost its quotes:
   `--headless-generate --model … --prompt a stone house by a lake --seed 1`.
   Expected: it stops at once, before any model is loaded, with `unexpected word
   "stone" after --prompt a: a value with spaces needs quotes` and exit code 1. The
   same for a word after a switch (`--hires latent`: `… after --hires, which takes no
   value`). Still accepted: `--headless-sheet --in a.png b.png c.png`, and
   `--headless-info FILE`. The command lines of an earlier pass (`batchA1.ps1`) run
   as before.

## The LLM library 0.20.0 (Windows)

The Windows build goes from ONNX Runtime GenAI 0.12.0 to 0.20.0 (the two
`onnxruntime-genai*.dll`; the app's code is unchanged). Compiled only: it has run on
no computer. The new library holds a client that sends usage data to Microsoft unless
`ORT_DISABLE_TELEMETRY` is set, which the app does at its start
(docs/00_overview/build_system.md).

1. The app folder after the deploy: `onnxruntime-genai.dll` is 10,316,088 bytes and
   `onnxruntime-genai-cuda.dll` 5,214,520 bytes.
   Expected: both, and the app starts in the window with the LLM bar there.
2. Enhance on a short prompt, then a generation, then Enhance again, as D2 of pass 25.
   Expected: the two rewrites come as before (about 3 s to load the model, about 10 s
   to write), the generation between them is sound, no `ERROR` line. If Enhance
   fails or the bar is absent, the text of the log.
3. No connection: the process's connections listed every second
   (`Get-NetTCPConnection -OwningProcess <pid>`, `Get-NetUDPEndpoint`) from the start
   of the app, through the two Enhance and the generation, to its closing.
   Expected: none at any time. Any remote address seen, with its port
   (`mobile.events.data.microsoft.com` would be the library's client).
4. Nothing kept: no new file or folder under `%LOCALAPPDATA%` and `%APPDATA%` after
   the session, apart from the app's own (`ImageGenerator`).
   Expected: none (the client would keep a device identifier).

## OpenCV 4.14.0 (Windows)

The Windows build goes from OpenCV 4.10.0 to 4.14.0 (compiled into the exe: reading
and writing image files, resizing, the edge detector, drawing). Linux stays on the
system's 4.6.0. Compiled only: it has run on no computer.

1. The seven images of pass 21 made again with `--from-image` (A1 of pass 25),
   compared with pass 25's by pixels, not by file.
   Expected: the same pixels in each (largest difference 0). Say for each whether the
   file is also the same: a newer PNG library may pack the same pixels another way,
   which is not a fault. If the pixels differ, the mean and the largest difference.
2. One of each path that resizes an image, with the command lines of pass 25 and
   compared with its images by pixels: hires in pixel mode on SD 1.5 (B3), an Edit
   with a mask (B7), a ControlNet from a photo with the edge detector (`--control-canny`,
   B5), an extension (B7).
   Expected: sound images, the same pictures; the pixels the same or nearly (give the
   mean and the largest difference, and where it sits).
3. `--headless-canny` on the photo of pass 25, compared with that pass's edge image.
   Expected: the same pixels.
4. A contact sheet (`--headless-sheet`, three images) and an upscale
   (`--headless-upscale`).
   Expected: the sheet's labels are drawn and readable, the upscaled image is sound.
5. An image of each kind read from outside, in the window: a JPEG and a PNG as the
   source of an Edit, a PNG with transparency as a control image.
   Expected: each is shown and used as before, no `ERROR` line.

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
