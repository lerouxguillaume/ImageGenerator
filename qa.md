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
passed over without a message.

QA pass 26 (2026-12-08, exe `7f121ef`, report `qa-report-26/report.md`) checked what
was written after pass 25. All passed and are removed: a word that belongs to no flag
is refused in about 0.1 s with its message, before anything is loaded, in a sequence
file too; with the LLM library 0.20.0 Enhance answers twice with a generation between,
and the app opens no connection from its start to its end (159 samples, the LLM
loaded, a minute idle) and keeps no file; with OpenCV 4.14.0 the 22 images of pass 25
made again are the same files, byte for byte (the seven of pass 21, hires in both
modes, an Edit, an extension, the ControlNets, the detectors' drawings, an upscale,
Detail, an SDXL image), a JPEG and a PNG with transparency are read. Nothing went to
`backlog.md`. Seen and left as it is: a headless run without `--guidance` runs at 8,
the window at 7 (not decided).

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

## The Python packages of an import (Windows)

The packages an import runs on were changed (`scripts/requirements_import.txt`: torch
2.11.0 to 2.15.0, diffusers 0.34.0 to 0.43.0, transformers 4.46.3 to 5.27.0,
onnxscript, onnx_ir, onnxruntime 1.25.1 to 1.32.0, safetensors, accelerate), and
Python 3.10 is no longer accepted (3.11 or 3.12). On Linux one SD 1.5 checkpoint
exported with them gives the same weight files and the same images as before
(docs/55_import/import_pipeline.md). Not seen: the dialog, Windows, SDXL, a
ControlNet. Models already imported are not touched.

1. The first import after the deploy, in the dialog (an SD 1.5 file that is already
   imported: a re-import).
   Expected: the dialog says the Python environment is set up again (`Setting up
   Python`, a few minutes of downloads), then the import runs to its end as before.
   `python_env_setup.log` ends without an error. Give the time of each phase.
2. That re-import's result against the folder it replaced (copy the old folder
   aside first): each file of the model, old and new, by SHA-256.
   Expected: the weight files (`*.onnx.data`, `*_weights.safetensors`) are the same
   files, the text encoder's too (transformers 5 names its weights otherwise and the
   export puts the old names back); the `.onnx` graphs may differ. Then three images with the same command
   lines as before the re-import (a plain one, one with a LoRA, one with a
   ControlNet).
   Expected: the same files as before, and the same `layer(s) patched` counts.
3. The same for an SDXL file (a re-import of `juggernautXL_ragnarokBy`, 3 to 4
   minutes): the files by SHA-256, then a plain image, one with a LoRA, hires, one
   with a ControlNet, against the same runs made before the re-import.
   Expected: sound images, the same pictures. Whether they are the same files is
   not known (SDXL was not tried on Linux): give the pixel difference if not. The
   `layer(s) patched` counts of the LoRA run are the same for both text encoders
   and the UNet; a lower count for a text encoder means its weights lost their
   `text_model.` names.
4. A ControlNet file imported in the dialog (one that is already there, into a copy
   of the folder or after moving the old one aside), then an image with it.
   Expected: the import ends, the image follows its control image as with the old
   folder (the same file, or the pixel difference).
5. No connection to Microsoft during an import: the connections of the app and of
   its Python child processes listed every second during check 1's export and
   verification (after the downloads of the setup, which do go to the network:
   pypi.org, files.pythonhosted.org, download.pytorch.org, and huggingface.co for a
   config on a first import).
   Expected: none to `mobile.events.data.microsoft.com`, and none at all during the
   export and the verification of a re-import.
6. A computer with only Python 3.10 cannot be tried here; the text shown when no
   supported Python is found reads `Install Python 3.11 or 3.12 …` (seen only if
   one can make the app not find its Python).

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
