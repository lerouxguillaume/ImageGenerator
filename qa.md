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
The build then went to CUDA 13; everything else of that pass is still below, for pass
25.

## Left from QA pass 20

1. An image made before 2026-12-08 with a depth ControlNet and a photo of another shape
   than the run (black bars), run again with `--from-image` and no other flag.
   Expected: the same file as then, with its bars. Not run in passes 20 and 21: the
   reports of passes 17 and 18 keep only square depth images, so such an image has to
   be found or made with an older exe. (The rule is in the domain tests.)

## Written after QA pass 23 (Windows)

Built on Linux and seen in no window; not in a Windows exe yet.

1. Import dialog, any model file (a re-import will do), Import.
   Expected: the line above the bar reads `Analyzing file…`, then `Reading the model
   file… n %` with n going up to 100 (about 5 s for an SD 1.5 file, 17 s for an SDXL
   one), then the names of the phases as before (`Setting up Python`, `Exporting
   ONNX`, …). (In pass 23 it read `Analyzing file` for the whole reading.)

## ONNX Runtime 1.32.0 on CUDA 13 (Windows)

The Windows CUDA build goes from ONNX Runtime 1.24.4 to 1.32.0 and from CUDA 12 to
CUDA 13 (the `gpu_cuda13` package; the LLM library still 0.12.0, built for CUDA 12). The
computer needs the CUDA Toolkit 13 and cuDNN 9 for CUDA 13, and still the CUDA 12
runtime for the LLM. On Linux: the goldens captured again from 1.32.0, every image
differs a little from 1.24.4's (docs/90_debug/golden_harness.md, "The runtime
changed"), and the CUDA 13 build gives the same files as the CUDA 12 one. Nothing of it
seen on Windows with the card in use.

0. The card is in use: one plain headless image.
   Expected: the log has `EP: CUDA (unet=GPU, vae=GPU, text_encoders=GPU)` and
   `Session EP       : text_encoder=CUDA  unet=CUDA  vae=CUDA`, no `ERROR` line, a
   step of SD 1.5 at 512 px takes about 0.2 s. When the CUDA libraries are not found
   (seen by nobody yet; on a computer without CUDA 13, or with the CUDA 13 folders
   taken off `PATH` for one run): an `ERROR` line `CUDA EP unavailable, falling back
   to CPU (check the CUDA Toolkit and cuDNN this build needs): …`, then
   `Session EP       : CPU (the CUDA provider did not load)`, and the image still
   comes, slowly.

1. The app folder after the deploy: `onnxruntime.dll`, `onnxruntime_providers_cuda.dll`
   and `onnxruntime_providers_shared.dll` are version 1.32.0 (file properties).
   Expected: all three, and the app starts, headless and in the window.

2. The seven images of pass 21 made again with `--from-image` (A1 of passes 22 and 23).
   Expected: **not** the same files any more: each is the same picture as its source
   (composition, colours), with a mean difference of a few units on 255 (on Linux 1 to
   4 on SD 1.5, up to 13 on SDXL); none black, grey or noisy; exit code 0. Made a second
   time, each is the same file as the first time.

3. Speed and memory against the logs of pass 23, for the same seven runs: the time per
   step, the `unet loaded in` and `All models loaded in` lines, the peak of the card.
   Expected: no slower and no higher (on Linux: the same steps, the same peak, the
   models loaded faster).

4. Each thing that runs a model, once, headless: a LoRA on SD 1.5 and on SDXL, hires
   (latent and pixel), a ControlNet of each kind (edges, pose, depth) on SD 1.5 and one
   on SDXL, a prompt per region, an Edit with a mask, an extension, `--headless-detect`
   (pose and depth), `--headless-upscale`, `--headless-detail`.
   Expected: each ends with exit code 0 and a sound image; no `ERROR` and no new
   warning in the log.

5. The LLM in the window: Enhance on a short prompt, then a generation, then Enhance
   again.
   Expected: the rewrite comes as before (the LLM library is 0.12.0, built for CUDA
   12, on a 1.32.0 runtime built for CUDA 13: not tried anywhere). If the LLM bar is absent or Enhance fails, the text of
   the log.

6. No connection to Microsoft. ONNX Runtime 1.32.0 sends usage data by default on
   Linux; the app switches it off at its start (`ORT_DISABLE_TELEMETRY`). The Windows
   library has no such client in its file (docs/00_overview/build_system.md), so this
   is a check that nothing is sent, not of a known fault. While the app runs (headless
   through a generation, and in the window for two minutes with one generation), list
   the process's connections every second (`Get-NetTCPConnection -OwningProcess <pid>`).
   Expected: none at any time. Any remote address seen, with its port. (Pass 24: none
   during one SD 1.5 run on the processor; the DNS cache of that computer cannot be
   read, so that way of checking is out.)

7. An import in the window (a re-import), then an image with the model it made.
   Expected: the import ends as before and the model loads on the new runtime. (The
   import's own Python `onnxruntime` is unchanged, 1.25.1.)

8. The recovery after an out-of-memory error, as in pass 19 (SDXL, the driver's Sysmem
   Fallback off by the user's hand): the next plain run after the error.
   Expected: it runs at its normal speed.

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
