# QA

Things that are built but that nobody has seen working yet: what to do, and what should
happen. An item is removed once it has been checked; what a check finds wrong goes to
`backlog.md`. Planned features are in `roadmap.md`.

"Window" means the app's own window, on Linux (`./build-cuda/image_generator`) or on
Windows. "Windows" means it has to be seen there.

## Fixes after QA pass 13 (2026-12-04)

The report is `qa-report-13/report.md` on the share (exe `500a9f8`): 50 PASS, 2 FAIL
(B2, D3). These fixes are built but not seen in the window yet.

1. Make the window as narrow as it goes (716 px) with an image selected.
   Expected: the action bar has two rows of smaller buttons (Edit, Delete, Info, then
   Reuse, Upscale, ×4), all inside the bar and all clickable; the gallery strip and the
   image sit above it. In a wide window the bar is one row, as before.
2. Open Info on images whose model or LoRA name has an underscore
   (`perfectdeliberate_v5SD15`, `goblin_v0.1a`), and move through several images.
   Expected: the underscore shows on every row. (The cause was a guess: text drawn
   between two pixels. If it still fails, note the row and the window size.)
3. Type `(castle:1.3)` in a prompt, generate, open Info, then Reuse.
   Expected: `(castle:1.3)` everywhere (column, prompt field, the `parameters` text of
   the PNG), not `1.30`. `(castle:1.25)` stays `1.25`.
4. Open Info on an image made with hires mode Upscaler, on an upscaled image and on an
   image made with Edit.
   Expected: the HIRES, UPSCALE and SOURCE values use a second line when they are long;
   the hires strength, the upscaler's full name and the source's strength can be read.
5. `image_generator --headless-upscale --in A.png --out B.png`, without `--upscaler`,
   with no model loaded.
   Expected: the log names Real-ESRGAN x4plus (`realesrgan_x4plus`), and has no "SD
   model released for the upscale" line.
6. Cancel a generation, read the log.
   Expected: `=== Pipeline cancelled after ... ===`, not "Pipeline complete".
