# QA

Things that are built but that nobody has seen working yet: what to do, and what should
happen. An item is removed once it has been checked; what a check finds wrong goes to
`backlog.md`. Planned features are in `roadmap.md`.

"Window" means the app's own window, on Linux (`./build-cuda/image_generator`) or on
Windows. "Windows" means it has to be seen there.

## Generation data in the PNG, Info and Reuse (2026-12-04)

docs/10_pipeline/generation_data.md, docs/70_ui/ui_architecture.md. So far the data has
only been checked through the headless run on the Linux CUDA build (SD 1.5, LoRA, hires,
batch of 2, accented prompt).

**A. Info column (window)**

1. Generate an image, select it, click **Info**.
   Expected: a column on the right of the image; the image is smaller, not hidden. The
   button is lit. The `×` on the image sits left of the column.
2. Read the column against what was set.
   Expected: the prompt and negative as typed, without the model's quality boosters; the
   model under its display name; seed, steps, CFG and size as used.
3. Generate with hires on, with a LoRA, and with Edit (one image each), and open Info.
   Expected: a HIRES row, a LORA row with the strength, a SOURCE row with the source
   file name. None of these rows on a plain image.
4. Generate a batch of 3 with a locked seed S.
   Expected: the three images show seeds S, S+1, S+2.
5. Generate with a prompt longer than the column can show.
   Expected: the prompt stops after six lines with "..."; the rows below stay visible.
6. Select an image made before 2026-12-04, or a `.jpg`.
   Expected: "No generation data in this file".
7. Look at a square, a wide and a tall image with Info open, then make the window small.
   Expected: the image stays whole next to the column; in a narrow window the column is
   drawn over the right part of the image and nothing overflows the panel.
8. Move through the gallery with Info open, then switch to the grid view and back.
   Expected: the column follows the selected image; no column in the grid view.

**B. Reuse (window)**

1. Generate an image. Change the prompt, steps, CFG and seed. Select the image, click
   **Reuse**, then Generate.
   Expected: the settings are the image's again, the seed is shown and locked, and the
   new image is the same as the first.
2. Reuse an image made with another model than the selected one.
   Expected: the model switches; steps and CFG are the image's, not that model's
   defaults.
3. Reuse an image made with a LoRA at a strength other than 1, with other LoRAs ticked
   before.
   Expected: in the LoRA panel only the image's LoRA is ticked, with its strength.
4. Reuse an image made with hires, then one made without.
   Expected: the hires card is on with the image's mode, scale and strength, then off.
5. Select a preset, then Reuse an image.
   Expected: no preset is shown as active any more.
6. Select an image without data.
   Expected: Reuse is greyed out and a click does nothing.
7. Move a LoRA file out of the LoRA folder, restart, Reuse an image made with it.
   Expected: a note right of the buttons, "LoRA not found: <name>"; the other settings
   are restored. The note goes when another image is selected.
8. Reuse an image made with Edit.
   Expected: prompt and settings restored, Edit mode not entered, a note naming the
   source image.

**C. Other tools and Windows**

1. Open a generated PNG in a tool that reads Stable Diffusion data (a "PNG info" tab, or
   an upload page of a model site).
   Expected: prompt, negative, steps, sampler, CFG, seed and size are recognised.
2. Windows: A2, B1, and one image made with a LoRA whose file name has an accent.
   Expected: as on Linux; the LoRA row shows the name, possibly with a replaced
   character, and the image is saved either way.
3. One SDXL image, Info then Reuse.
   Expected: as for SD 1.5.

## GPU memory meter (2026-12-04)

docs/00_overview/gpu_memory.md. Checked so far, on the Linux box only: the reading
against `nvidia-smi` (`./image_generator --headless-gpu-info`, CPU and CUDA builds). The
meter and the settings line have not been seen.

1. Open the generator screen and look at the top bar.
   Expected: left of the Save and Settings buttons, `GPU  x.x / 12.0 GB` and a small bar,
   green. The figures are close to those of `nvidia-smi` or the Task Manager.
2. Generate an image and watch the meter.
   Expected: it climbs while the model loads, about once per second, and the window
   stays fluid. With SDXL the bar turns orange, then red above 90 %.
3. Click Upscale on the image, then look again.
   Expected: the meter drops when the SD model is released, climbs by about 2 GB during
   the tiles, drops again at the end.
4. Make the window narrow.
   Expected: the bar disappears first, then the text; nothing is drawn over the title
   or the buttons.
5. Open Settings.
   Expected: bottom left, `GPU: NVIDIA GeForce RTX 4070 SUPER, x.x of 12.0 GB used (x.x
   GB free)`, clear of the Cancel button.
6. Read `Image_generator.log` after a generation and an upscale.
   Expected: a `GPU memory: ...` line near the start, and one `GPU memory at the start
   of the generation / of the upscale` line per run.
7. Windows: 1, 2 and `image_generator.exe --headless-gpu-info` from a terminal.
   Expected: as on Linux. If the meter says "GPU memory: not detected", the log line
   `GPU memory: not detected: ...` gives the reason.

## Upscale button (2026-12-04)

docs/10_pipeline/upscaler.md. Checked so far, headless on the Linux CUDA build only: the
upscale itself (three models, six images), the data copied into the new file, an SD 1.5
and an SDXL generation each followed by an upscale. The button, the overlay and the
gallery behaviour have not been seen. The `.onnx` files must be in `upscalers/` next to
the binary (`scripts/fetch_upscalers.sh`, then a build).

1. Select a generated image. Look at the action bar.
   Expected: after Reuse, an **Upscale** button and a small **×4** button. In a narrow
   window the buttons stay inside the bar.
2. Click **Upscale** on a 512 px image.
   Expected: the overlay says "Upscaling image...", then "Loading upscaler...", then
   "Tile n / 9" with the bar filling; a few seconds. The new image is selected, first in
   the gallery, 2048 px, same picture but sharper when zoomed. The original is still
   there, unchanged.
3. Open **Info** on the new image.
   Expected: the rows of the original, plus `UPSCALE  ×4 to 2048 × 2048, Real-ESRGAN
   x4plus` and `FROM  <original file name>`. **Reuse** puts back the original's settings.
4. Click the small button, then **Upscale**.
   Expected: the button shows ×2, and the new image is twice the size of the source.
5. Upscale a 1024 px (SDXL) image right after generating it, then Generate again.
   Expected: about 10 s for the upscale, not minutes (25 tiles). The next generation
   starts by loading the model again, then works as usual.
6. Start an upscale of a 1024 px image and click **Cancel** during the tiles.
   Expected: it stops within a second or two, no new file, the source image is selected
   again, no error banner.
7. Upscale an image without generation data (made before 2026-12-04, or a `.jpg`).
   Expected: it works; Info on the result says "No generation data in this file".
8. Rename the `upscalers` folder next to the binary, restart.
   Expected: Upscale and the small button are greyed out, a click does nothing, the bar
   says "No upscaler installed". (Rename it back afterwards.)
9. Click Generate, and during the generation look at the result panel; then during an
   upscale, look at the Generate button.
   Expected: no Upscale possible during a generation; Generate is busy during an upscale.
10. Windows: 2 and 5.
    Expected: as on Linux. To note: the time of a 1024 px upscale, and the GPU memory.

## Hires mode "Upscaler" (2026-12-04)

Built and checked headless on the Linux CUDA build with SD 1.5 only (GPU and CPU routes).
Never seen in the window, never run with SDXL or on Windows.
docs/10_pipeline/upscaler.md

1. SD 1.5 model, hires on. Expected: three buttons, Pixel / Latent / Upscaler, all inside
   the card.
2. Choose Upscaler, scale 2, generate. Expected on a 12 GB card with little else running:
   no question; the overlay shows "Hi-res upscale..." for a few seconds between the two
   passes; the image is saved.
3. Info on that image. Expected: HIRES row with "upscaler Real-ESRGAN x4plus".
4. Same seed with Pixel, compare the two images at full size (hair, fabric, skin).
5. Reuse the Upscaler image. Expected: hires on, Upscaler selected.
6. SDXL model, hires on, Upscaler, generate. Expected on 12 GB: a question, "The upscaler
   may not fit on the graphics card", with the sizes and three buttons. Nothing has
   started behind it.
7. Cancel, then Escape on a second try. Expected: back to the screen, nothing generated.
8. "Use Pixel this time". Expected: a normal Pixel hires run; the card still shows
   Upscaler selected; Info says pixel.
9. "Upscaler on the processor". Expected: the run goes through, "Hi-res upscale..." stays
   for 2 to 3 minutes, Cancel works during it; Info says upscaler.
10. Ctrl+Enter with the question open. Expected: nothing.
11. Rename the upscalers folder in `config.json` to one that does not exist, restart.
    Expected: Upscaler greyed out; an image reused from step 2 shows Pixel.
12. A model without the Pixel capability (old import). Expected: no Upscaler button, the
    "re-import for Pixel" note as before.

## Seed field (2026-12-03, QA pass 12 G6 / G8)

Built on Linux only, to see in the window.

1. Type `-5` in the seed field with the lock on, Generate.
   Expected: a random seed is used and shown, and the lock goes off.
2. Empty the seed field, then click somewhere else (the image, an empty area of the
   panel, the lock switch).
   Expected: the field shows its `auto` hint again.

## Windows only (2026-12-03)

1. Start the app from a PowerShell window (QA pass 12, H4).
   Expected: the log lines print σ, — and → correctly, and the shell's own output is
   normal after the app closes.
2. Run an import and watch the dialog.
   Expected: no "time left"; a lighter band sweeps the filled part of the bar, visible on
   the blue fill and not distracting.
3. Start the app with an unfinished re-import on the share
   (`realisticVisionV60B1_v51VAE.staging`).
   Expected: the staging folder is deleted at start, with its log line.
