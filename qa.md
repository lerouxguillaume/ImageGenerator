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
