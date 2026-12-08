# QA

Things that are built but that nobody has seen working yet: what to do, and what should
happen. An item is removed once it has been checked; what a check finds wrong goes to
`backlog.md`. Planned features are in `roadmap.md`.

"Window" means the app's own window, on Linux (`./build-cuda/image_generator`) or on
Windows. "Windows" means it has to be seen there.

QA pass 20 (2026-12-08, exe `6931f6d` of branch `regional-prompt`, report
`qa-report-20/report.md` on the share) checked a prompt per region and the small fixes
of 2026-12-08 on Windows, headless and in the window. Everything passed and is removed,
but for what is below; an image without regions is the same file as in pass 19 (4 of
4). What it found wrong is in `backlog.md`, "From QA pass 20".

## Left from QA pass 20

1. An image made before 2026-12-08 with a depth ControlNet and a photo of another shape
   than the run (black bars), run again with `--from-image` and no other flag.
   Expected: the same file as then, with its bars. Not run in pass 20: the reports of
   passes 17 and 18 keep only square depth images, so such an image has to be found or
   made with an older exe. (The rule is in the domain tests.)

## Fixes after QA pass 20 (Windows)

Seen in the domain tests only. They are in the Windows exe built from branch
`regional-prompt` at `28bdcd4` (27,150,605 bytes, built on 2026-12-08, in
`build-windows/`; not on the share yet when this was written) and in QA prompt 21
(`image-generation-qa-prompt-21.md` on the share), with the old sightings of the
section after this one.

1. With the app closed and a `config.json.bak` beside it, cut `config.json` in the
   middle; start the app, change nothing, close it; start it again.
   Expected: at the first start the log has `config.json: not a valid JSON object —
   values taken from …config.json.bak; original kept as …config.json.corrupt`, and
   `config.json` is a whole file with those values while the app is still open; the
   `.bak` is unchanged; the second start has no such line and makes no new `.corrupt`
   file. (In pass 20 the file stayed broken and the line came at every start.)

2. A `--headless-sequence` file of two lines written with PowerShell's `Set-Content
   -Encoding utf8` (it starts with a byte order mark), line 1 with a `--model`
   (`qa-report-20/B1_sequence_bom.txt` is one).
   Expected: both runs end, line 1 with its own model; no `model file not found:
   models\text_encoder.onnx`.

3. Import dialog: Browse to a model file (SD 1.5, then SDXL), to a ControlNet file, to a
   LoRA file; press nothing else.
   Expected: right after the chooser closes the Arch row reads `SD 1.5  ·  F16
   (auto-detected)` (or `SDXL  ·  …`), `ControlNet  ·  SD 1.5  ·  F16   (auto-detected)`
   with a list of four steps, and for the LoRA `LoRA  ·  not imported here (put it in
   the LoRA folder)` in the grey of a note; Import still refuses the LoRA. To report:
   whether the window stops for a moment when a large SDXL file is chosen.

4. `REGIONS` card: `3 columns` with three texts (elf, wolf, knight); click `Left |
   Right`, then `Top | Bottom`, then `3 columns`. Then `Left | Right` with two texts
   on a card that never had a third, and `3 columns`.
   Expected: `Left | Right` has the elf and the knight, `Top | Bottom` the same two,
   `3 columns` the three texts as typed; in the second case the two texts come under
   `Left` and `Right` with `Middle` empty. Generate after the first click: the log's
   `Region 2` line has the knight's text.

5. Command line, bad regions: `--region "0.6,0,0.4,1:a"` and five `--region`.
   Expected: each stops before the model is loaded, with `--region: region left 0.6 to
   0.4, top 0 to 1: a: each side is at least 0.05 of the image (left before right, top
   before bottom)` and `--region: 5 regions given, 4 at most`.

6. `--headless-info` and the Info column on images of pass 20 (`qa20_A4_three.png`,
   `qa20_A4_base02.png` in the output folder) and on a new image made with a depth
   ControlNet from a photo.
   Expected: three `REGION` rows `left third: …`, `middle third: …`, `right third: …`;
   for the second image `left half: …`, `right half: …` and a third row `everywhere:
   the prompt alone at 0.2`; the `CONTROL` row of the depth image ends with `, cut to
   the image's shape`, and that of a canny image does not.

7. Window, the SIZE card: on an SDXL model type 1536 × 1024, choose an SD 1.5 model,
   then the SDXL model again. On an SD 1.5 model type 640 × 384, choose an SDXL model.
   On an SD 1.5 model type 640 × 640 and choose another SD 1.5 model.
   Expected: 768 × 512 (`Landscape`) on SD 1.5, then 1216 × 832 (`Landscape`) back on
   SDXL; 1280 × 768 `Custom` on SDXL; 640 × 640 kept between two SD 1.5 models. A
   named size follows its name as before (Portrait to Portrait).

8. Import dialog: Browse to a file in a folder, close the dialog and the app; start the
   app, use the control image chooser on another folder or not at all, then Browse in
   the import dialog.
   Expected: the import chooser opens on the folder of the file chosen in the session
   before; `config.json` has `importDir` with that folder. (In pass 20 it opened on
   the last folder of the control image chooser.)

9. A depth map (a grey image, not a photo) of another shape than the run, given as it
   is to a depth ControlNet: a square one at 768 × 512 and at 512 × 768, in the window
   (the card's button on "Already a control image") and with `--control-image` alone.
   The same image with a canny ControlNet.
   Expected: with the depth ControlNet the preview and the run use the map cut to the
   run's shape, no black bars and no flat band in the image; `--headless-info` ends
   the `CONTROL` row with `, cut to the image's shape`. With canny: bars as before.

10. Window: the labels of the buttons of the rail (`Other image...`, the samplers, the
    layouts of the REGIONS card) while the rail is dragged slowly by its scrollbar.
    Expected: no label changes height or loses a line of pixels from one position to
    the next. (On Linux a label had 9 rows of pixels or 10 by position; they are now
    drawn on whole pixels.) To report: whether the `Edge detail` label of pass 20
    (`shots\F1_steps9.png`) is seen cut again.

## Old sightings to see again (Windows)

Each was seen once in an earlier pass and is an item of `backlog.md`. To report for
each: seen again or not, on how many tries. An item not seen again leaves the backlog.

1. The Lightning LoRA with a painted mask (2026-12-05, flat grey in the painted area):
   `juggernautXL_ragnarokBy` with `sdxl_lightning_4step_lora`, Euler, SGM uniform, 4
   steps, CFG 1, an Edit of a 1024 × 1024 image with a painted mask, strength 0.9, the
   default fill and the default soft edge; three seeds, headless (`--mask`) or in the
   window. The same with `--mask-feather 32`.
   To report: flat grey or a drawn area, for each. (With 32 px one run was clean on
   Linux on 2026-12-06.)
2. Hires with an SDXL ControlNet (pass 14, J10: the subject see-through, green and red
   lines along the edges): `control_sdxl_canny_mid` with a photo of a cat, hires to
   1152 px, once with the prompt of then, `a lighthouse on a cliff at sunset, photo`,
   and once with a prompt that agrees with the photo (`a cat, photo`); the same two
   without hires, same seeds.
   To report: whether the see-through subject and the coloured lines come with hires
   only, and with the prompt that disagrees only.
3. A LoRA with a long prompt on SD 1.5 (pass 14, H6: the goblin of the goblin LoRA not
   visible with an 83-token prompt, visible with a 12-token one): the same LoRA and
   strength with a short prompt, with a prompt of about 80 tokens that names the
   subject first, and with one that names it last; three seeds each.
   To report: in how many images the LoRA's subject shows, for each prompt.
4. The first steps after the ControlNet is turned on again (pass 18, E1 run 5: six
   steps at about 830 ms against 450): in one session, a run with the CONTROLNET card
   on, the card off, an Edit and an inpaint of a 1024 px image, the card on again and
   a run; three times.
   To report: the step times of the first ten steps of the last run, each time.
5. The Generate screen right after a start (pass 17: "(no models …)" for 20 to 35 s;
   pass 20: about 1 s, twice): the first start after a reboot of the computer, and one
   with the LLM turned on in Settings and one with it off.
   To report: the time until the model list shows, and the log from `Generate screen
   opened` to the first `Slow frame:` line, if there is one.

## Not reachable

1. "Browse" of the import dialog during a generation cannot be reached (the way back to
   the menu is closed during a run): nothing to check, kept here so it is not asked
   again.

## To judge by eye (the passes made the images)

These are questions of taste, not checks.

1. `qa-report-16/img/sheet_B6.jpg`: whether the noise fill puts a new subject in an
   empty area well enough (wishlist no. 16). Pass 16 found a visible grain at 0.75 and
   the subject cut by the mask's straight edges at 0.95 (`backlog.md`).
2. `qa-report-16/img/F_app_sheet.png`: whether Recolour replaces the three inpainting
   tries of the wishlist (no. 18). Pass 16 found the folds and the light kept, the
   colour lighter than typed.
3. `qa-report-17/img/`: the extensions (`B1_sbs.png`, `E1_sbs_lr.png`, `E1_sbs_tb.png`)
   and the painted masks (`A3_edge_zoom.png`, `B4_join_zoom.png`, `E3_zoom.png`) with
   the graded soft edge: whether the extensions are good enough as they are, and how
   bad the painted masks look (`backlog.md`, "The graded soft edge", has a decision
   waiting).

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
4. Type a width in the SIZE card and press Enter, by hand.
   Expected: the value is taken at Enter. (In pass 20 the first try, select, type 1536,
   Enter, left 1024 and the value was taken once the field lost the focus; the QA
   tool's keys may be the cause.)
