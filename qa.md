# QA

Things that are built but that nobody has seen working yet: what to do, and what should
happen. An item is removed once it has been checked; what a check finds wrong goes to
`backlog.md`. Planned features are in `roadmap.md`.

"Window" means the app's own window, on Linux (`./build-cuda/image_generator`) or on
Windows. "Windows" means it has to be seen there.

QA pass 19 (2026-12-07, exe `7aebc69`, report `qa-report-19/report.md` on the share)
checked the fixes after pass 18 on Windows: the end of a headless run and of the app,
the backup of a broken file, the rebuilt model list, the app after an out-of-memory
error (SDXL; SD 1.5 could not be made to run out of memory). All passed and are
removed.

The first section is a prompt per region (docs/10_pipeline/regional_prompt.md), built on
2026-12-08 and seen on Linux only; the second, the small fixes written the same day,
seen in the domain tests only. Both are in the exe of branch `regional-prompt` at
`6931f6d` (27,140,405 bytes), on the share since 2026-12-08 12:12 with its
`FEATURES.md`, and in QA prompt 20 (`image-generation-qa-prompt-20.md` on the share,
with `qa-20-inputs/two_people.png` for the pose checks). The rest is what no pass can
run and what is left to the eye and to the hand.

## A prompt per region (Windows)

The texts used on Linux: prompt `forest clearing at dusk, storybook illustration`; an
elf `an elf woman with long silver hair and a green cloak`; a knight `a knight in black
armor with a red cape, short dark hair`; a wolf `a grey wolf sitting`.

Command line (`--headless-generate`):

1. SD 1.5, 768 × 512, two regions (`--region "0,0,0.5,1:<elf>" --region
   "0.5,0,1,1:<wolf>"`), and the same seed with the one prompt "<elf> on the left,
   <wolf> on the right, <prompt>".
   Expected: the run ends with exit code 0; the log has two `Region` lines and
   `Regions: 2, the main prompt alone not run: 3 UNet runs per step`; a step takes about
   1.5 times the plain one; no visible border between the halves.
2. The same on SDXL (juggernautXL, 1216 × 832), a few seeds: the panel of the comic-strip
   tests that failed.
   Expected: as in 1, and no run out of memory. To report: in how many images both
   subjects are there, each on its side (on Linux SD 1.5: 4 of 5, often near the middle).
3. SDXL with the pose ControlNet and a photo of two people, the elf and the knight, with
   regions and with the one prompt, a few seeds.
   Expected: with regions each figure keeps its own traits (no armour on the elf, no
   elf ears or long hair on the knight); a step about 1.5 times the plain one with the
   same ControlNet. On Linux: 3 of 3 on SD 1.5, one pair on SDXL.
4. Three regions (`0,0,0.3333,1`, `0.3333,0,0.6667,1`, `0.6667,0,1,1`), and two regions
   with `--region-base 0.2`.
   Expected: 4 UNet runs per step in both logs (`the main prompt alone at 0.2` in the
   second).
5. Regions with `--hires` on SD 1.5 (scale 1.5).
   Expected: both passes run with the regions (the `region 1:` / `region 2:` lines in the
   steps of pass 2 too); no border in the larger image.
6. An image of check 1 made again with `--from-image <file> --out again.png` and no other
   flag (plus `--model` if needed).
   Expected: the same file, byte for byte. `--headless-info <file>` has two `REGION`
   rows, `left half: …` and `right half: …`.
7. Bad values: `--region "0,0,0.5,1"` (no text), `--region "0.6,0,0.4,1:a"`, five
   `--region`, `--region-base 0.2` without a region, `--region-base 1`.
   Expected: each stops with a message that names the flag, before the model is loaded.
8. A run without `--region` after all of this, same prompt and seed as an image made
   with the exe of pass 19, if one is kept.
   Expected: the same image as before (on Linux the goldens match exactly).

Window:

9. The `REGIONS` card, under `PROMPT`: turn it on, click the three layouts, write two
   texts in `Left | Right`, Tab from the first to the second.
   Expected: the small picture is cut as the layout says and a part with a text is lit;
   `3 passes per step instead of 2` (4 with three columns and three texts); the header
   has a token count `N / 75 tokens with the prompt`; the cards below move down and the
   rail scrolls.
10. Generate with the card on (SD 1.5, then SDXL).
    Expected: the log has the `Region` lines; Info on the image has its `REGION` rows.
11. Turn the card off and put it on another layout, select the image, Reuse.
    Expected: the card is on again with the image's layout and texts; Generate with the
    seed locked gives the same image.
12. Reuse on an image of check 4 (three thirds: restored as `3 columns`; with
    `--region-base`: the note `Regions: the weight of the prompt alone (0.2) is not
    restored`) and on one made with `--region "0,0,0.4,1:…"`.
    Expected for the last: the card off and the note `Made with 1 region that is not a
    layout of the Regions card: not restored`.
13. Save a preset with the card on, turn the card off, apply the preset; apply a preset
    saved before this build.
    Expected: the card comes back with its layout and texts; the older preset turns it
    off and the fields keep their texts.
14. The card on with the prompt in Blocks; with an Edit source and a painted mask; with
    the CONTROLNET card on.
    Expected: each runs, with the `Region` lines in the log; nothing else on the rail
    is greyed out or reset by the card.
15. One field left empty in `Left | Right`.
    Expected: `3 passes per step instead of 2` still (the prompt alone takes the empty
    half); the log says `the main prompt alone at 0.000000 and where no region is`.
16. Detail on an image of check 3 (window button, or `--headless-detail`).
    Expected: one log line per face, `Detail: face … is in the region left half: redrawn
    with its text`; each face keeps the traits of its own figure.

## Small fixes of 2026-12-08 (Windows)

Written after pass 19, seen in the domain tests only. They need the exe built with
them.

1. With the app closed and a `config.json` that has a model, a LoRA folder and the LLM
   set (and a `config.json.bak` beside it), empty `config.json` or cut it in the middle;
   start the app.
   Expected: the app comes back on the same model, LoRA folder and LLM; the log has
   `config.json: not a valid JSON object — values taken from …config.json.bak; original
   kept as …config.json.corrupt`; after closing, `config.json` is a whole file with
   those values. (The values are those of the save before the last one: a change made
   in the last seconds of the session before may be missing.)

2. Right after check 1 (a `config.json.corrupt` is there), close the app, break
   `config.json` again in another way (other bytes), start the app. The same with
   `models/imported/registry.json` broken twice.
   Expected: `config.json.corrupt` is still the file of check 1 and the new broken file
   is `config.json.corrupt.2`; the log line names it. The same two files for the
   registry.

3. A `--headless-sequence` file of two lines whose `--model`, `--out` and `--lora` are
   Windows paths with `\` (one of them in double quotes, with a space in it).
   Expected: both runs end, the images are at the paths given; no "Filename too long".

4. Window: the `CONTROLNET` card on with an image, the strength at 1.0; move Steps to 4,
   to 8, to 9; then Steps at 4 and the strength to 0.5 and to 0.55.
   Expected: the line `Few steps: try a strength near 0.5` is under the strength slider
   at 4 and 8 steps, gone at 9, gone at 0.5, back at 0.55; the cards below move by one
   line and nothing overlaps (also with hires on, where its own line comes under it).

5. Window, with two ControlNets or more installed for each family: on an SD 1.5 model
   choose the second ControlNet of the `Type` list, go to an SDXL model and choose its
   second one, close the app. Start it (it comes back on the SDXL model), look at
   `Type`, go to the SD 1.5 model, look at `Type`. Close, start again, and do the same
   once more.
   Expected: each family is on the ControlNet chosen for it, at both starts;
   `config.json` has `idSd15` and `idSdxl` in `controlCard`. (In pass 16 the SD 1.5
   model went to its first ControlNet, which then replaced the SDXL choice.)

6. Window, Settings: click the folder button of each folder field (output, LoRA, and
   the others), with the fields as they are (`loras`, `assets/generated`), then with a
   full path typed in one, then with a folder that does not exist.
   Expected: the chooser opens on the field's folder (under the app's folder for the
   short names), selected and visible, not at the root of the tree; for the folder
   that does not exist, on the nearest folder above it that does.
7. Import dialog: Browse to a LoRA `.safetensors`.
   Expected: the Arch row says `LoRA  ·  not imported here (put it in the LoRA folder)`,
   in the grey of a note, and no `SD 1.5 · F16 (auto-detected)`; Import still refuses
   it. A model file and a ControlNet file show their row as before.
8. Edit an image, Paint mask, paint a stroke, choose a side to extend, Clear mask (the
   brush stays on).
   Expected: the fill row reads "The painted area starts from" while the stroke is
   there and "The added part starts from" after Clear mask; with no side chosen and
   the brush on, "The painted area starts from".

9. Window: on an SD 1.5 model tick two LoRAs and set a strength on one; go to an SDXL
   model; tick one SDXL LoRA; generate; go back to the SD 1.5 model; generate.
   Expected: on SDXL the button reads `LoRA (1)` and the run's log has the SDXL LoRA
   only; back on SD 1.5 the button reads `LoRA (2)`, the two ticks and the strength
   are there, and the run's log has those two only. After a Settings save (the folder
   is scanned again) every tick is gone, as before. Reuse on an SD 1.5 image made
   without a LoRA, with an SDXL LoRA ticked earlier: the SD 1.5 ticks go, the SDXL one
   is there again on an SDXL model.

10. Window: in the import dialog Browse to a file in one folder (and Cancel the
    dialog); on the Generate screen, `Choose image...` of the CONTROLNET card with no
    image on the card, pick an image in another folder; open each chooser again.
    Expected: the control image chooser opens on the output folder the first time, then
    on the folder of the card's image; the import chooser opens again on its own
    folder; neither opens on the folder the other used.

11. Start the app, wait for the menu, open the Generate screen; note how long the model
    list takes to appear. Do it twice (a first start after a reboot if possible, and a
    second one).
    To report, not a pass or fail: the log lines from `Generate screen opened` to the
    first `Slow frame:` line after it, with `Model list read in … ms` between them, for
    both starts. (Pass 17 saw "(no models …)" for 20 to 35 s; these lines are there to
    find where the time goes.)

12. Window, `HIRES FIX` on: drag the scale slider slowly from one end to the other, on
    an SD 1.5 model and on an SDXL model at 1024 × 1024 and at a typed 1536 × 1024.
    Expected: the value moves by 0.05 and reads with two decimals (`1.25×`, `1.50×`);
    it ends at `2.00×` on SD 1.5, `1.50×` on SDXL at 1024 × 1024 and `1.20×` at
    1536 × 1024; the `Second pass:` line follows (two neighbouring positions may give
    the same size). A run at 1.25 from 512 × 768 has `640 × 960` in its log.

13. A depth ControlNet with a square photo, at 768 × 512 and at 512 × 768, in the
    window (the card's button on "Photo: estimate its depth") and with
    `--control-depth`; the same seed as J3 of pass 17 if its files are kept.
    Expected: the card's preview shows the photo's depth cut to the image's shape (the
    top and bottom gone at 768 × 512, the sides at 512 × 768), no black bars; the image
    has no flat band on its sides; `--headless-info` on it has `depthCrop`. An image of
    pass 17 made with depth and bars, run again with `--from-image` and no other flag:
    the same file as then. Canny and pose with the same photo: black bars as before.

14. Window: start the app and open the Generate screen (the newest image is shown).
    Press the `×` of the image; make an image from the command line with a second
    instance, or copy a PNG into the output folder. Then select an image and do it
    again. Then, with nothing selected: change the model, and go to the menu and back.
    Expected: with nothing selected the new file comes in the grid and nothing is
    selected still (the counter reads `N images`); with an image selected it stays
    selected; the model change and the menu leave nothing selected. Generate in the
    window: the new image is selected and shown, as before. Generate and Cancel before
    the first image is written, once with an image selected and once with none:
    the image of before is shown again, and nothing in the second case.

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
