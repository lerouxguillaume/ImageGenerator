# Contact sheet

Several images side by side in one, to compare them: the versions of a batch, or any
images picked in the gallery. CPU only, no model. Built on 2026-12-06 (wishlist no. 11,
`roadmap.md`).

## The rules (`src/sheet/SheetLayout.{hpp,cpp}`, domain-tested)

- **Grid** (`layout`): as square as it can be, wider than tall when it cannot: 2 images
  = 2 x 1, 3 and 4 = 2 x 2, 5 and 6 = 3 x 2. Each cell is a square of `cell` pixels (512
  by default, 64 to 2048) for the image and a strip under it for its label; a gap of
  `cell / 32` pixels separates the cells and frames the sheet.
- **An image in its cell** (`fit`): whole, its ratio kept, centred, enlarged or reduced
  to touch two sides. Images of different sizes are compared at one size.
- **Label** (`label`): the file name without its extension, then `seed N` when the file
  carries its generation data.
- **Names**: the sheet of a batch is `<stem>_sheet.png` next to its images
  (`batchSheetPath`: `img_<t>_1.png` ... give `img_<t>_sheet.png`); a sheet made from
  marked images is `sheet_<t>.png` (`sheetFileName`).
- 2 to 64 images.

## The drawing (`src/sheet/ContactSheet.{hpp,cpp}`)

`sheet::writeSheet(paths, outputPath, cell)` reads the files, in the order given, and
writes one PNG: a dark ground, each image in its cell, its label under it in light
grey. A label too long for its cell loses the beginning of the name
(`...638166_2  seed 42`): the end of a name is what tells the images of a batch apart.
The font is OpenCV's own, ASCII only: any other character is drawn as `?`. The sheet
carries no generation data. An image that cannot be read is an error, and no sheet is
written.

## Where it is made

- **A batch** (`GenerationParams::contactSheet`): at the end of `runPipeline`, when the
  run saved two images or more and was not cancelled. A sheet that cannot be written is
  logged and the run still succeeds. An image skipped by the run is not on the sheet.
- **Marked images** (`GenerationService::runSheet`, `SheetJob`): a job like an upscale,
  so that the window does not wait while the files are read.

## The window

- **SAMPLING card**: with Images above 1, a switch row under the slider, **Contact
  sheet: the images side by side** (`btnContactSheet_`). Kept for the session, not
  saved in presets. At the end of such a batch the sheet is the image selected (since
  2026-12-06; the last image of the batch when no sheet was made).
- **Gallery** (`ResultPanel`): Ctrl+click on a thumbnail marks it (blue frame, and its
  place in the sheet as a number), or takes its mark away; the selection does not
  change. Strip and grid alike. With something marked the header shows **Sheet (N)**
  (`btnSheet_`, greyed with one mark: a sheet needs two); in the grid, with nothing
  marked, a line says how to mark. The images go on the sheet in the order they were
  marked (`markedPaths`).
- **Sheet** starts the job (`ImageGeneratorController::launchSheet`): the progress box
  says "Making the contact sheet...", the new sheet is selected, and the marks are
  cleared. A sheet that failed keeps its marks. A mark goes with its file: deleting
  the image drops it (`refreshGallery`).
- A sheet is a file of the output folder like the others: it is listed in the gallery,
  Info says "No generation data in this file", and it can be marked for another sheet.

## Headless

    ./image_generator --headless-sheet --in a.png b.png c.png --out sheet.png [--cell 512]

`--in` (or `--input`) takes every file up to the next flag. `--contact-sheet` on a
`--headless-generate` with `--images` above 1 writes `<out>_sheet.png` as well.

## Seen

On Linux (CUDA build, 2026-12-06): a headless sheet of 5 images of different sizes; in
the window under the nested display, three images marked and made into a sheet, and a
batch of 3 on SD 1.5 with the switch on (the three images and their sheet, each label
with its seed). Not seen on Windows.
