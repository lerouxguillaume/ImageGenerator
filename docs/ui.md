# UI Architecture

**On the `qt` branch this file describes a window that is not there.** It is the SFML
window of `main` (`src/ui/`, `src/views/`, `src/controllers/`, removed from this branch):
kept to read what was decided for each screen while it is ported, and written again
for the Qt window as its patterns settle (`roadmap_ui.md`, step 9).

SFML UI. This file holds the patterns, the behaviours that were decided, and the traps.
Which field or rectangle a control uses is read in the code (`src/ui/widgets/`,
`src/views/`, `src/controllers/`). The version of this file that listed them is in git
at `ed768fe`, as `docs/70_ui/ui_architecture.md`.

---

# Screens

Three screens (`AppScreen`, switched in `App::run()`): `MenuView`, `ImageGeneratorView`
(generate and edit), `TrainView` (see "Train screen").

There is one `ImageGeneratorView` + `ImageGeneratorController`. It is txt2img by default;
**Edit** on a result attaches it as the input image (`generationParams.initImagePath`)
and the same screen becomes img2img. The `×` of the EDITING SOURCE card leaves Edit.

The window is resizable, opens maximized, and has a minimum of 700 × 550. Every layout
value is read from `win.getSize()` each frame; the left rail has a fixed width
(`metrics.generatorLeftPanelWidth`).

Styling comes from `Theme::instance().colors()` / `.metrics()` / `.typography()`
(`src/ui/Theme.h`) and nowhere else.

---

# Patterns

**Panels** (`MenuBar`, `SettingsPanel`, `ResultPanel`, `LlmBar`, `SettingsModal`): each
owns its visual state and hit rectangles, and exposes `setRect`, `render(win, font)` and
`handleEvent(event) → bool`. A panel never calls the controller: it sets public **action
flags** (`generateRequested`, `deleteRequested`, ...), and the controller reads and clears
them after `handleEvent`. All coordination between panels is in the controller. No
callbacks, no virtual dispatch.

**Event routing** (`ImageGeneratorController::handleEvent`), first consumer wins:
resize (in `App::run`), the Escape chain, an open modal (it takes every event),
`menuBar`, `settingsPanel`, `resultPanel`, `llmBar`.

**Scrolling with a clip.** A scrolled area (the rail, the gallery, the Info column) is
drawn into a clipped `sf::View` with the scroll offset baked into every y, so the stored
hit rectangles stay in screen coordinates and hit-testing needs no offset. The
consequence: a rectangle scrolled out of sight still exists, so a click is first tested
against the visible region (`bodyRegion_` in the rail). Rows hidden in an overlay list
keep an empty rectangle, so row indices never shift.

**Reserved space.** The chip row and the compiled line keep their height when
empty, so the cards below do not move when the first text is typed.

**Text fields.** `MultiLineTextArea` for prompts and captions;
`SingleLineTextField` for one line (folders, preset
name, seed, sizes, LoRA strengths). Both edit through `TextEditBuffer` (selection,
clipboard, undo, UTF-8). The host keeps Tab / Enter / Escape and decides which field is
active. A numeric field takes a rule (`text_input::signedInteger`, `decimal`): a typed
or pasted character is kept only if the text is still acceptable with it; `setText()`
is not filtered.

**Dialogs of the system** (folder, files) run through a `DialogTask`, off the UI thread.

**Fonts.** `Theme::loadSystemFont()` tries a fixed list of system font files. A candidate
is given to SFML only when the file exists: SFML prints `Failed to load font` for every
miss.

---

# Generate screen: behaviours that were decided

## The rail (`SettingsPanel`)

- **The model list.** `models::Selection` (`src/models/ModelSelection`, headless, with
  domain tests): the list read from `ImportedModelRegistry` and the selected model. Read
  the selection through `currentModel()` (nullptr when empty) and its helpers (`currentModelType()`, `currentModelLoraCompatible()`,
  `currentModelVaeEncoderAvailable()`, `currentModelHiresCapable()`,
  `currentModelPixelHiresCapable()`). `hiresCapable` and `pixelHiresCapable` default to
  false when `model.json` has no such key; the other two default to true. A model
  without the Pixel capability has its hires mode forced to Latent.
- A list filled again (Settings saved, a new import) keeps the selection by
  `models::Entry::id`. Every change of the selection goes through `models::Selection`,
  which says whether the model's defaults (steps, CFG) apply: on a change by hand (the
  list, Try it), at the first open and when the selected model is gone; never on a
  restore (a preset, Reuse), whose own values stay. The controller acts on that answer
  in one place (`onModelChange`); nothing compares indices from one frame to the next.
  The selected model is kept across restarts (`AppConfig::lastModelId`). A registered
  model whose folder is missing is not in the list; a note names it.
- **LoRA list.** It shows the files of the selected model's family and those whose
  family could not be read. A tick on a LoRA the list no
  longer shows is kept and does not count: the run takes the shown ones, and the tick
  is there again with a model of its family, for the session. The list, the ticks and
  the strengths are `lora_catalog::Picks` (the panel's `loraPicks`); the panel keeps
  one text field per row and writes them again from the picks when
  `Picks::revision()` moved (never under the typing, which does not move it).
- **The prompt is read and written through** `positiveText()` / `promptDsl()` /
  `setPrompt()` / `setClassicPrompt()` / `setPositiveKeepingForm()`, and the focus
  through `promptFieldActive()` / `clearPromptFocus()`, never through `positiveArea` or
  `blockAreas`: the card has two forms, Classic and Blocks (six fields joined in order).
  Blocks → Classic puts the joined text in the classic
  field; Classic → Blocks gives the blocks back when the text has not changed since,
  else the whole text goes to Character (the rules are `prompt_blocks::Form`; the panel
  keeps the fields and the focus). The form is kept in `config.json`
  (`promptBlocks`); a preset or a Reuse sets the form of the prompt it loads. Enhance is
  disabled in Blocks, and an answer that arrives after the switch is not applied.
- **Token count** in the PROMPT card's header: the compiled positive prompt with the
  model's boosters; red when the end of the prompt is not read (past the third chunk).
  It assumes the model takes long prompts.
- **Seed.** Unlocked: a fresh seed each run, written back into the field. Locked: the
  field's value is used as it is. Typing or pasting a seed locks it; emptying the field
  unlocks it. The seed is resolved when the job is built (`jobbuilder::resolveSeed`).
- **Size fields** are read when they lose the focus and forgotten on Escape. In an Edit
  and on a model exported at one size the card is one line of text.
- **The job** is built by `jobbuilder::build()` from a `jobbuilder::Request`.
The controller keeps what needs the window
  or the model: the output folder check, the question about the upscaler
  (`ChoiceModal`), the tokenizer it hands over, the progress reset. The prompts are
  compiled by `build()` (`prompt::compileForRun`), which the command line's `generate`
  calls too; the thread is `jobs::Runner`'s.
- **The primary button** is pinned at the bottom of the rail and never scrolls. Its
  label follows the state (Generate, Edit Image, Inpaint, Outpaint); while a generation
  thread is alive it is disabled.
- **Wheel.** Over the rail it scrolls the rail, except over a prompt field with
  overflowing text, which scrolls its own text. Over an open list it scrolls the list.
  Scrolling the rail closes the model list and the LoRA panel.
- **Keys.** `Ctrl+Enter` starts a generation from anywhere (not while a run is alive or
  a modal is open). `Escape` closes, in order: save modal, settings, preset list, model
  list, the open words of a LoRA, LoRA panel, a size field, the seed field, a focused
  prompt or LLM field; only
  then does it go back to the menu, and never while a generation is alive. Tab goes
  round the prompt fields of the current form.
- Focus is exclusive between the rail's fields and `LlmBar::instructionArea`; the
  controller enforces it.
- Cards that had a doc of their own in the docs of before (`git show
  a282991:docs/10_pipeline/<file>`; the code and its comments are what holds now):
  REGIONS, SIZE and HIRES FIX (`image_size.md`, `upscaler.md`), CONTROLNET
  (`controlnet.md`), the mask tools, Extend and Recolour of EDITING SOURCE
  (`inpainting.md`, `recolour.md`), Sampler and Schedule (`scheduler.md`), CFG
  (`cfg_guidance.md`).

## The result side (`ResultPanel`)

- **Gallery.** A flat, newest-first list of the output folder (`gallery::scan`; same
  time: by name, descending), read again after each generation, when the output folder
  changes, and within a second of a change made by something else (not during a run).
  Thumbnails are decoded on a fixed worker pool (`gallery::WorkQueue`), never a thread
  per image; a refresh keeps the thumbnails of unchanged files
  (`gallery::carryOverThumbnails`). No lazy loading. A cache on disk since 2026-12-11
  (`gallery::ensureThumb`): a worker reads a 256 px PNG of the app's data folder and
  decodes the image in full only when that file is missing, stale or cannot be written.
- **Selection when the folder is read again** (`gallery::selectionAfterRefresh`): the
  image shown stays selected (the newest when it is gone), and nothing selected stays
  nothing: a file from outside, a change of model or a return from the menu never takes
  the view. The first read of a folder shows its newest image. A run that fails or is
  stopped with nothing written comes back on the image shown before it.
- **One gesture**: a click on a thumbnail selects; a click on the selected one, or the
  `×` on the image, unselects and does nothing else (an Edit source and its mask stay).
  Ctrl+click marks for a contact sheet. Strip or
  grid, same renderer.
- **Keys** (`gallery::moveSelection`): arrows, Home, End; the ends do not wrap. They do
  nothing during a generation, with Ctrl / Alt held, while a text field has the focus or
  a list is open.
- **Progress.** The bar's total is the steps the run does
  (`GenerationParams::totalDenoiseSteps()`): an Edit does only the steps its strength
  leaves, hires adds its own. The live preview moves the progress box to the bottom.
- **Info** shows the generation data of the shown image; **Reuse** puts it back in the
  rail. Reuse sets the seed with the lock on,
  selects the model by id without applying its defaults, replaces the LoRA ticks of the
  image's family only, clears `activePresetId`, and never enters Edit. What could not be
  restored is said in a note beside the buttons.
- **Edit** is disabled on a model without a VAE encoder, and an attached source is then
  dropped. **Delete** moves the file to the output folder's `trash` only after checking it
  is inside the output folder; no confirmation (decided), an Undo instead (2026-12-11),
  which is the last deletion of the record, not a state of the window. **Detail** and **Upscale**: `detailer.md`
  and `upscaler.md` of the docs of before (same place).
- **Error banner**: stays until the next successful generation.

## Other panels

- `MenuBar`: presets, Save, Settings, and the GPU memory meter.
- `LlmBar`: shown when a prompt enhancer is available or loading. It keeps the prompts
  as they were before an Enhance, the base of the merge.
- `SettingsModal`: four folders, and on Windows with an NVIDIA card the "Python
  packages" row. The modal only draws what `ImageGeneratorController::syncEnvRow()`
  gives it from `pyenv::switchRow()`; its buttons act at once and are no part of Save /
  Cancel (docs/import.md, "The two states").

**The lists from folders.** `catalogs::Watcher` holds the LoRAs, the upscalers, the
ControlNets and the detectors, and says each frame which of them it read again (at
most one look at the disk per second: from the share each look is a round trip). The
controller only acts on that. Decided: each list is read again for its own reason (its
folder is another one, its files changed), not because another list was; before, a
LoRA file copied in closed the upscaler menu and put the upscale factor back, and an
upscaler or a detector copied in was not seen at all. The ControlNets and the detectors
are watched by their folder's date only: a file changed inside one of their folders
is seen at Save in Settings or at the next start.

**The settings.** `settings::Store` holds `config.json` for the three controllers; each
reads through a `const AppConfig&` and cannot write around it. Decided:

- a change is written at once (not at exit: a crash would lose it), and only when it
  changes something;
- the file is read again before a change when its date or size is not what the store
  last read or wrote, so an edit by hand (the per-model defaults have no control) or by
  a second window is not undone. It is not watched: the edit is taken at the next
  change, not when it is made. The values the window compares each frame (the last
  model, the CONTROLNET card, the prompt form) are then written back as this window has
  them;
- a write that fails is said once, in the result side's banner ("Settings not saved"),
  whatever screen made the change, and the banner goes at the next write that works.
  The trap: `atomicWrite` removes an empty `config.json.tmp` folder after a failure, so
  to block a write in a check, put a file in that folder.

---

# Train screen

`TrainView` + `TrainController`, five pages under one bar (`TrainView::Mode`): the
dataset, adding from the output folder, a caption, the training, the sheet of the
epochs. What is left: `roadmap.md`, "Training a LoRA".

**Where the rules are.** The view only draws what the controller puts in it. The rules
are headless and tested in `domain_tests`; use them, do not re-derive them:

- `src/train/TrainScreen`: which folder opens (`openRefusal`), the datasets opened last
  (`withRecent`), the grid (`gridLayout`, `gridCellAt`, `gridVisible`), the counts, the
  token line, the texts of the training page;
- `src/train/TrainDataset`: every write into a dataset (`addImage`, `planIncoming` /
  `addIncoming`, `writeCaption`, `setLeftOut`). Nothing deletes an image;
- `src/train/TrainSetup`: `gatherCheckInput`, what the checks read from the computer,
  shared with `train start`;
- `src/train/EpochSheet`: the sheet;
- `src/train/TrainHistory`: the record a training writes (`run.json`), the list of the
  trainings, what removing one removes.

**Behaviours that were decided**

- Train is a screen of its own, reached from the menu; nothing of it is on the Generate
  screen, and the contact sheet's marks are not used for it.
- The trainer is the app's own loop on the import's pinned `diffusers`, not kohya's
  `sd-scripts` (its pins are not the import's): no new package, no pin change for a
  training. The light state of the Python packages stays the default; the CUDA state
  is installed by the Settings row.
- The length of a training is a number of steps the user sets (2,300 by default),
  derived from nothing; ten files evenly spaced.
- Nothing is replaced or removed without a yes. The name proposed is the first free
  one (`kael`, `kael_2`...); under a name that is taken, Start asks for a second click
  (`--replace` on the command line), and only then do the files of the training before
  and their sheet go at the start. The LoRA of the list is replaced when the run ends
  well, not before.
- A button that asks for a second click (Stop, Start under a taken name, Delete, Remove
  its files) takes the question back after a click elsewhere and by itself after 4
  seconds (decided 2026-12-10, one rule for the four; before, only Stop had the
  timer). A question left open would turn a click minutes later into the removal or
  the stop. Not made longer: QA's slow second click re-arms, which costs a try, while
  a longer time is a longer risk.
- A dataset has the list of its trainings on the training page (decided 2026-12-10).
  A training of another dataset is not shown there; those nothing says the dataset of
  are, in a group of their own, so that nothing in the LoRA folder is hidden. Removing
  asks for a second click, like Start and Stop, and there are two removals: the whole
  training with its LoRA, or its files alone (the LoRA stays usable, the row stays).
  Only files the app wrote go, by their names: a folder with anything else in it is
  left. A LoRA from elsewhere is not deletable from the app. The command line does the
  same (`train list`, `train delete`), the command being the yes.
- A training's sheet and its `Try it` use the model its record names, not the model of
  the training page, when the list has that model.
- The sheet of the epochs is the user's choice (a tick before, a button after). A sheet
  made again replaces the one before only when whole. Its proposed prompt takes the
  trigger word the LoRA's own file carries.
- A dataset is any folder but the output folder itself (a folder inside it is accepted).
  Opening writes nothing into it. The last six are kept in `config.json`
  (`trainDatasets`); the first is opened again with the screen.
- An image without a caption is greyed, has no tick box and is counted in the line above
  the grid. A tick takes an image out of the trainings (`dataset.json` only).
- Adding copies: the original is not touched, a name already taken gets `_2`, an image
  already in the dataset cannot be added again. From outside, a `.txt` of the same name
  given with an image is its caption. Files can be dropped on the dataset page (Windows
  only: an OLE drop target in `platform/FileDrop`, wanted only on that page; SFML has no
  file drop). After an add, the caption of the first image copied opens.
- The caption page writes the caption on every way out but Escape. The token count is
  the app's tokenizer's and leaves out the trigger word. The image's prompt is put in
  the field only by the `Start from the image's prompt` button.
- The training page's fields are kept until the app is closed, not saved. The model's
  original file can be named with `Choose...`; it is kept per model id
  (`trainCheckpoints`) and wins over `import_source.json`.
- **The checks run off the UI thread** (a one-worker `gallery::WorkQueue`); an answer to
  settings that changed since is dropped. Start is offered only on checks that answer
  the settings on screen and have no blocker.
- **The card is the training's.** When the page opens, on `Check again` and before a
  start, `ImageGeneratorController::giveBackModels` unloads the image model and the LLM.
  While a generation runs it does nothing: the page says so, Start is refused, and the
  checks run again by themselves once the generation has ended.
- While a training or a sheet runs the page cannot be left. Stop of a training asks for
  a second click; closing the window stops the run without a question.
- The sheet page: its rules are `src/train/EpochSheet`. What an
  image takes from the Generate screen comes through the hook `setSheetBasis`, and
  `Try it` through `setTryLora`, both set in `App`.
- Thumbnails are decoded only for the rows in view. SFML does not read WebP: such an
  image has its cell and `No preview`.

Seen on Windows in QA passes 30 to 33 with real trainings and sheets. Not seen: a window
narrower than about 900 px, an output folder of hundreds of images.
