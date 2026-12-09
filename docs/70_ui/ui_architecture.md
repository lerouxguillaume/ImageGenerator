# UI Architecture

SFML-based retained UI system with a component panel architecture.

The UI styling lives entirely in the centralized theme layer `src/ui/Theme.h`,
accessed via `Theme::instance().colors()` / `.metrics()` / `.typography()`:
- `UiColors` — semantic colors for backgrounds, panels, accents, status states, and overlays
- `UiMetrics` — spacing tokens, control heights, layout widths, and shared sizing
- `UiTypography` — shared text scale for titles, section labels, body copy, and helper text

There is no longer a `constants.hpp` compatibility layer — it has been removed and all code reads Theme directly.

---

# Screen model

The application has three top-level screens (`AppScreen`, switched in `App::run()`):

- `MenuView` — launcher with `Generate Images`, `Import Model` and `Train a LoRA`
- `ImageGeneratorView` — the single generate/edit workspace
- `TrainView` — the Train screen: the dataset of a LoRA training, its images and captions, the training itself (see "Train screen")

There is one `ImageGeneratorView` + `ImageGeneratorController`. It is **txt2img by default**; attaching an optional input image (via the **Edit** button on a result) turns the same screen into **img2img** — a strength slider and an "Editing: `<file>`" banner appear, and the primary button relabels to **Edit Image**. Clearing the input image (the `×` on the banner) returns to plain generation.

The current visual language is a dark desktop-tool style with framed surfaces, centralized spacing/typography tokens, and cooler accent colors for active and primary actions.

---

# Window

The window is **resizable** (`sf::Style::Close | sf::Style::Resize`).

- **Opens maximized** — `App` constructor calls `maximizeWindow(win)` (native `ShowWindow(SW_MAXIMIZE)` on Windows; sizes to `getDesktopMode()` elsewhere). The title bar and window controls are kept (this is *not* `sf::Style::Fullscreen`).
- Default size: 1280 × 800 — this is the **restore** size when the user un-maximizes
- Minimum enforced size: **700 × 550** (smaller resize attempts are snapped back)
- On `sf::Event::Resized`: the SFML view is updated so coordinates map directly to pixels
- `SettingsPanel` stays at fixed width (`metrics.generatorLeftPanelWidth = 460`); `ResultPanel` takes remaining width
- All layout values read from `win.getSize()` dynamically every frame — no hard-coded window dimensions in panel code

---

# Layout (default 1280 × 800, scales with window)

## Generate / edit screen

```
┌─────────────────────────────────────────────────────────────┐  y=0
│  MenuBar                                                    │  h=40
├──────────────────────────┬──────────────────────────────────┤  y=40
│  SettingsPanel (cards)   │  ResultPanel                     │
│  (460px wide, fixed)     │  (win.width − 460, grows)        │
│                          │                                  │
│  MODEL & LORA            │  preview image [×deselect]       │
│  PROMPT (pos/chips/neg)* │   (native size, downscaled)      │
│  REGIONS                 │                                  │
│  (EDITING SOURCE)**      │  caption: file · WxH · N of M    │
│  SAMPLING (steps/cfg/im) │  progress bar / cancel           │
│  HIRES FIX               │  error banner                    │
│  SEED                    │  gallery strip / grid            │
│  [ Generate / Edit ]     │  action bar [Edit] [Delete]      │
├──────────────────────────┴──────────────────────────────────┤  y varies
│  LlmBar collapsed (visible when LLM available or loading)   │  h=44
│  LlmBar expanded (instruction area below toggle row)        │  h=124
└─────────────────────────────────────────────────────────────┘
```

*compiled preview visible only when SD1.5 model is selected
**the `EDITING SOURCE` card (strength presets/slider) appears only when an input image is attached; the rail's primary button then reads **Edit Image**

Layout metrics (`Theme::metrics()` / `UiMetrics`):
- `menuBarHeight = 40` — top bar height
- `generatorLeftPanelWidth = 460` — SettingsPanel width (fixed)
- `llmBarHeight = 44` — bottom bar height (collapsed)
- `llmExpandedExtraHeight = 80` — extra height added when LLM bar is expanded

Body height is computed dynamically in `ImageGeneratorView::render` from `win.getSize()`:
- No LLM bar: `winH - menuBarHeight`
- LLM bar collapsed: `winH - menuBarHeight - llmBarHeight`
- LLM bar expanded: `winH - menuBarHeight - llmBarHeight - llmExpandedExtraHeight`

The LLM bar is shown whenever a prompt enhancer is available or loading, regardless of whether an input image is attached.

---

# Panel classes

Each panel (`src/ui/widgets/`):
- Owns its visual state (hit rects, show/hide flags, text fields, atomics)
- Exposes `setRect(FloatRect)`, `render(win, font)`, `handleEvent(event) → bool`
- Exposes **action flags** (`bool`/`std::string`) the controller checks after `handleEvent`
- Does **not** call into the controller; all cross-panel coordination is in the controller

## `MenuBar`

State: preset dropdown, save-as modal  
Action flags: `backRequested`, `settingsRequested`, `saveConfirmed`, `selectedPresetId`  
`setPresets(presets, activeId)` — called by controller after preset list changes  
`showPresetControls` is always enabled on this screen.  
Save modal and overlay dim use `win.getSize()` for centering.
The menu bar now renders as a themed header surface rather than a flat strip.
GPU memory meter (`gpuMemory`, set each frame by the controller): `GPU  3.2 / 12.0 GB` and a thin bar, left of the Save / Settings buttons; green, orange from 75 % used, red from 90 %; dropped when the window is too narrow to keep clear of the title. Read-only. Details: docs/00_overview/gpu_memory.md.

## `SettingsPanel`

**The model list.** `SettingsPanel` holds a single `std::vector<ModelEntry> models` (id, displayName, path, `ModelType`, `ModelCapabilities`), populated by the controller from `ImportedModelRegistry` in one loop. Access the selection via `currentModel()` (nullptr when empty); the derived helpers `currentModelVaeEncoderAvailable()` / `currentModelLoraCompatible()` / `currentModelHiresCapable()` / `currentModelPixelHiresCapable()` / `currentModelType()` are one bounds check + field access over it (`hiresCapable` and `pixelHiresCapable` both default false when the model.json key is absent, unlike the other two capability flags; `pixelHiresCapable` = dynamic-shape VAE encoder → the Pixel hires upscale mode is offered, else the mode is forced to Latent). The LoRA button is hidden and the strength slider is replaced with a note when the selected model lacks the capability `ImportedModel` carries `ModelCapabilities` (`vaeEncoderAvailable`, `loraCompatible`) populated from `model.json` at registry load time; defaults to `true` for models without a capabilities block


State: `positiveArea`, `negativeArea`, `blocksMode` + `blockAreas` (prompt in blocks), `generationParams`, model selection, LoRA list, seed (+ `seedLocked`), body scroll offset, slider drag  
DSL display state (set by controller each frame): `currentDsl`, `compiledPreview`  
All params always visible (no Advanced toggle)  
Renders as a stack of **framed cards** inside the left rail, each with an uppercase micro-label header: `MODEL & LORA`, `PROMPT`, `REGIONS` (a prompt per part of the image: a switch, three layouts, one field per part; docs/10_pipeline/regional_prompt.md, "The window"), (`EDITING SOURCE`), `SIZE`, `SAMPLING`, `HIRES FIX`, `CONTROLNET` (docs/10_pipeline/controlnet.md, "The window"), `SEED`. `render()` uses a local `drawCard(top,h,title)` helper (draws the framed box + header, returns the content-start y) and a `drawSwitch(box,on,enabled)` helper. Card heights are computed per-frame from their content (chip rows, hires on/off, img2img on/off) so a card's box exactly wraps its controls.
- Model card: **full-width** dropdown styled as an input with an inline `SDXL`/`SD1.5` badge; LoRA button below (or a "No LoRA for this model" note). The LoRA list shows the files of the selected model's family and those whose family could not be read (`loraFamilies`, `loraShown()`; the controller gets both from `lora_catalog::scan()` when the folder is scanned: the headless `src/lora/LoraCatalog.{hpp,cpp}` reads each file's header with `SafetensorsInspector`, and leaves out a file the header shows to be a checkpoint, a VAE or a ControlNet and any file over 2 GB, with one `LoRA folder: <file> is not listed (<reason>)` log line each; docs/30_lora/lora_overview.md, "Which files the list offers"); a tick on a LoRA the list no longer shows is kept and does not count: the run takes the shown ones (`jobbuilder::tickedLoras` with `lorasShown()`), the button counts them (`tickedLoraCount()`), and the tick is there again with a model of its family, for the session (a scan of the LoRA folder, made again when its files change, keeps the tick and strength of each file still there: docs/30_lora/lora_overview.md; Reuse replaces the ticks of the image's family only)
- A registered model whose folder is missing is not in the dropdown; a muted note right of the LoRA button names it (`unavailableModels`, set by the controller from `ImportedModelRegistry::missing()`).
- **The selected model is kept across restarts.** The controller writes its stable id to `config.json` (`AppConfig::lastModelId`) whenever the selection changes (dropdown or preset), and the first population of the list selects that id when it is still registered, else the first (newest) model. The model defaults are applied as on any first open.
- Size card (`SIZE`, docs/10_pipeline/image_size.md): five buttons for the named sizes (`1:1`, `2:3`, `3:2`, `9:16`, `16:9`) and two numeric fields, width × height (`sizeWField` / `sizeHField`, `sizeFieldActive`), read by `commitSizeFields()` when they lose the focus (Enter, Tab after the height, a click elsewhere, Generate) and forgotten on Escape (`cancelSizeFields()`). One line of text in its place in Edit (the source's size) and on a model exported at a fixed size. `runSize()` is the size a run started now would have
- Sampling card, first two rows: `Sampler` (DPM++ 2M | Euler | Euler a | LCM) and `Schedule` (Karras | Normal | SGM uniform), segmented buttons with the one in use lit (`btnSampler_`, `btnSchedule_` → `generationParams.sampler` / `.schedule`; docs/10_pipeline/scheduler.md)
- Sampling card, sliders: `Steps` / `CFG scale` / `Images` on one unified slider style (uppercase label left, mono value right, teal track/thumb). Every slider of the rail takes the value under the pointer on the press and follows the drag (`applyDraggedSlider`). `CFG scale` moves by 0.5, by 0.1 below 3, and reads `1.0, no negative prompt` at 1 (docs/10_pipeline/cfg_guidance.md)
- Hires card: an on/off **toggle switch** (`drawSwitch`, reusing `btnHiresToggle_` as the hit rect) that reveals the scale/strength sliders + Pixel/Latent/Upscaler segmented control only when enabled (Upscaler: greyed out without an installed upscaler, not drawn on a model without the Pixel capability; docs/10_pipeline/upscaler.md). A hires run in Upscaler mode may first show a question (`ChoiceModal`, `ImageGeneratorView::choiceModal`: title, message, two to four buttons, drawn over everything; while open the controller gives it every event, Escape closes it without an answer; each button carries the asker's own `answer` value, read back with `answer()`, so the handling does not depend on the order of the buttons)
- Seed card: a single-line numeric field (`seedField_`) plus a **lock toggle row** (`drawSwitch`, hit rect `btnSeedLock_` → `seedLocked`). **Unlocked** (default): the controller draws a fresh random seed each run and writes it back into `seedField`, so the field always shows the seed just used. **Locked**: the field value is reused verbatim every run (reproducible); locking an empty field captures the next random draw. **Typing or pasting a seed locks it automatically** (a hand-entered seed is one the user wants used); clearing the field unlocks it again. The seed is resolved when the job is built (`jobbuilder::resolveSeed`, called from `launchGeneration`, not deep in the pipeline), which also makes multi-image runs deterministic from the shown seed.
- **The job is built by a headless function.** `launchGeneration` gathers a `jobbuilder::Request` from the two panels and the config, and `jobbuilder::build()` (`src/controllers/GenerationJobBuilder.{hpp,cpp}`, in the `domain` library, covered by `domain_tests`) applies the rules of that boundary: the seed, the size asked for (none for an Edit or a model with one size), the mask only with an Edit source, no LoRA on a model that cannot take them, no hires pass on an Edit (the image has the size of its source; the EDITING SOURCE card says "Hires fix is not applied to an Edit" while the switch is on), and the hires mode the model can run (Pixel / Upscaler → Latent without a dynamic VAE encoder, Upscaler → Pixel without an upscaler). The controller keeps what needs the window or the model: the output folder check, the question about the upscaler, the compiled prompts, the progress reset and the thread.
- The **Generate / Edit Image** primary button is pinned full-width to the **bottom of this rail** and stays visible regardless of scroll (`btnGenerate_` → `generateRequested`, launched by the controller). Its label is derived locally from `generationParams.initImagePath` (empty → `Generate`, else `Edit Image`). It is *not* in the ResultPanel. While a generation thread is alive the controller sets `generateBusy` (+ `generateCancelling` after a cancel) and the button is drawn disabled as `Generating...` / `Cancelling...`; clicks are ignored (see `docs/10_pipeline/cancellation.md`).
- **The rail body scrolls beneath the pinned button.** Every card above the button is drawn into a clipped `sf::View` (viewport = the rail minus the button strip) with `-scrollY_` baked into every y, so the stored hit rects stay in screen coordinates and hit-testing needs no offset — the same clip-scroll pattern ResultPanel's gallery uses. `scrollMax_` is measured each frame from the content bottom; a thin scrollbar is drawn on the rail's right edge (`bodyRegion_`) when content overflows, and it is **draggable**: the whole gutter right of the cards (`scrollTrackHit_`, one `pad` wide, so it never overlaps a card) grabs the thumb — a press on the thumb drags it from where it was grabbed, a press elsewhere in the gutter centres the thumb under the cursor first. The drag follows `MouseMoved` even outside the rail and ends on mouse release (`draggingScrollbar_`, `dragScrollbarTo()`); like the wheel, it closes the dropdown / LoRA panel. The mouse wheel scrolls the rail anywhere over it (including the pinned button strip), except over a prompt field that has overflowing text (`MultiLineTextArea::canScroll()`), which captures the wheel to scroll its own text. Scrolling closes the model dropdown / LoRA panel (they are anchored to scrolled cards). **Hit-testing is clipped to `bodyRegion_`**: hit rects are screen-space and keep existing for cards scrolled under the button strip, so `handleClick` rejects any body click outside `bodyRegion_` (only the Generate button and the open overlays are tested before that gate). When content fits, `scrollMax_` is 0 and the rail behaves as a fixed panel.
- Overlays: a click outside the open LoRA panel closes it (and falls through); a click on its padding is swallowed. A click **outside the rail** (image viewer, gallery) also closes the dropdown / LoRA panel and is not consumed.
- **Overlay lists scroll.** The model dropdown and the LoRA panel show only the rows that fit above the window bottom (at least 3) and scroll one row per wheel notch (`modelListScroll_` / `loraListScroll_` = first row shown, clamped in `render()`); a thin thumb is drawn when rows are hidden. Hidden rows keep an empty hit rect, so row indices never shift. The wheel over an open overlay is consumed there and does not scroll the rail. The dropdown opens with the current model in view.
- **Hires fix card** (`HIRES FIX`): under the scale slider, the size of the second pass and, where it was measured slow on the card, a warning (`gpuTotalMb`, set by the controller from the GPU memory reading; `imagesize::hiresPassSize` / `hiresPassSlow`, docs/10_pipeline/image_size.md). Not drawn in an Edit.
- **Keyboard:** `Ctrl+Enter` starts a generation from anywhere on the screen (ignored while a run is alive or a modal is open). `Escape` closes, in order: save modal, settings, preset dropdown, model dropdown, LoRA panel, a size field, seed field, a focused prompt / LLM instruction field. Only then does it go back to the menu, and never while a generation thread is alive (the Back button still does).
- Seed field and LoRA-strength fields: `SingleLineTextField`s with a numeric rule (see below), so they edit like the other fields (selection, Ctrl+A / C / X / V, undo, mouse). Any edit that changes the seed locks it, an edit that empties it unlocks it. A strength is re-read on every edit; an empty field or a lone `.` counts as 0. `Escape` closes the dropdown / LoRA panel / a focused seed field before it navigates back to the menu. Long model names, LoRA names and error messages are ellipsized with `Helpers::fitText()` rather than overflowing their boxes.
- A model-list repopulation (Settings save, new import) **keeps the current selection by `ModelEntry::id`**; model defaults are only re-applied when the selection genuinely changes.
Tab moves the focus to the next prompt field of the current form and from the last back to the first (Shift+Tab: the previous one): positive → negative in Classic, the six blocks → negative in Blocks, then the fields of the `REGIONS` card when it is on (`promptAreas()`; `regionAreas`, with `regionCard()` / `setRegionCard()` / `setRegionsOn()` / `setRegionLayout()` to read and set the card).  
`positiveArea` shows 4 visible lines (fieldH=86); `negativeArea` shows 3 visible lines (fieldH=68).  
Focus is mutually exclusive with `LlmBar::instructionArea` — controller enforces this after each handleEvent.

**Always shown**:
- positive prompt field (Classic) or the six block fields (Blocks)
- token chip visualisation (Classic only)
- negative prompt field
- compiled preview (SD1.5 only)

### PROMPT card: Classic / Blocks, token count (2026-12-04)

The card header has, after the title, the token count of the compiled positive prompt with the model's boosters (`promptTokens`, set by the controller when the text or the model changes): `62 / 75 tokens` while it fits in one chunk, `112 tokens, 2 chunks` when it is cut into chunks (`promptChunks`), and in red `260 tokens: the end of the prompt is not read` past the third chunk (`promptDropped` > 0; the number of lost tokens is in the log only, since chunks end at commas and it is not the count minus 225; docs/10_pipeline/pipeline_orchestration.md). The count assumes the model takes long prompts, which the card cannot know before the model is loaded; a model that does not is named in the log. Nothing is drawn when the tokenizer files could not be read. On the right, two buttons, **Classic** and **Blocks** (`btnPromptClassic_` / `btnPromptBlocks_`), the current one lit.

- **Classic** (default): the card as before.
- **Blocks** (`blocksMode`): six two-line fields `blockAreas` (Character, Outfit, Pose, Scene, Lighting, Style; docs/85_prompt/prompt_dsl.md) in place of the Positive field and the chip row, then the compiled line (SD 1.5) and Negative. The prompt is the fields joined in that order.
- **Switching** (`setBlocksMode`): Blocks → Classic puts the joined text in the classic field. Classic → Blocks gives the blocks back when that text has not changed since; otherwise the whole text goes to Character.
- The form is kept in `config.json` (`promptBlocks`, written by the controller when it changes). A preset or a Reuse sets the form of the prompt it loads.
- **Code reads and writes the prompt through `positiveText()` / `promptDsl()` / `setPrompt()` / `setClassicPrompt()` / `setPositiveKeepingForm()`, and the focus through `promptFieldActive()` / `clearPromptFocus()`** — not through `positiveArea` or `blockAreas`. The fields of the other form are given an empty rect at each render, so they take no click and no wheel. The model's default prompt, seeded at first open, goes to Character when the card is in Blocks.
- **Enhance** is drawn disabled in Blocks, with "Enhance works on a Classic prompt" (`LlmBar::promptInBlocks`). An answer that arrives after the card was put in Blocks is not applied (a log line says so).

**Img2img controls** — an `EDITING SOURCE` card (shown only when `generationParams.initImagePath` is set):
- The card header shows the source `<file>` name + a `×` button (`btnClearInit_`) — clicking `×` sets `initImagePath = ""`, returning to txt2img
- Strength presets: `[Subtle]`, `[Medium]`, `[Strong]` map to coarse strength defaults before fine-tuning
- Strength slider: range 0.05–1.0 in 0.05 steps; stored in `generationParams.strength`
- The normal positive/negative prompt drives the edit — there is no separate edit-instruction field
- Mask tools for inpainting, under the strength slider: `[Paint mask]` (`maskToolOn`), `[Clear mask]`, and with the brush on a Brush slider (`maskBrush`) and a line of help, then what the area starts from (four buttons, and a hex field for a colour: `fillColourField`, `colourFieldActive`, handled like the size fields) and a Soft edge slider (`maskFeather`), then, on a model that takes other sizes, an "Extend the image" row (four side buttons `btnExtend_`, with a side on a slider `extendAmount` and the size before and after: outpainting, the sides are `generationParams.extend`), then with something painted a Recolour row (a hex field and a button: docs/10_pipeline/recolour.md); the primary button reads **Outpaint** when a side is to be extended (`extendOn()`), else **Inpaint** when a mask is painted (`maskPainted`, set by the controller). The mask itself is painted and drawn in `ResultPanel` (`maskCanvas`, `maskShown`, `maskMode`). Details: docs/10_pipeline/inpainting.md
- If the selected model has no VAE encoder, a "img2img not supported by this model" note replaces the strength controls

### Token chip row (Phase 8)

Rendered between positive area and negative label. Read-only — visualises the parsed DSL:
- Subject chip: gold border + gold text; weight suffix shown when non-default
- Positive token chips: neutral border; blue if `weight > 1`, muted if `weight < 1`
- Weight shown as `label 2.0×` when non-default
- Wraps to a second row (max 2 rows)
- One row is always reserved, chips or not, so the Negative field and the cards below do not move when the first text is typed; only a wrap to the second row shifts them

### Compiled preview strip (Phase 6)

Single muted line `→ <compiled string>` rendered directly under the positive area (above the chips).
Visible **only when SD1.5 is selected** — hidden for SDXL since output matches input. Its 18 px are reserved whenever an SD 1.5 model is selected, also while the line is empty, for the same reason as the chip row.
Shows the full compiled positive including any quality boosters injected from `ModelDefaults.qualityBoosters`.

## `ResultPanel`

State: `resultTexture`, `generating`, progress atomics (`generationStep`, `generationStage`, `generationImageNum`, `generationTotalImages`, `cancelToken`, …)  
The generating overlay reads `generationStage` (a `atomic<GenerationStage>`) to show a typed label — e.g. "Loading model...", "Encoding prompt...", "Encoding image..." (img2img), "Step N / M" during denoising, "Decoding image...". The step counter drives the progress bar fill only during `Denoising`; all other stages leave the bar at its current fill. The bar's total is the steps the run does (`GenerationParams::totalDenoiseSteps()`): an Edit or an inpainting run does only the steps its strength leaves (`baseSteps()`), hires adds its own.  
Live preview (docs/10_pipeline/live_preview.md): during the steps the generating view draws the last frame of `generationPreview` (a `preview::Slot` written by the generation thread) fitted in the panel, and the progress box moves from the centre to the bottom of the panel so that it does not cover it. No frame (model loading, an upscale): the box stays in the centre.  
Action flags: `generateRequested`, `improveRequested`, `deleteRequested`, `cancelToken`  
Path fields: `lastImagePath` (base output path, set at generation start), `displayedImagePath` (path of the image currently shown).

**Gallery** (`gallery: vector<GalleryItem>`, `selectedIndex: int`):  
- Populated by `ImageGeneratorController::refreshGallery()` on first open, after each generation, when the output dir changes in settings, and within a second of a file being added to or removed from the output folder by something else (the folder's own time is compared once per second, `lastOutputDirMtime_`; not during a run, whose end reads the folder anyway)
- Each `GalleryItem` holds `path`, `filename`, `score`, and a `shared_ptr<sf::Texture>` thumbnail (null until async load completes). *There are no per-thumbnail rating badges* — the old `recommended`/`usable`/`near` fields and their `BEST`/`OK`/`NEAR` badges were removed.
- Thumbnails are loaded and resized to ≤92 px on a **fixed worker pool** (`gallery::WorkQueue`, `src/gallery/WorkQueue.hpp`; `thumbWorkerCount()` = cores − 1, clamped to 1–4), never one thread per image. Jobs run in submission order, i.e. newest-first = display order. `flushPendingThumbs()` promotes finished `sf::Image` results to `sf::Texture` each frame in `update()`.
- `refreshGallery()` **keeps the thumbnails of unchanged files**: an item whose path and file time match the previous scan carries its texture over (`gallery::carryOverThumbnails`, `GalleryItem::modified`), so a refresh after a generation or a delete decodes only the new / changed files and the strip does not flash "No preview". The refresh first calls `WorkQueue::clear()`, which drops queued jobs without waiting; a decode already running still delivers, and its result is ignored unless that exact file (path + time) is still in the gallery. There is no visible-only lazy loading and no on-disk cache.
- Sorted newest-first by file modification time; files of the same time by name, descending (`gallery::scan`), so the order is the same at every scan. The extension is read in any case (`PHOTO.JPG` is listed)
- The selection when the folder is read again (`gallery::selectionAfterRefresh`, tested in `domain_tests`): the image shown stays selected (the newest when it is no longer there), and nothing selected stays nothing: a file that lands in the folder from outside (a command-line run, a copy), a change of model or a return from the menu does not take the view. The first read of a folder (the start, another output folder in the settings) shows its newest image. A run that fails or is stopped with nothing written comes back on the image shown before it (`reselectOnFailure_`); one that wrote images of a batch shows the last of them.

**Single interaction model** (`renderGallery()`): the gallery has one selection gesture — **click a thumbnail** — plus **mouse-wheel scroll** over the gallery region, and the keys below. The old duplicate `< >` arrow pairs (one flanking the preview, one paging the strip) were removed. Two view modes share the same renderer, toggled by the header's **Grid view / Collapse** button (`btnGalleryExpand_`):
- The gallery's header has the label `GALLERY` on the left and, on the right, the count (`N / M`, or `M images`) before the grid button. When the two would not fit side by side (the window at its narrowest) the label is not drawn and the count stays.
- **Strip** (default, `galleryExpanded_ = false`): a single horizontal row pinned above the action bar; wheel scrolls horizontally. The preview image + a `filename · WxH · N of M` caption sit above it.
- **Grid** (`galleryExpanded_ = true`): a multi-row wall that takes over the panel body (preview hidden); wheel scrolls vertically.
- Drawing is clipped to the scroll region via a temporary `sf::View` (viewport = the content rect) so scrolled thumbnails don't overdraw. `galleryScroll_`/`galleryScrollMax_` track the offset; the selection is scrolled into view once when it changes (`lastSelectedIndex_`). A thin scrollbar hint is drawn when content overflows.
- The selected thumbnail gets a full teal frame + a corner tick badge (not a subtle 1px/2px border difference).
- Wheel events reach the panel because `SettingsPanel::handleEvent` only consumes the wheel when it is over the rail (a prompt field, or the rail body when it can scroll). A wheel over the ResultPanel region is not inside the rail, so the routing chain falls through to `resultPanel.handleEvent`.

**Keys** (`ResultPanel::isGalleryKey`, `gallery::moveSelection` in `src/gallery/OutputGallery`, tested in `domain_tests`): Left / Right select the previous / next image, in the strip and in the grid; Up / Down move by one row in the grid (`galleryCols_`, 0 in the strip, where they do nothing); Home / End go to the newest / the oldest. The ends do not wrap; Down from the row before the last, with no image under, goes to the last image. With nothing selected, Right and Home select the newest. The panel only changes `selectedIndex`; the controller shows the image as after a click, and the view brings the selection into sight. The keys do nothing during a generation, with Ctrl / Alt held, and the controller does not hand them to the panel while a text field has the focus (prompt, LLM instruction, seed, size, colour, LoRA strength) or a list is open (model dropdown, LoRA panel, preset dropdown, save modal).

**Contact sheet** (`markedPaths`, `btnSheet_`, `sheetRequested`, `composingSheet`): Ctrl+click on a thumbnail marks it for a contact sheet (a second gesture beside the click that selects; the selection does not change), and the **Sheet (N)** button of the gallery header makes one image of the marked ones. Details: docs/10_pipeline/contact_sheet.md.

**Info column** (`showInfo`, `infoRows`, `btnInfo_`, `renderInfo()`): the **Info** button of the action bar (after Edit / Delete) shows the generation data saved in the shown image (docs/10_pipeline/generation_data.md) in a 280 px column on the right of the preview frame. The image is fitted in the width that remains; when less than 280 px would remain, the column is drawn over the right part of the image, and the image's `×` (unselect) is not drawn there. The column has a header: `INFO` and a `×` of its own (`btnInfoClose_`), which closes the column as the Info button does, at every width. `ImageGeneratorController::selectGalleryImage()` reads the record from the file (`gallery::readRecord`, text chunks only) and sets `infoRows` through `gallery::summarize()`; the panel only draws them: the prompts under their label, word-wrapped and whole, the other values on one line, or on two when the value is long (hires with an upscaler, an edit's source file), then "...". When the rows are taller than the column, the wheel over it scrolls them (`infoRect_`, `infoScroll_`, drawn through a clipped `sf::View` on whole pixels, a thin bar on the right); the scroll goes back to the top when another image is shown. Empty `infoRows` (image made before 2026-12-04, `.jpg`, image from another tool) shows "No generation data in this file". `showInfo` is kept while moving through the gallery, starts off at launch and is not saved. The grid view has no preview, so no column. Under the rows of an image made from another one: a `HISTORY` row, then the images it came from, one per step (docs/10_pipeline/generation_data.md, "The history of an image"). The column is read-only.

**Reuse** (`btnReuse_`, `reuseRequested`, `reuseNote`): the **Reuse** button of the action bar (after Info) puts the generation data of the shown image back in the settings panel; it is drawn disabled and ignores clicks when the file has none (`infoRows` empty). `ImageGeneratorController::reuseImageSettings()` reads the record again from the file and applies `gallery::planReuse()`: prompt and negative as typed, steps, CFG (and the negative CFG / CFG rescale / width / height of the record, which have no control in the panel), hires (on / off; mode, scale, strength and steps only when it was on), the **seed with the lock on** (Generate gives the same image again), the model by id, and the LoRAs (all unticked, then the record's ticked with their strength), and the ControlNet card (on with the record's ControlNet, image and settings, or off; a pose made with a detector that is not installed takes the first one installed and says so in the note; docs/10_pipeline/controlnet.md, "The window"). The tracked model index is synced as for a preset, so the model's default steps / CFG do not replace the restored ones. `activePresetId` is cleared: the panel no longer shows that preset, and "save" must not write over it. An image made with Edit restores its prompt and settings only: Edit mode is not entered and a current Edit source is left alone. What could not be restored (model not installed: the current one stays; LoRA not found; LoRAs on a model that takes none; the Edit source) is written in `reuseNote`, drawn in the action bar right of the buttons in place of the "no VAE encoder" note, until another image is selected.

**Detail** (`btnDetail_`, `detailRequested`, `detailAvailable`, `detailNote`, `detailing`): the **Detail** button of the action bar (after Reuse) redraws the faces of the shown image into a new file, with the model and the settings recorded in the image. Drawn disabled, with its reason in the note area, when the image has no generation data, its model is not installed or has no VAE encoder, or no pose detector is installed. The run uses the generation overlay ("Looking for faces...", "Redrawing face n / N..."); when nothing is redrawn the source is shown again under a "Nothing to detail" banner (`generationErrorTitle`). Details: docs/10_pipeline/detailer.md.

**Upscale** (`btnUpscale_`, `btnUpscaleScale_`, `upscaleRequested`, `upscaleScale`, `upscaleAvailable`): the **Upscale** button of the action bar (after Reuse) enlarges the shown image into a new file; the small button beside it switches between ×2 and the upscaler's own scale. Both are drawn disabled, with the note "No upscaler installed" in the note area, when no upscaler file is found. The run uses the generation overlay ("Upscaling image...", "Tile n / N"). Details: docs/10_pipeline/upscaler.md.

**Deselect** (`deselectRequested`): two gestures unselect the current image — the `×` button on the preview's top-right corner (`btnDeselect_`; left of the Info column when it is open beside the image, absent when the column covers the image), or clicking the already-selected thumbnail again. The controller responds by calling `selectGalleryImage(view, -1)` and nothing else: an editing source and its mask stay (since 2026-12-05; leaving Edit is the `×` of the EDITING SOURCE card).

**Button layout when `resultLoaded`** (bottom-left of panel):  
- `[Edit]` · `[Delete]` — both act on the selected result. When the selected model has no VAE encoder (`ResultPanel::editAvailable`, set each frame by the controller from `currentModelVaeEncoderAvailable()`), Edit is drawn disabled with a note and ignores clicks; an attached edit source is dropped (`initImagePath` cleared, logged) so the rail never says `Edit Image` for a run that could only be txt2img. The action bar is hidden when no image is selected. Its buttons (Edit, Delete, Info, Reuse, Detail, Upscale with its scale button) sit on one row of 76 px buttons when the panel is wide enough; in a narrower panel they are 58 px wide and go onto as many rows as needed, the bar growing upwards and the gallery strip and preview moving up with it. A note (Reuse, Edit, upscaler, Detail) is drawn right of the last button only when at least 40 px are left on its row. Generate lives at the bottom of the settings rail (see SettingsPanel).
- **Error banner** (`generationFailed` / `generationErrorMsg`): a red-outlined card titled `Generation failed`, drawn below the caption (or centred when no image is loaded; over the bottom of the grid in the grid view). The message is word-wrapped with `Helpers::wrapLines()` to at most 4 lines (only then cut with `...`), and the banner height follows the line count — the preview frame shrinks by the same amount. It stays until the next successful generation.

- `[Edit]`: sets `improveRequested`; the controller attaches `displayedImagePath` as the input image **in place** (setting `generationParams.initImagePath`, defaulting strength to 0.5) — no screen switch. The screen is now in img2img mode.
- `[Delete]`: sets `deleteRequested`; controller canonicalizes the path, verifies it is inside `config.outputDir`, removes the file, then calls `refreshGallery()`
- The primary button label reads `Generate` in txt2img and `Edit Image` once an input image is attached

## `LlmBar`

State: `instructionArea`, `expanded` toggle  
Capture fields: `originalPositive`, `originalNegative` (snapshot before enhancement for merge base)  
Action flag: `enhanceRequested`  
Collapsed: 44px strip. Expanded: bar grows by `metrics.llmExpandedExtraHeight` (80px); instruction textarea
appears below the toggle row (not as a floating overlay).  
Only rendered when `promptEnhancerAvailable || llmLoading`

## `SettingsModal`

State: 3 directory fields (`SingleLineTextField`: `outputDirField`, `llmModelDirField`, `loraDirField`; read with `.text()`, loaded with `.setText()`) + active flags  
Action flags: `saveRequested`, `cancelRequested`, `browseTarget`  
Rendered as a full-screen overlay when `view.showSettings == true`  
Overlay dim and box centering use `win.getSize()` dynamically.
The modal uses the shared theme palette and control styling so directory selection is visually consistent.

**Python packages row** (`envRowShown`; the box is 84 px taller with it): under the LoRA
folder, the state of the import's Python environment (light / CUDA), a note of up to two
lines, and up to two buttons, right-aligned. The modal only draws what it is given
(`envText`, `envNote`, `envPrimary`, `envSecondary`) and reports a click (`envClick`);
`ImageGeneratorController::syncEnvRow()` fills it each frame from `pyenv::switchRow()`
and `applyEnvRowAction()` acts on the click. The buttons act at once and are no part of
Save / Cancel: closing the window does not stop a change. Shown on Windows with an NVIDIA
card only. Details: docs/55_import/import_pipeline.md, "The two states".

## `SingleLineTextField` (`src/ui/widgets/SingleLineTextField.{hpp,cpp}`)

One-line text field used by the Settings folder fields, the preset-name field
(`MenuBar::saveNameField`, 64 bytes), the seed field (`SettingsPanel::seedField`, 20 bytes)
and the LoRA-strength fields (`SettingsPanel::loraScaleFields`, 8 bytes). Editing goes through `TextEditBuffer`, like the prompt
fields (see `multiline_textarea.md`): selection, Ctrl+C / X / V, undo / redo, word movement,
UTF-8, click / Shift+click / double-click / drag. A paste is trimmed of surrounding
whitespace (a path copied with its line break). The text scrolls horizontally to keep the
caret visible and is clipped to the field, and to the view it is drawn in (the seed field
sits in the scrolled body of the rail).

The host keeps Tab / Enter / Escape and decides which field is active; it forwards the other
key events, `TextEntered`, `MouseMoved` and `MouseButtonReleased` to `handleEvent()`, and a
left press inside the field to `handleClick()`.

Numeric fields pass a rule to the constructor (`text_input::signedInteger` for the seed,
`text_input::decimal` for a strength; `TextEditBuffer::Accept`, `src/ui/TextEditBuffer.hpp`).
A typed or pasted character is kept only if the text is still acceptable with it, so a
paste keeps the digits and nothing changes when no character fits. `setText()` is not
filtered. The rules and the filtering are covered by `domain_tests`.

---

# Widget base class

`src/ui/widgets/base/Widget.h`:
```cpp
class Widget {
public:
    virtual void render(sf::RenderWindow& win, sf::Font& font) = 0;
    virtual void setRect(const sf::FloatRect& rect) = 0;
};
```

Panels are not required to inherit Widget — they follow the same interface pattern but are concrete classes.

`MultiLineTextArea` (inherits Widget) is the only shared input widget, used by `SettingsPanel` and `LlmBar`.

---

# Train screen

`TrainView` (`src/views/`) + `TrainController` (`src/controllers/`), reached by `Train a LoRA` on the menu. The decisions behind it and what is left: `roadmap.md`, "Training a LoRA". **What is built: a dataset is opened, images are copied into it from the output folder or given from outside, captions are written, an image is ticked out, a training is set, checked, started and stopped, and the sheet of the epochs with "Try it".** Real trainings and sheets were run from the window on Windows (QA passes 30 to 32); on Linux the run was only seen with a stand-in Python.

The view has four pages under one bar (`TrainView::Mode`); the controller routes a click to the page shown.

**Dataset page**
- **A dataset is any folder** the user chooses with `Open a folder...` (`platform::pickFolder` through a `DialogTask`), except the output folder itself, which is refused with a line saying why (`train::openRefusal`); a folder inside the output folder is accepted. Opening writes nothing into the folder. A folder is read by `train::readDataset` (the images of the folder itself, each with its `.txt` caption and its tick of `dataset.json`).
- **Datasets opened last**: the left column, the newest first, six at most (`train::withRecent`), kept in `config.json` as `trainDatasets` and saved when a folder is opened. Entering the screen opens the first of them again when its folder is still there; a row whose folder is gone stays and says so when clicked. With a dataset already open, entering reads its folder again and keeps the thumbnails; `Refresh` reads it again and decodes them again.
- **The grid**: squares of 150 px with the file name and the start of the caption under each, as many columns as fit (`train::gridLayout` / `gridBox`), scrolled with the wheel. An image without a caption is greyed and marked `No caption`; it has no tick box (it cannot be selected). An image with a caption has a tick box in its corner (`train::gridTickBox`): a click in it takes the image out of the trainings or back in (`train::setLeftOut`, `dataset.json` only; no file is deleted), and an image taken out is greyed and marked `Taken out`. A click elsewhere on an image opens its caption. The line above the grid counts them (`train::countsLine`: "23 images: 20 used, 2 without a caption (not used), 1 taken out"), in the warning colour when an image is not used.

**Files from outside** (`Add files...`, or the box an empty dataset shows, `addZone`)
- The file chooser with several files selectable (`platform::pickFiles`, run through a `DialogTask`; it starts on the folder the files came from last). What of the files chosen goes in is `train::planIncoming` (images; a `.txt` given with the image of its folder and name is its caption; the rest ignored, images of the dataset's own folder too), the copy is `train::addIncoming` (`addImage` for each), the line shown is `train::incomingNote` — `TrainController::addFromOutside`, then `afterAdded`: the caption of the first image copied that has none.

- Files dropped on the window (Windows): `platform/FileDrop` gives the window an OLE drop target (`enableFileDrop` in `App`); `App` says each frame whether a drop is wanted (`setFileDropWanted`: the Train screen, `TrainController::takesDroppedFiles`, i.e. the dataset page with a dataset open), else the pointer refuses. `TrainController::update` reads `filesHeldOver` (`dropHeld`: the page veiled, "Drop to add to this dataset") and `takeDroppedFiles` (to `addFromOutside`). `dropOffered` changes the empty dataset's box to "Drop images here, or click to choose".

**Add images page** (`Add from output...`, with a dataset open)
- The output folder's images (`gallery::scan`, the newest first) as the same grid, where a click anywhere on an image ticks it. An image whose file name is already in the dataset is greyed, marked `In the dataset` and cannot be ticked.
- `Add N images` copies the ticked ones with `train::addImage` (the original is not touched; a name already taken gets `_2`), then opens the caption of the first image copied. `Cancel`, `< Dataset` or Escape leaves without copying. An image that could not be copied is counted in a red line with the first reason.

**Caption page** (a click on an image, or after an add)
- The image shown whole on the left (decoded on its own one-worker `gallery::WorkQueue`), the caption in a `MultiLineTextArea` on the right, focused when the page opens.
- Under the field the exact token count of the app's tokenizer (`prompt_tokens::count` on the caption as the training reads it, `train::tokensLine`): "12 of 75 tokens", and in the warning colour past 75 ("92 of 75 tokens: the training reads the first 75"). The trigger word, which the training puts first, is not in this count; the page says so.
- `Start from the image's prompt` puts the prompt the file records in the field (`gallery::readRecord`, then the text `gallery::planReuse` gives the Reuse button), as one undoable edit. The button is disabled, and says so, when the file records none. The prompt is never taken without this click.
- `< Previous`, `Next >`, `Next without >` (the next image without a caption, going round: `train::nextWithoutCaption`), `Save and go back` and `< Dataset` all write the caption first when it changed (`train::writeCaption`; an emptied field leaves the image without a caption). Escape leaves the field, then the page, without writing.

**Training page** (`Train...`, with a dataset open)
- **The settings**, on the left: the name (the dataset folder's name at first), the trigger word, the model (the SDXL models of the registry, one shown with `<` `>`; the one of the Generate screen first), the kind (a character / an outfit or object: `train::Preset`), the length in steps (the preset's 2,300 at first; empty or 0 is the preset's). Rank and learning rate are the preset's and are not shown. The fields are filled once per dataset: leaving the page and coming back keeps what was typed (until the app is closed; nothing of it is saved).
- **The model's original file**: under the model, the `.safetensors` the import recorded (`import_source.json`). `Choose...` names another one, or the one of a model whose import left no record; it is kept per model id in `config.json` (`trainCheckpoints`) and wins over the record.
- **The checks**, on the right: `train::checkTraining` on what `train::gatherCheckInput` reads (`src/train/TrainSetup`, shared with `--headless-train`: every image's header and bytes, the Python packages' state, which starts the environment's Python once, the card, the system memory, the LoRA folder's disk). It runs on a one-worker `gallery::WorkQueue`, never on the UI thread; an answer to settings that changed since is dropped. It is asked when the page opens, half a second after the last key in a field, on a change of model or kind, by `Check again`, and when a run ends. Blockers are listed as "Cannot start", warnings as "To know"; the line under the length says how many times each image is seen, about how long and how many files (`train::lengthNote`).
- **The card is the training's.** When the page opens, on `Check again` and before a start, `ImageGeneratorController::giveBackModels` unloads the image model kept loaded and the LLM (the hook is set in `App`), so the card is read without the app's own models. While a generation runs it does nothing: the page says so and Start is refused; once the generation has ended the page gives the models back and runs the checks again by itself (`waitingForGeneration_`). The paths on this screen (the dataset, the model's original file) are cut in the middle, the name at the end kept (`Helpers::fitPath`).
- **Start** is offered only on checks that answer the settings on screen and have no blocker. It starts `LoraTrainer` with `train::trainRequestOf`.
- **While it runs**: the phase, step of total with a bar, the time so far and about what is left (`train::runTimeText`, from the steps made), the files written, the script's last lines. The settings are locked, and `< Dataset`, Escape and every other click do nothing: the only button is `Stop`, which asks for a second click within four seconds, then kills the script (`LoraTrainer::cancel`). Closing the window stops the run too, without a question.
- **When it ends**: done (the LoRA's path; it is in the LoRA folder, so in the LoRA list), stopped (the files written stay in `<name>_epochs`, a LoRA of that name is as it was) or failed (the script's reason and the path of `train.log`). The checks run again.

**Sheet page** (`Sheet...` on the training page; docs/30_lora/lora_training.md, "The sheet of the epochs")
- On the left: the LoRA's name (the training page's), how many files its run has, the model, the prompt and the seed (`sheetPromptField`, `sheetSeedField`), a line when the seed field holds no seed (`sheetSeedNote`: one is drawn), the settings the images on the page were made with (`sheetShown`; during a run the run's own, set at its start so that the Stop button under it does not move), the line of settings an image will take, a note when the Generate screen is on another model or on none yet, `Make the sheet` (`Make the sheet again` once the page has images or a run). On the right: where the run is (image n of N, `loading its file` then the step, one bar for the whole sheet; `Stopping...` on the button once Stop is clicked, `sheetStopping`), then one cell per file in the order written, as large as the place allows (`sheetCells`, `sheetCellRects`), each with `n of N` under it (and `, in the LoRA list` for the file the list has when the cell is wide enough); the images are read on the thumbnails' queue at 640 pixels.
- `TrainController` owns `train::EpochSheetRunner` and the jobs (`openSheet`, `showSheet`, `startSheet`, `updateSheet`, `leaveSheet`); what an image takes from the Generate screen comes through the hook `setSheetBasis` set in `App`. Opened on a LoRA of another name than the last time, the page has the proposed prompt and seed again (`openSheet`). The page cannot be left while a sheet is made (`< Training`, Escape); leaving it gives the models back and runs the training page's checks again. When a run ends, the cells are set again from the sheet's folder: the run's images in their place, or those of the sheet made before when the run ended early and left it (`keptEarlier`). A red line "A generation is running" goes by itself once the generation has ended (`sheetWaitingForGeneration_`).
- Under `Make the sheet`: which file the LoRA list has (`sheetKeptLine`, `sheetKept`, its cell framed in green), `Keep the selected file` (a click on a cell selects it, `sheetSelected`; `keepSelected`) and `Try it` (the hook `setTryLora`, then the Generate screen).
- The tick `Then make the sheet of its files` of the training page (`sheetAfter`) opens this page and starts the sheet when a training ends well.

**Shared**
- **Thumbnails** are decoded on a `gallery::WorkQueue` (`ui::loadThumbnail`, shared with the gallery), only for the rows in view (`train::gridVisible`), so a folder of hundreds of images costs what is looked at. SFML does not read WebP: such an image has its cell, name and caption, and `No preview`.
- The rules (which folder opens, the list, the grid, the image under a point, the counts, the token line, the texts of the training page) are the headless `src/train/TrainScreen.{hpp,cpp}`, tested in `domain_tests` (`testTrainScreen`); the writes are `src/train/TrainDataset`. The view only draws what the controller puts in it and exposes its rectangles.

Checked on Linux only (2026-12-09, in a nested display): the grid on 23 then 53 images, the scroll, a folder that is gone, an empty folder; three images ticked and copied from an output folder of eight, the caption filled from the recorded prompt (92 tokens, warned) and saved by `Next without`, a caption typed and saved, a change dropped by Escape, an image ticked out (`dataset.json`), the images already copied marked on the add page; with a stand-in Python and two stand-in SDXL models: the checks, the blocker of a model without a record, a run to its end (ten files, the LoRA copied to the LoRA folder), Escape and `< Dataset` ignored while it runs, a run stopped by two clicks on `Stop` (three files left in the run's folder, no LoRA made). Not checked: a real training from the window, the card and LLM given back with a model really loaded, a start while a generation runs, the `Choose...` file chooser, the folder chooser from this screen (it does not show in the nested display), anything on Windows, a WebP file, accented text in a caption, a window narrower than about 900 px, an output folder of hundreds of images.

---

# Event routing

```cpp
// Controller::handleEvent() priority order:
1. sf::Event::Resized — update view + enforce min size (handled in App::run before controllers)
2. Window close / Escape chain (save modal > settings modal > preset dropdown > navigate)
3. settingsModal.handleEvent()   — when showSettings == true (blocks all else)
4. menuBar.handleEvent()         → check action flags (back, settings, preset select, save)
5. settingsPanel.handleEvent()
6. resultPanel.handleEvent()     → check generateRequested / improveRequested / deleteRequested
7. llmBar.handleEvent()          → check enhanceRequested
```

Each panel's `handleEvent` returns `true` if the event was consumed. The controller stops routing on the first consumer.

---

# Action flag pattern

Panels set flags; the controller acts on them after the delegation chain:

```cpp
if (view.resultPanel.handleEvent(e)) {
    // Gallery thumbnail click — load selected image
    const std::string selectedPath = view.resultPanel.getSelectedImagePath();
    if (!selectedPath.empty() && selectedPath != view.resultPanel.displayedImagePath)
        selectGalleryImage(view, view.resultPanel.selectedIndex);
    if (view.resultPanel.generateRequested) {
        view.resultPanel.generateRequested = false;
        launchGeneration(view);   // controller launches the jthread
    }
    if (view.resultPanel.improveRequested) {
        view.resultPanel.improveRequested   = false;
        // attach displayedImagePath as the img2img input, in place
        view.settingsPanel.generationParams.initImagePath = view.resultPanel.displayedImagePath;
    }
    if (view.resultPanel.deleteRequested) {
        view.resultPanel.deleteRequested = false;
        // canonicalize + verify path is inside outputDir before removing
        std::filesystem::remove(canonicalSelected, ec);
        refreshGallery(view);
    }
    if (view.resultPanel.cancelToken.exchange(false))
        generationThread_.request_stop();  // bridges Cancel button → jthread stop_token
    return;
}
```

No callbacks or virtual dispatch — plain public bools and strings.

---

# Drawing helpers

`src/ui/Helpers.hpp` — `drawRect`, `drawText`, `drawTextC`, `drawTextR`, `drawWrapped`, `drawBar`  
`src/ui/Buttons.hpp` — `drawButton`  
`src/ui/Theme.h/.cpp` — font loading plus `UiColors`, `UiMetrics`, `UiTypography`

Panels and shared helpers draw from the centralized theme tokens (`Theme::instance().colors()` / `.metrics()`) rather than ad hoc per-screen styling.

---

# Font access

`ImageGeneratorView` inherits `sf::Font font` from `Screen`. The font is passed to each panel's `render(win, font)` call. Panels do not load fonts themselves.

`Screen` and `Theme` both load it with `Theme::loadSystemFont()`: a fixed list of Linux and Windows system font files, then any `.ttf` under `/usr/share/fonts/truetype`. A candidate is given to SFML only when the file exists, because SFML prints `Failed to load font` for every miss (the Windows console was full of the Linux paths).
