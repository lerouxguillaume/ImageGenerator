# The window

The Qt window (`src/window`, the `window` library): Qt 6.12 and Qt Quick. This file
holds its patterns, the behaviours that were decided, and the traps. What a page shows
and which object it reads is in the code; what the user does with it is
`docs/feature_guide.md`.

The window of before was written with SFML (`src/ui`, `src/views`, `src/controllers`,
`src/app.*`) and left with the merge of the `qt` branch. Its code and its version of
this file are in git at `b024ba0`:

```bash
git show b024ba0:docs/ui.md
git show b024ba0:src/controllers/ImageGeneratorController.cpp
```

Why Qt, and what else was weighed, is `roadmap_ui.md` in git at `55c35e3` ("The
toolkit").

---

# Patterns

The rules below come from the faults of the SFML window (the audit of 2026-12-10): one
controller that held eight jobs, panels that were data, widget and message bus at once,
flags polled sixty times a second.

**Qt stays in `src/window`.** No other target has Qt's include paths, `main.cpp`
includes no Qt header, and a command makes no Qt object. The exe still loads Qt's
libraries at its start, for a command too.

**A page decides layout and nothing else.** A value a page shows is computed in C++:
the run's size, a count of tokens, whether a tool is offered and why not, the words of
a notice. The rule itself is a headless module with its domain test (`CLAUDE.md`,
"Critical invariants"); the object the page reads (`window::...`) is a thin adapter
over it and adds no rule of its own. A new rule written in a `.qml` file or in an
adapter is the fault this pattern is there to stop.

**One small object per concern**, not one controller: the prompt, the model choice, the
LoRAs, the job queue, the image shown, the guide... The header of one includes the
header of no other; what two of them must tell each other is wired in `WindowMain.cpp`.

**Every action is a command.** A button carries the id of its command (`command:
"create.generate"`) and a page calls no object's action itself. `window::Commands` is
the one door: the window gives it what each command does and why it is not offered. So
an action runs the same from a click, a key, the search and, later, the assistant, and
each is one line of the log with who asked. The table (`src/command/CommandTable.hpp`)
has the shortcuts too, and the keys are made from it. The user's own typing does not
pass through the door.

**Redraw on change.** Nothing is polled: a worker tells the window of a change by a
queued call, never through a value the window's thread reads on a timer.

**One notice model.** An error is a value (title, message, action) raised by the job or
the command and shown by the frame; no screen draws its own red line. Activity keeps
what the notices said.

**The design system is data.** A colour, a size, a text size or a time is a token of
`src/window/tokens.json`; an icon is a path of `icons.json`. `ctest` refuses a literal
in a page. Every component is on one page (`window --debug-components`): a new one is
added there.

**One job at a time, one line behind it.** Everything that uses the graphics card to
make an image is a job of `jobs::WaitingLine`, started by `window::JobQueue`. A
training, an import and a change of the Python packages are long tasks of their own:
they show in Activity and refuse each other.

**Slow reads are off the window's thread**: the folders' lists after the first read,
the Library's list and its index, the thumbnails (those in sight only), the checks of a
training. The first read of the model list and the four catalogs stays on the window's
thread, before the window is shown (150 to 280 ms on Windows with 24 LoRAs on the
share): Guillaume's choice over pages without their lists for a moment.

---

# Behaviours that were decided

## The frame

- **No Escape for Cancel** (2026-12-13): Escape already closes a menu, the search,
  Activity and a field's edit; a run is stopped by its button.
- **Generate is not offered with an empty prompt** ("Type a prompt first.", 2026-12-13,
  after QA pass 39). The `generate` command is as it was.
- **Activity's count** is the jobs that run and the errors not looked at yet; opening
  the panel is the look. A finished generation is no entry: its image says it. Nothing
  of it is kept across starts.
- **A notice with an action stays 12 seconds**, none leaves while the mouse is on it,
  and it stays 3 seconds more after (QA pass 44: an Undo that left under the hand).
- **A question asked in place** takes itself back after 4 seconds, and not while the
  mouse is on it. A question left open would turn a click minutes later into the
  removal or the stop.
- **A key alone** (Delete, F, the brackets, Ctrl+Z) acts on its own screen only, and
  not while a text has the keyboard.
- **The assistant's panel** is beside the page, and over it in a window under 1280 px
  wide (2026-12-13). Closed at the first start; nothing of the frame is remembered
  from the time before.
- **The smallest window is 980 × 640** (after QA pass 42): where Create's tools, its
  row and its toolbar still have their place.
- **A control the assistant presses** is shown pressed, lit and tagged "Assistant" for
  700 ms before its command runs (`AssistantHand`). The tag covers for that time what
  is above the control: left as built (2026-12-13), to judge again with the chat.

## Create

- **What is changed in Fine-tune is kept per model until the app is closed**, and saved
  nowhere: profiles and presets are out (Guillaume, 2026-12-17).
- **The seed is a field and a lock, in Fine-tune** (after QA passes 42 and 43). Locked:
  one image a press.
- **The count of images and the tick of their sheet go back to one image at each
  start.**
- **The waiting line** (2026-12-13): a request is whole from its press. A run that
  starts from the line takes Create's view only when the view was on the run before. A
  card in use by other programs is asked about at a press with nothing running, never
  between two runs, and the assistant cannot answer.
- **Vary** uses the shown image's own recorded settings, not the panel's.
- **Nothing of an opened image counts in a run without being seen**: what Create has no
  control for (a sampler, a size without a name, a rescale, a pass of other figures) is
  shown as "From the image", each with a cross. Open in Create must give the same image
  again.
- **Sharpen detail never enlarges by the latent** (2026-12-13), and the app chooses its
  size. An upscaler that does not fit beside the model has the model released, then
  loaded again: the question of the window of before (on the processor, or Pixel) is
  not asked.
- **The window has no scale, strength or mode for the second pass, no sampler or
  schedule, no typed size, no Enhance**: accepted for the merge (Guillaume,
  2026-12-18). The commands have them.
- **A tool pressed again is put down**; there is no Select tool (after QA pass 42).
  What a tool has set counts with another in hand. Paint or Extend put down with
  nothing done lets go the source it took.
- **A stroke on a result makes it the source**, with an area of its own (2026-12-16);
  "Show the source" goes back.
- **Recolour**: nothing of the old colour stays, and on a colour darker than the area
  its lights and shadows are made fainter (QA pass 42: navy came out violet on a red
  cloth).
- **The guide is put down, still on,** when a run asked for starts at once and when an
  image of the strip is clicked; not when a run that waited starts.
- **The regions go when the app is closed.**

## Library

- **No database**: an index in memory, read from the files in the background.
- **The search** finds a word typed at the start of a word, in the prompt as typed, the
  regions' texts and the file's name; not in the negative prompt nor the quality
  words, which would find nearly all.
- **The open image stays in the list** whatever is searched, until it is left.
- **Favourites are a file of the images folder**, not data in the images: an image is
  never written again.
- **Several images deleted are one deletion**, with one Undo. One Undo serves every
  screen; an image brought back changes what Create shows only if Create showed it.
- **A sheet made in the Library** waits in the line as any job and is not put in
  Create's strip.
- **"From other tools"** lists only images whose settings can be read, not every file
  without our data.
- **A click on the dark around an image opened large closes it** (QA pass 43).

## Settings, Models, Import

- **A folder is changed at once**, with no Save. One that is not there is refused and
  the one in use stays.
- **All five folders are in Settings**, not one per tab of Models.
- **Models removes nothing from the disk.** A model whose folder is missing can be
  forgotten; that is all.
- **Import is inside Models**, not an entry of the icon bar, and is a simple screen for
  the import there is today: the one designed for the PyTorch import comes with the
  change of engine.
- **"Back to light" asks first**, as the install does, and both are refused from an
  import's start (QA pass 44: the pass changed the shared packages twice).

## Train

- **The card is the training's** (2026-12-17). The image model is given back before the
  checks and the start. While a job runs or waits the checks read the card as it is and
  Start says why; while a training runs every job is refused, with why.
- **The sheet of a training's files is a job of the waiting line** (2026-12-17), so a
  training refuses it and it refuses a training as every job does.
- **"Then make the sheet of its files" is on at first**, and kept in the settings.
- **The trigger word and "It learns" start as the dataset's last training had them.**
- **"Use this one" has an Undo**; replacing a LoRA that is none of the training's files
  is asked first and has none.
- **Nothing is replaced or removed without a yes.** The name proposed is the first free
  one; under a taken name Start asks once more, and only then do the files of the
  training before go, at the start. The LoRA of the list is replaced when the run ends
  well, not before. Only files the app wrote are removed, by their names.
- **Nothing deletes an image of a dataset.** Adding copies; a name taken gets `_2`.
- **A caption is written on every way out but Escape.**
- **Closing the window stops a training**, without a question.
- **"Add to a dataset" is on the Library's selection**, in place of a picker of the
  images folder on the Train screen.

---

# Traps

- **A file being written is not opened**: a page shows an image of a sheet being made
  only once the next has started (QA pass 44, `QML Image: Cannot open`).
- **With the assistant's panel open, Tab still reaches the prompt panel under it.**
  Seen and left.
- **Qt warns "Retrying to obtain clipboard"** during copies and pastes that work
  (Windows). To watch.
- **The text has ClearType's coloured edges on Windows**: the app sets nothing and Qt
  follows the system (`backlog.md`).
- **The prototype's half-pixel text sizes are rounded down** (the "Assistant" tag is
  10 px).
- **A tooltip shows after 400 ms.**
- **The thumbnails are in the app's data folder**, shared by every build on the
  computer, as `python_env` is.
- **The QA tool cannot drag**: a brush stroke, a box, a file dropped need a hand.
  Xephyr cannot drop a file either: `window --debug-drop FILE` reaches the same code.
- **Checking the window on Linux**: under Xephyr, with `--debug-shot FILE`,
  `--debug-exit-after MS` and `--debug-press NAME@MS` (a control pressed the
  assistant's way).
