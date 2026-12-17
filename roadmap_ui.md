# Roadmap: the UI revisit

The plan for the new window: what was decided, what is open, and the order of the work.
Nothing of it is built. It follows the rules of `roadmap.md` (only what is not built; a
step that is built is cut to what is left in the same commit, and the decisions that
hold go beside the code or in `docs/ui.md`). Unlike `roadmap.md`, the steps here have an
order: each needs the ones before it.

## The aim

Guillaume, 2026-12-10: the app should feel simple, intuitive and professional, for him
and for a stranger who opens it for the first time.

- "Calm with advanced options, and it should feel simple intuitive."
- "Not just an improvement of this UI. A full revisit, with the standard features that
  would make it better." Many features are coming: the frame must take them.
- "Text should not be guiding as much as a good layout and feedback, I find our version
  way too verbose."
- An assistant that "could basically do what I do with console in the app itself", and
  seeing the app move as it works.

## The prototype

A clickable canvas, private to Guillaume: https://claude.ai/artifact/JLLg9cpku6ma7G8DVxU9ez
(slug `8c5e9d2e-1310-43b9-8088-761c57e0b363`). Two boards: `project/Main.dc.html`, the
prototype (1440 × 900, version 4), and `project/AppMap.dc.html`, where every feature of
today, of `roadmap.md` and of `ideas.md` goes. Version 4 is the reference for the steps
below. Before a republish, check that the canvas was not edited on the page since.

## What was decided (four rounds, 2026-12-10)

- **Frame.** A left icon bar (Assistant, Create, Train, Library, Models, Settings) and a
  top bar (Ctrl K for search and commands, the GPU meter, Activity). A long job goes in
  Activity. A notice for something done fades, with an action or Undo; an error stays
  until it is closed and is kept in Activity.
- **Where a feature goes** (the six rules of the App map): it describes the picture →
  the prompt; it places something in the picture → a tool beside the image, its options
  in the row above it; a machine setting → the model's profile, Fine-tune for the
  exception; it acts on one image → the image's toolbar or More; it takes time → a job
  in Activity; anything at all → a command in Ctrl K, which the assistant calls too.
- **Create.** The image in the middle. Its toolbar: Vary and Keep (labelled; Keep stays
  lit and a chip says the composition is kept), Redraw from this (today's Edit), Sharpen
  detail (replaces the hires switch), Fix faces (Detail), Upscale ×2 / ×4 with the
  choice of upscaler, Favourite, More (Info and history, copy, show in
  the Library, Delete). Cancel on the progress card. A strip of the session's images
  under the image, newest first.
- **Tools beside the image:** Select, Regions (a text in each box on the image), Guide
  (a picture read as pose, edges or depth: the ControlNet), Paint to redraw (paint or
  erase, size, where the area starts from, how much may change, soft edge, Recolour),
  Extend (the sides and how much, the size before and after), Text (meme, caption bar,
  bubble, with three ideas; saving writes a new file, keeps the original, and keeps the
  text editable).
- **Right panel = the prompt.** Simple | Blocks,
  Simple by default; Blocks are today's six fields, stacked, with saved words offered
  under a focused block. Then Model with its LoRAs, Size, a "+ Fine-tune" fold (steps,
  guidance), Generate with its count (1 to 4, or another one typed, up to 64, and one sheet of them).
- **Out of the panel, at his request:** seed, sampler, schedule, hires, regions and
  ControlNet as switches. Steps, guidance and sampler live in a profile per model,
  edited on the Models page.
- **Library.** Filters (model, LoRA, favourites, with text, other tools). An image opens
  large with its data and history and "Open in Create" (Reuse). Several selected: Sheet,
  Add to a dataset, Compare (two side by side, with what differs), Delete. Delete moves
  to a trash with Undo; the trash is also the record of deletions the agent's
  preferences need (`roadmap.md`, "A built-in agent", the user's preferences).
- **Train.** As version 1 of the prototype: one header of four steps (Images, Captions,
  Train, Pick the best). Checks as ticks and warnings, the details on hover. Stop,
  Delete and Remove its files ask once, in place, for 4 seconds. "Then make the sheet of
  its files" beside Start.
- **Models.** One page, a tab per kind (Checkpoints, LoRAs, Guides, Upscalers), one Add.
- **The assistant.** A panel on the left, on every screen, hidden in one click. No
  pointer (his word, round 4): each control it uses is pressed, lit and tagged
  "Assistant"; a field fills as it types; something out of sight (a closed menu, a fold,
  another screen) is opened first, in sight; hovering a finished step in the chat lights
  its control again. Its plan ticks off in the chat, with Pause and Stop. It asks before
  deleting or training.
- **Rejected:** a horizontal prompt bar under the image (it overflowed the screen and
  had no way back to a simple prompt); "Cast" in place of Train; "Stories", a manga page
  editor ("drop Stories since it's not planned").
- **The command line stays as it is.** It is also the assistant's way in.

## Open decisions

- **The assistant at first start:** closed for now (2026-12-13), and nothing of the
  frame is remembered from the time before. To decide again when a brain can be set
  up: open at the first start, the last screen remembered.
- **Profiles and presets: out for now** (Guillaume, 2026-12-17: "they may come back in
  the future but right now I don't want it in this form"). A model starts from its own
  values, or those the settings have for it; what is changed in Fine-tune is kept per
  model until the app closes; an image's settings come back with Open in Create. What is
  said of a profile, a preset or a recipe elsewhere in this file is from before.
- **A reusable character.** Proposed: "Kael" becomes a character (name, LoRA, reference
  image) offered in the Character block, when the reusable character of `roadmap.md` is
  built.
- **The rounding in `latentToImage`.** It truncates where it should round; fixing it
  changes every golden. Step 0 checks byte identity with the goldens, so
  not before it; the time to round is the day the goldens are captured again for
  another reason (a runtime upgrade).

## The toolkit

Decided, 2026-12-12: **Qt 6.12 (LTS) with Qt Quick (QML)**, on the branch `qt`, which
has no SFML window from its first commit (Guillaume: "The new branch goes full Qt and
do not need to handle old views"). The first days of the branch are still the checks
of step 0: if one fails, the answer changes as said under "If it fails".

- What desktop image apps in C++ use: Krita, OBS, DaVinci Resolve, Maya. They use Qt
  Widgets, the older half of Qt: they say "Qt", not "Qt Quick". Qt Quick is chosen for
  the prototype's look (custom, calm, animated), which Widgets gives with difficulty.
- What the prototype needs and Qt gives: layers and animation, tooltips, menus,
  notices, drag and drop on both systems (the Windows-only OLE drop of
  `platform/FileDrop` went with the SFML window), text fields with undo and IME,
  high-DPI, accessibility, and HTTPS with TLS (Qt Network: settles the library
  question of the agent's online brain).
- Weighed and not taken:
  - A web view (the window is an embedded browser, the app behind it): what most
    Stable Diffusion tools do (ComfyUI, A1111 / Forge, InvokeAI, Fooocus), because
    their engine is a Python server. For it: the prototype is already HTML, and a QA
    agent reads a page's controls more easily. Against it: every value and click
    becomes a message between two programs, the image tools (paint, extend, regions)
    work far from the pixels, a dropped file gives no path, and the engine is not the
    same on Linux (WebKitGTK) and Windows (WebView2).
  - Dear ImGui: the standard for developer tools and game editors, not for a calm app
    a stranger opens. Slint, wxWidgets, GTK, Flutter: younger or smaller on Windows,
    or a third language for no gain.
- **If it fails** (step 0): the cross-build does not work or is fragile → the web
  view. Qt Quick takes too much of the 12 GB card → Qt Widgets on the same C++
  objects, with a plainer look.

**Checked on the web, 2026-12-12** (nothing installed yet):

- Qt 6.12 is the long-term version (released 2026-09-30, patches until 2031-09-30;
  6.12.1 is out). 6.8, the one before, gets its patches for commercial customers only.
  6.12 is the last to support Windows 10.
- The compiler. Read from the libraries themselves (`Qt6Core.dll` and `qconfig.pri`
  of the downloaded kits), not from Qt's listing, which labels most 6.12.0 packages
  "MinGW 13.1.0" and is wrong: the Windows libraries of **6.12.0 and 6.12.1 are built
  with MinGW GCC 15.1** (POSIX threads, `msvcrt`, as the cross-compiler here); 6.11.3
  is the last built with 13.1. The box's MinGW 13.2 cannot serve them: `Qt6Core.dll`
  and the Windows platform plugin import a function its C++ runtime does not have,
  and the runtime DLLs of Qt's kit lack four that code compiled here needs. No Ubuntu
  or Debian release packages MinGW 15 (26.04 has 13.2; 26.10 and Debian's next have
  16.2). Decided with Guillaume: Ubuntu 26.10's MinGW 16.2 packages installed on the
  box (`docs/build_system.md`, "The compilers"), a compiler newer than
  Qt's, whose runtime has every function the 161 DLLs of the 6.12.0 kit import. A
  container with that compiler was tried first and built the app; he wants the
  compiler on the box, and the Linux build on 16.2 too (to do, from source). Qt asks
  C++17; the project stays on C++20. Seen working on 2026-12-12: `tools/qt_probe`,
  compiled by MinGW 16.2 against the 6.12.1 kit, opens its window on Windows 11.
- Licence: LGPL v3 for Qt Quick and QML, Qt linked as DLLs (fine for a closed
  program). **Never use a GPL-only module**, which would make the whole app GPL: Qt
  Canvas Painter, Qt Graphs, Qt Quick 3D (and its Physics), Qt Quick Timeline, Qt
  Lottie Animation, Qt Virtual Keyboard, Qt HTTP Server, Qt Network Authorization,
  Qt Qml Compiler, Qt CoAP, Qt MQTT, Qt GRPC, Qt Wayland Compositor; Qt Charts and
  Qt Data Visualization too. The prototype needs none. The list is from a page that
  may be older than 6.12: read again when Qt is installed.

**What it costs.**

- Written again: the window, about 12,000 lines on `main` (`src/ui` 6,600,
  `src/views` 1,200, `src/controllers` 4,000, `src/app.*`, the dialogs and the drop
  of `src/platform`). Untouched: the headless rules (the `domain` library and its
  tests), the runtime, the job builder, the command line. The "action flags" pattern
  of `docs/ui.md` goes: the controllers become C++ objects that QML reads.
- The Windows cross-build: Qt's official MinGW libraries for Windows plus the Linux
  host tools of the same version (`QT_HOST_PATH`), where SFML's prebuilt zip was in
  `scripts/build-windows.sh`. The main risk.
- About 40 to 60 MB of DLLs more in the app folder.
- QML is a second language, close to JavaScript.
- **Two branches until the merge.** `qt` has no window until step 4 gives it one that
  generates: until then the app that is used and deployed is `main`'s. `main` gets
  fixes only, each merged into `qt`. The old window is read from `main`
  (`git show main:src/...`), not kept beside the new one.

## How the Qt code is built

Rules for the port, so that it does not repeat the faults of the SFML window (from the
audit of 2026-12-10). The rules of the screens are already out of the window code, each
a headless module with its domain test (`CLAUDE.md`, "Critical invariants"): the port
stays small only while every Qt object calls them and adds none of its own.

- **No controller of everything.** `ImageGeneratorController` holds eight jobs today.
  One small C++ object per concern exposed to QML (the prompt, the model choice, the
  job queue, the gallery, the ControlNet card...), each a thin adapter over a headless
  module. Its header includes no other object's header (the controller's header pulls
  SFML and about 25 project headers, and every file that includes it rebuilds on any
  of them).
- **Panels are views, not stores.** Today a panel is data, widget and message bus at
  once (`SettingsPanel` has about 60 public fields and is written by the controller).
  QML binds to properties of the C++ objects; no widget owns domain state. The prompt
  object holds a `Prompt`; strings exist only at the edges.
- **No `...Requested` flags polled each frame.** Every button calls a named command of
  step 3; the command layer is the only door, which is what lets the assistant press
  the same control and what makes each action testable without a window.
- **No rule in a view.** A QML file decides layout and nothing else; a value it shows
  is computed in C++ (the run size, the token count, whether Detail is offered and why
  not).
- **Redraw on change.** Qt Quick does it; the 60 fps loop and the strings rebuilt each
  frame go with SFML.
- **Threads talk through queued signals**, not through atomics read by the UI thread
  and strings written by the worker.
- **One notice model.** An error is a value (title, message, action), raised by the job
  or the command, shown by the shell (step 2); no screen draws its own red line.
- **The design system is data.** `Theme::instance()` becomes a QML singleton of tokens
  generated from one source; no colour or size literal in a component.

Left in the SFML window on purpose, to settle at its step:

- **The start reads the registry and the four catalogs on the UI thread**, before the
  window is shown (150 to 280 ms on Windows with 24 LoRAs on the share, QA pass 43's
  logs): what needs a list from the first frame has it. Every look after it is on a
  thread of its own since step 7 (`window::DiskWatch`); the gallery is the Library's
  reader's.
- **Four shapes of background work**: `jobs::Runner` for a generation, `jobs::Task` for
  the four long tasks, `std::async` futures for the LLM, a `WorkQueue` for thumbnails
  and checks, plus `DialogTask` for the system's dialogs. One queue across the screens
  is the Activity panel (step 2).
- **`docs/ui.md`** describes the SFML patterns (action flags, hit rectangles, clipped
  views): rewritten at step 9.
- **Undo goes with the last image** (QA pass 36, M1; left at Guillaume's word,
  2026-12-12). The Undo of a Delete is drawn in the image's button row, which is there
  only while an image is shown: after the only image of a folder is deleted (or the
  one shown is unselected) there is no Undo, and the image comes back only by
  `delete --undo` or by hand from `trash\`. The notice with Undo of the frame (step 2)
  depends on no selection.
- **The open model menu is drawn over** (QA pass 36, I5,
  `qa-report-36\shots\I5_model_menu.png`): a band of the page's background, at the gap
  between the MODEL & LORA card and the PROMPT card and wider than the menu, lies over
  the bottom of the menu's row there and over its border. Cause not looked for.

## The order of work

Each step ends with a Windows QA pass on what it built (`qa.md`). **(A)** marks a step
the built-in agent needs (`roadmap.md`, "A built-in agent", its blockers).

0. **The proof: passed.** Done on 2026-12-12 with `tools/qt_probe` (a Qt Quick
   page of its own, outside the app): the cross-build from Linux works and its window
   opens on Windows 11 (first frame after 655 ms, drawn by Direct3D 11; 309 ms on
   Linux, OpenGL); the folder to run from is made on Linux without `windeployqt`
   (`tools/qt_probe/deploy_windows.py`: the QML modules through the host kit's
   `qmlimportscanner`, the plugins by name, the DLLs by following the imports), 76 MB
   for a page that imports Qt Quick alone, 30 MB of it Ubuntu's unstripped
   `libstdc++-6.dll`. In the app since 2026-12-12: the `window` library (`src/window`),
   the only code with Qt, opens a frame (letters for icons, a first set of tokens) from
   one exe whose commands make no Qt object, and runs a real generation through
   `jobbuilder::build()` with progress and Cancel: on Linux, under Xephyr, the image
   has the pixels of the golden (SD 1.5, `c1`), also after a cancelled run. The worker
   tells the window of a change (`JobStatus::onChange`, a queued call); no timer reads
   its values. A control with a name (`create.generate`, `create.cancel`) is pressed the
   assistant's way by `AssistantHand`: shown pressed, lit and tagged "Assistant" for
   700 ms, then its command runs (step 3); it types into a named field (`create.prompt`,
   `create.negative`) the same way, the field tagged while its text fills. The image
   area takes a dropped image file and shows it (`ShownImage`; what a dropped file is
   for comes with the tools that use one). The frame has its notices (`notice::List`, the
   rules, with a domain test; `NoticeStack.qml`): a job's failure stays until closed,
   a remark of a job done leaves after 6 s, the same notice is one card. Not there:
   the image forming during the run, the questions before a run (a busy card, the
   hires upscaler's place), any choice but the two texts, an action on a notice (Undo,
   step 6), the errors kept in Activity (step 2). The Windows build knows Qt
   (`docs/build_system.md`): the exe no longer carries the C++ runtime, the probe's
   deploy tool is the app's, and the `qt` build goes to a folder of its own on the
   share. It passed on 2026-12-12 (build `ee224e6`, Windows 11, a 12 GB
   card): the window's SDXL image has the pixels of the `generate` command's, typed and
   pressed by the hand; the animation, accents and undo in a field and a dropped image
   were fine by Guillaume's hand; the first frame comes after 230 to 310 ms (678 ms on
   the first start after a deploy); the card holds 19 MiB more with the window open, and
   the SDXL peak is the same with it and without (11.83 and 11.82 GB, sampled each
   second). Qt Quick stays. What it leaves: Generate does not change under the mouse
   (the first form of the button gives a hover state to a plain button only; step 1);
   a real drop was not tried on Linux (Xephyr has no way; `--debug-drop` reaches the
   same code); Qt warned "Retrying to obtain clipboard" three times during copies and
   pastes that worked (to watch); a Generate writes no image while Avast's Ransomware
   Shield is on (`backlog.md`).
1. **The design system.** The tokens are in (`src/window/tokens.json`, the prototype's
   colours, spacing, sizes and times; `Theme.qml` is written from it, and `ctest`
   refuses a colour or a size written in a page), and the frame of step 0 reads them.
   The text is in Inter 4.1, as the prototype's: four weights carried in the exe
   (`src/window/fonts`, SIL Open Font License, its text in `licenses/` of the app
   folder). Left: the prototype's half-pixel text sizes are rounded down (the "Assistant" tag is
   10 px), to judge on the components' page. There: the button (four looks, three
   sizes, under the mouse, held down, not offered), the icon button with its tooltip,
   the chip, the segmented control, the fields of one line and of several, the panel,
   the slider with its typed value (its rule is `slider::Value`; `roadmap.md`, "Sliders:
   a typed value beside each"), the menu (under its control or above it; the arrows,
   Enter, Escape), the notice, the progress card, the icon (the prototype's 40 paths,
   `src/window/icons.json`), the icon bar with its icons, the assistant's press as the
   prototype shows it (outline, tag, the control shrinks, a ring leaves it), and the
   page that shows them all (`window --debug-components`). The buttons are Qt Quick
   Templates: they take the keyboard (Tab, Space or Enter, a ring where it is). A
   tooltip shows after 400 ms (the prototype's shows at once).
   Not from the prototype, which has neither: a filled button held down is a darker
   shade, a control not offered is at 45 %. Left out of the progress card: the time
   left (no value yet) and the "Esc" hint (a shortcut, step 3). Left out until the
   screen that needs it: the chip with a dashed border ("+ LoRA", step 4), a field that
   opens a list. The field of several lines is not a Template yet. Seen on Windows by
   QA pass 37, and what that pass found by pass 38.
2. **The shell.** Icon bar, top bar, Activity, notices (closes "Cards that say what
   happened" of `roadmap.md`: success fades, an error stays). There: the top bar with
   the app's mark and name and the memory meter (green, orange from 75 %,
   red from 90 %, the figures in its tip; empty and dim without a card: the prototype's
   is always green); the Activity button and its panel: the job that runs, then what
   the notices said, the latest first, each with its time of day, kept until the app
   closes (the 50 latest; `notice::List`). The count on the button is the jobs that run
   and the errors not seen yet, red with such an error; opening the panel is the look
   (the prototype counts every error, for good). The panel closes by its cross, its
   button, Escape or a click on the page. The icon bar changes screens (`window::Shell`
   has the screen shown and whether the assistant is open): Train, Library, Models and
   Settings are their title alone until their step; Create is kept as it is while
   another is shown. The assistant's entry opens and hides its panel, which is its
   head alone until the chat: beside the page, and over it in a window under 1280 px
   wide (decided 2026-12-13; on a screen other than Create it then covers the title).
   Seen on Windows by QA pass 38; what it found was changed and waits for the next
   pass (`qa.md`, "After QA pass 38"). Left out: a finished
   generation as an entry (its image says it); "Details" on an error's notice (the
   notice shows all the panel would); the record kept across starts (the prototype's
   "yesterday"), to settle with the Train port (step 8). Seen and left: with the panel
   open, Tab still reaches the prompt panel under it. The search of the top bar comes
   with step 3.
3. **The command layer (A, blocker 1).** Every action a command, run through the same
   queue as the buttons (one job at a time, Cancel always works), with its limits; each
   command names the control it acts on, which is what lets the assistant's click show
   on it. Before the screens, so that every new button calls a command from its first
   day. There: the table of the window's commands, headless
   (`src/command/CommandTable.hpp`: id, title, screen, what it takes, its kind), and
   the rule of a run (`command::planOf`, with a domain test): a control under the
   user's hand runs at once; asked from the search, the command's screen is shown
   first; asked by the assistant, its control is lit too, and a text is typed into its
   field. `window::Commands` is the one door: the window gives it what each command
   does and why it is not offered, a button carries its command (`command:
   "create.generate"`), runs it on a click and is offered when it is, and a page can
   no longer call Generate, Cancel, a change of screen, the Activity panel or a
   notice's close any other way (they are not callable from a page). A command's id
   is its control's name. A run is one line of the log with who asked; a refusal says
   why; a job's end is told (`ended`). `ctest` refuses a command named in a page that
   the table does not have (`qml_commands`). The user's own typing does not pass
   through the door (the field gives its text as before). Generate
   with no word in the prompt field is not offered either ("Type a prompt first.",
   decided 2026-12-13 after QA pass 39; `generate` on the command line is as it
   was). The search
   (Ctrl K, or its button in the middle of the top bar): a card over the dimmed page,
   a field, and under it the commands found for what is typed, each with its icon,
   its title and its shortcut (`command::match`: every word typed in the title, a
   title that starts with the text first); the arrows, Enter, the mouse; Escape or a
   click outside closes it; a command not offered is faint with its reason and is not
   picked. It lists the commands that take nothing; images and models come
   with their screens. The shortcuts are in the table and the keys are made from it:
   Ctrl+Enter is Generate, from any screen (Create is shown first), and the button
   says so. Not as the prototype: the field says "Type a command", without "or ask
   the assistant" until there is one to ask; no Escape for Cancel (decided
   2026-12-13: it already closes a menu, Activity and a field's edit). Seen on
   Windows by QA pass 39; its four changes wait in `qa.md` ("After QA pass 39"). Left out, decided 2026-12-13: a setter per flag
   in the command line's table (`roadmap.md`, blocker 1: on `main`), the MCP server
   for an outside agent (on the table, after), the counting of the limits (the kind
   "asks first" is in the table and refuses the assistant; "n generations per
   request" comes with the chat).
4. **Create**, in eight pieces (cut on 2026-12-15, decided with Guillaume); one
   Windows QA pass, after the last. It does not wait for the engine
   (`roadmap_engine.md`, branch `engine`): only Sharpen detail touches the runtime, so
   it comes last. Seen on Windows by QA pass 41 (build `3c2397f`), which closed the
   step: Sharpen detail's strength went to `roadmap.md`; its two command-line changes
   wait in `qa.md` ("After QA pass 41").
   1. **Model, size, Fine-tune:** built. The model's list under its button, the family's
      five sizes by name, steps and guidance in a fold that says its values when closed
      (the rules: `create::RunChoices`). What is changed in the fold is kept for that
      model until the app closes; nothing saves it (profiles are out). Left out: a typed size;
      a way back to the model's own steps and guidance; the models the list cannot run
      (missing folder, unknown family: the Models page, step 7).
   2. **LoRAs:** built. A chip for each in use with its strength, "+ LoRA" for the
      others of the model's family; a chip opens its card (the strength, the trigger
      words or the training tags, Remove). The folders and the model list's file are
      watched (`window::DiskWatch`), on a thread of its own after the first read (step 7). A click on a
      word puts it in the prompt (piece 3). The counts beside the training tags are not
      shown.
   3. **Prompt:** built. Simple | Blocks (the form is kept in the settings), the
      negative behind a fold, the token count against the 225 that are read; a LoRA's
      word goes at the end of the text, in Blocks of Character, and is lit while the
      prompt has it. Left out: the saved words under a block (nothing stores them yet),
      and Enhance, which has no place yet.
   4. **The run:** built. The count (1 to 4, or typed up to 64 since QA pass 42) joined to
      Generate, with the tick of their sheet, both back to one image at each start (`create::RunChoices`); at the end
      Create shows the sheet, or the last image, also the last one written before a
      Cancel or a failure; the others are in the output folder until the strip (piece
      5). The image forms in the image's place, a frame per step. The progress card
      says the image, the step and the time left of the whole run
      (`jobs::RunProgress`). A card in use by other programs is asked about over the
      image (Run anyway, Cancel; not from the prototype, which has no such question),
      and the assistant cannot answer.
   5. **The strip and the toolbar:** built. Under the image, those made since the app was
      opened, the newest first (`create::ImageStrip`); an image joins when it is written,
      and during a run an earlier one can be looked at, the run's own square coming back
      to it. The toolbar, over the image's foot: Vary (the shown image's own recorded
      settings with a new seed, one image, the panel not touched:
      `vary::requestFromRecord`), Copy, Delete with Undo on its notice (the session's deletions, the last first). A
      tool that is not offered says why in its tip. Left out: the prototype's keys for
      Vary (N: a letter, which a text takes), "All in Library" (since built, step 6). Keep was there
      until 2026-12-16: after QA pass 42 it is the Seed line of Fine-tune, which undoes
      "seed out of the panel" at Guillaume's word. Since pass 43 it is a field and a lock:
      open, each run has a new seed and the field shows, faint, the one of the image shown,
      which the lock keeps; a seed typed closes it (one image a run, and a chip says "Seed
      locked").
   6. **The waiting line** (decided 2026-12-13): built. Generate and Vary are offered
      during a generation, and a press adds the request behind it, whole: with the prompt
      and the choices of that moment (`jobs::WaitingLine`); the button says how many wait,
      Activity lists them, each with a cross, and one "Clear" for all; Cancel stops the one
      that runs and the next starts; a failed one does not stop those behind it. A run that
      starts from the line takes Create's view only when it was on the run before. The
      question of a card in use is asked at a press with nothing running, never between two
      runs. Left out: changing the order, a limit, keeping the line when the app closes.
      Generations only: Generate is to be refused during a training, an import or the LLM,
      which comes with their screens.
   7. **Upscale and Fix faces:** built. Two tools of the image's toolbar, each making a new
      file. Fix faces is the Detail of before (`detail::requestFromRecord`: the image's own
      model, prompt, settings and LoRAs), faint with its reason, a missing LoRA included.
      Upscale has a small arrow for ×2 | ×4 (`upscale::Factor`, ×2 at each start) and the
      upscaler (kept in the settings). Both wait in the line as a generation does
      (`jobs::AnyJob`); the image they are made from is shown while they run. Left out: the
      hands and the strength of the redraw (the `detail` command has them), the prototype's
      key for Upscale (U).
   8. **Sharpen detail:** built. A tool of the image's toolbar that makes a new, larger
      file: the second pass of a hires run given to the finished image, with its own model,
      prompt, settings, LoRAs and seed (`sharpen::requestFromRecord`, `sd::sharpenFile`; a
      plain image sharpened has the pixels of that run with hires on). It enlarges with
      the upscaler in use, plainly (Pixel) when none is installed, never by the latent
      (decided 2026-12-13). The app chooses the size, which the tip says
      (`imagesize::sharpenPass`): at most 1.5x, lowered to what runs well on the card
      (SDXL on 12 GB: 1152 from 1024), at most 4 % of the image cut. Faint with its reason
      (already sharpened, upscaled, a part redrawn...). Fine-tune has "Sharpen during the
      run (latent)", not ticked at first, kept with the model's choices. An upscaler that
      does not fit beside the model has the model released, then loaded again: the question
      of the old window (on the processor, or Pixel) is not asked. Vary on an image
      sharpened by the tool or with an upscaler makes a plain one; one sharpened during its
      run is varied with its pass. The command: `sharpen`. Left out: a factor in the window
      (the command has it). "Always sharpen" for a model went out with the
      profiles. Its strength: `roadmap.md`, "Sharpen detail: its strength".
5. **Create's tools**, in seven pieces (cut on 2026-12-15, decided with Guillaume); one
   Windows QA pass, after the last. The rules are already headless (`edit::Session`,
   `src/inpaint`, `src/outpaint`, `src/recolour`, `src/region`,
   `controlnet::CardState`, about 2,600 lines) and the commands have them; what is new
   is the window drawn on: a brush, boxes and sides moved on the image, which step 4
   never had. About one and a half times step 4, mostly pieces 3 and 6. The QA tool
   cannot drag: painting, boxes and sides need Guillaume's hand in the pass. Inpainting
   and the ControlNet are runtime code that the engine's research may change; the
   window reaches them through jobs, but their pixels are to be checked again after a
   change of runtime. The size in step 4's pieces is given after each:
   1. **The tools beside the image:** built, with piece 2. Their bar at the left of the
      image (the tool in hand, pressed again, is put down: Select, which did nothing else,
      was taken out on 2026-12-16, after QA pass 42; Paint or Extend put down with
      nothing done lets go the source it took), the row above the image (its name
      and size, or the redraw's, and the "Seed locked" chip), which wraps in a
      narrow window. The item `canvas` of `ImageArea.qml` lies exactly on the image as it
      is drawn: the next tools draw there.
   2. **Redraw from this:** built. A button of the image's toolbar (pressed again on the
      source, it stops); the row has the source, which a click shows, how much may change
      (0.5 at first) and Stop. The source stays from run to run; the runs have its size,
      use the panel's prompt and are not sharpened. It ends with Stop, the source deleted,
      or a model without a VAE encoder, which a notice says. Vary stays refused on a
      redrawn image.
   3. **Paint:** built. It makes the image shown the source; the left button paints (or
      erases), the right one erases; `[` and `]` change the brush's size and Ctrl+Z takes
      back a stroke (the last 20), but while a text has the keyboard. The row has the
      brush, Clear, what the area starts from, the soft edge and how much may change
      (0.75 at first). The area belongs to its source, counts with no tool in hand too,
      and goes with Clear or Stop. With Paint in hand and nothing painted, Generate waits
      for an area. A stroke on a result (or any other image shown) makes it the source,
      with an area of its own (decided 2026-12-16, after QA pass 42); "Show the source"
      goes back to the area before that. Left out: the masked area alone at full size.
   4. **Recolour:** built. A small card of Paint's row: a colour of its own,
      chosen with a picker (square, hue bar, ten ready colours, six hex digits; after QA
      pass 42, also for the plain colour an area starts from), and the button. No model runs; the result is a new image at the source's full size, with
      the row's soft edge, and waits in the line as the others. The area stays on the
      source, for another colour. The recolouring itself changed: on a colour darker than
      the area its lights and shadows are made fainter, so navy comes out navy (the
      `recolour` command too); and nothing of the old colour stays, which made navy
      violet on a red cloth (QA pass 42, changed on 2026-12-16).
   5. **Extend:** built. It makes the image shown the source, as Paint does. The row has
      the four sides (several can be on), one amount for all of them (64 to 512 px, 256
      at first), the size before and after and how much may change (0.9 at first); the
      room added is drawn around the image, to scale. The sides stay with another tool in
      hand, and a painted area is redrawn in the same run. What the added part starts
      from is Paint's choice. Left out: a side dragged on the image, an amount per side.
      Seen: with the sides all off again, or taken away by a model of one size, how much
      may change stays at 0.9 for the redraw that is left.
   6. **Guide:** built. A picture (a file, the image shown, or one dropped with Guide in
      hand) read as a pose, edges or depth, which the runs follow; a picture means it is
      on. It starts from no image and goes with Redraw, Paint and Extend. With Guide in
      hand the middle shows the picture as the model will read it, at the run's size;
      with another tool a chip says that it is on. It comes back at the next start, and is
      on hold with a family that has no ControlNet. Left out: the hands on a pose.
      Guide is put down (the guide still on) when a run asked for starts
      at once, and when an image of the strip is clicked; not when a run that waited
      starts.
   7. **Regions:** built. Up to four boxes drawn, moved and sized on what a run will make
      (the image shown when it has the run's shape, with what Extend adds; else an empty
      frame), with a text each, written in the row; Left | Right, 3 columns and
      Top | Bottom place boxes that can then be changed. Generate waits for a box without
      a text; the row says what the boxes cost. They count with the other tools (a chip)
      and go when the app closes. Left out: a weight or a negative prompt per box, the
      weight of the prompt alone, painted shapes.
   Seen on Windows by QA pass 42 (build `04691e8`); the window's smallest size is 980 x 640
   since, where the tools, the row and the toolbar have their place. What that pass changed
   waits in `qa.md`.
   Text is not in this step: step 10.
6. **Library**, in seven pieces (cut on 2026-12-16, decided with Guillaume); each shown
   before its commit, one Windows QA pass after the last. Already headless: the scan, the
   thumbnails on disk, an image's data and history, what Reuse takes back, the sheet,
   the trash with its record of deletions (**A**, for the preferences). No database: an
   index in memory, read from the files. The heaviest are 3 and 6:
   1. **The grid:** built. The images of the output folder, the newest first, cut to
      squares, with their count; a change of the folder is shown within a second while
      the Library is open (`library::ImageList`), and the thumbnails are made as their
      rows come in sight. "All in Library" at the end of Create's strip.
   2. **The large view:** built. An image opened over the grid, seen through the dark (a
      click there closes it: Guillaume, QA pass 43), with its data and what it was made
      from, each of which opens (`library::View`); the newer and the older one, Copy,
      Delete, which goes on to the next older. "Info and history" and "Show in the
      Library" in Create's toolbar. One Undo for both screens; an image deleted in the
      Library and brought back changes what Create shows only if Create showed it. In
      the grid the arrows, Home, End and Enter. A key alone (Delete, the brackets,
      Ctrl+Z) acts on its own screen only. An image made by Sharpen detail now says
      what it was made from, also in the `info` command.
   3. **Open in Create** (Reuse): built. The prompt, model, LoRAs, size, steps, guidance, seed,
      guide and regions go back in the panel; a notice says what could not. It must
      give the same image again: Create has no place for a sampler or for a size that
      is not a named one, so those of an image that differ are shown as "from the
      image", with a cross. So are a guidance rescale, a negative guidance, a pass that
      is not the one of "Sharpen during the run", and the weight of the prompt alone
      over the regions (`create::Given`). The source of an Edit is not put back, nor
      what was done to the finished image (faces, upscale, sharpen): the notice says
      it. An image being redrawn in Create is let go, with what was painted on it.
   4. **Favourite:** built. A heart in Create's toolbar, in the large view and on the
      tiles, and the key F. Kept in `favourites.json` of the output folder, not in the
      images (never written again; a JPEG too): one renamed or moved outside the app
      loses it, one deleted and restored has it again.
   5. **Search and filters:** built. A field (Ctrl+F) that acts as it is typed, on the
      prompt as typed, the regions' texts and the file's name: each word must start a
      word of them, so that "cat" does not find "education"; not on the negative
      prompt nor the quality words, which would find nearly all. One model, one LoRA
      (those the images were made with, installed or not, with their counts),
      favourites, other tools (only images whose settings can be read, as approved by
      Guillaume, not every file without our data). They add up and last until the app
      closes. The open image stays in the list whatever is asked, until it is left.
      The data is read in the background and kept in memory (`library::Index`).
   6. **Selection and trash**: built. The selection: a tick on the tiles,
      Ctrl and Shift with a click, Space, Ctrl+A, Escape; a bar with Sheet and Delete.
      What a search hides is no longer selected. Several deleted are one deletion, with
      one Undo. A sheet waits in the line as any job (Guillaume's choice), and leaves
      Create as it is: not in its strip. The trash: an icon beside the search while it
      holds something, the last deleted first, with how long ago; a click ticks one,
      Restore puts those ticked back, and a name taken since is not replaced. What was
      deleted more than 30 days ago is removed at the start, as in the old window. Left
      out: an image of the trash opened large, a search there, a button that empties it.
   7. **Compare**: built, and changed after QA pass 43. Two to four selected images side by
      side, the oldest at the left. One button turns them all over: on their backs all
      their settings, the same one at the same height on each, what is not the same in all
      of them lit (in a prompt, the words). The wheel, a drag and a double click zoom them
      all at the same place of the picture. A heart and Delete for each; without one that
      is deleted it goes on while there are two. Left out: a slider that wipes one over
      the other, a map of the changed pixels, the zoom in the large view (it can take
      `zoom::Zoom`).
   Moved out: "Add to a dataset" to step 8, whose screen shows the dataset; the filter
   "With text" to step 10.
   Seen on Windows by QA pass 43 (build `d828f38`), with about 320 images; what that pass
   changed waits in `qa.md`.
7. **Settings, Models, Import**, in three pieces, one screen each; what each shows is
   proposed to Guillaume first. Import is a simple screen for the import there is today
   (a file, its progress, the result or why not): decided 2026-12-17, in place of one
   designed for the PyTorch import, which comes with the change of engine, after the
   merge (`research_runtime_report.md`). No profiles ("Open decisions"); the preset code
   was removed first (`7cf9ade`).
   1. **Settings:** built. The five folders (images, LoRAs, upscalers, guides,
      detectors: all of them here, Guillaume's choice over a folder per tab of Models),
      each typed or chosen in the system's chooser and opened in Explorer; one that is
      not there is refused with its reason and the one in use stays; a change is made
      at once, with no Save, and the lists are read again. The Python packages of the
      import (light or CUDA), as in the window of before, the change shown in Activity.
      The graphics card and the build. An Undo after a change of the images folder puts
      the image back in the folder it was deleted from. Left out: the LLM folder (with
      Enhance, which has no place yet), the assistant's rows of the prototype, the
      default steps and guidance and the values per model (in `config.json` by hand).
   2. **Models:** built. A tab per kind with its count (Checkpoints, LoRAs, Guides,
      Upscalers; the prototype's, without its profiles and its Add, which is Import's),
      a card for each, the folder each part is read from and Open folder. Checkpoints:
      the family, the day of the import, what its files allow; Use in Create selects it
      and shows Create; those Create's list leaves out are here, faint, with why (a
      family this version does not run, a folder missing); a missing one can be
      forgotten, a second click asking (Guillaume's choice over a removal of the
      folder: nothing on disk is touched). LoRAs: the family, the words or the
      training tags, Use in Create ticks it (not one of the other family, which says
      why); the files of the folder left out, with why. Guides, with the detectors in
      a part under them (Guillaume's choice over a tab of their own). Upscalers: the
      factor, the tags, the description, Use this one. Left out: a removal of a model
      or a guide, a rename, a model's size on disk. The lists are still read on the
      window's thread: a piece of its own after this one, as decided.
   Then the lists read from folders on a thread of their own (`window::DiskWatch`):
   built. The first read stays on the window's thread, before the window is shown
   (Guillaume's choice over a page without its lists for 0.2 s); every look after it
   is the reader's, a tick skipped while one runs, a change of folder read once it
   ends; each read logs its time.
   3. **Import:** built, inside Models behind "Import a model…" (Guillaume's choice over
      an entry of the left rail), Back to the tabs. A .safetensors file chosen in the
      system's chooser (at the folder of the last one, `importDir`), what its header
      says at once; a LoRA or a file that cannot be read refused with why, the LoRA
      folder offered. Import, Cancel; the five steps (four for a ControlNet), the one
      it is in lit, the export's step and count, the checks of the model, the time and
      the importer's last line; the end: in the model list with Use in Create, in the
      guides, the reason and the log's folder, or stopped (what it exported removed,
      as the command does). The run goes on on another screen: Activity has it with
      Cancel (a task of the frame can carry its cancel), a notice tells its end. The
      rules are the command's: one import at a time for an app folder, a re-import
      replacing a model once nothing has it open. Left out: a file dropped on the
      window, a LoRA copied to its folder.
   Seen on Windows by QA pass 44 (build `9142096`); its faults fixed in `0e76f29`, not
   seen there (no pass for now: Guillaume, 2026-12-17); what is left unchecked is in
   `qa.md`.
8. **Train**, in four pieces, one per step of its header (cut on 2026-12-17, decided
   with Guillaume): a port, its rules already headless (`src/train/`, `docs/ui.md`,
   "Train screen"); the prototype's Train is the reference. Each piece has its commands
   in the table (a start, a stop and a removal ask) and its domain tests; what each shows
   is proposed first.
   1. **Images:** built. The header (the four steps, those after Images not offered
      yet; the dataset's chip: the six opened last, Open a folder…, New dataset… made
      beside the dataset opened last, or where the chooser says when none was, Show the
      folder), the grid with a dot per image and a tick on each that has a caption
      (ticked: it goes into the training), the counts, Add images… (the system's
      chooser) and files dropped on the page. "Add to a dataset" on the Library's
      selection, in place of `main`'s Picker page: a dataset of the menu or one chosen,
      the copies without a caption, that dataset then the one open. The folder is read
      again when the screen is shown and when the window comes back to the front.
      `window::DatasetImages`, `TrainScreen.qml`, `DatasetTile.qml`; commands
      train.dataset, .openfolder, .newdataset, .showfolder, .add, .addfiles, .leaveout,
      library.todataset. The SFML grid's geometry is gone from `TrainScreen`.
   2. **Captions:** built. A click on an image of the grid, the header's Captions or
      Next: Captions (the first image without a caption, else the first) open it; the
      header's Images goes back. The image large, its name and "3 of 23", the caption
      and its count of tokens (the trigger word left out), Start from its prompt when
      the file records one (in the field as a change Ctrl+Z takes back), Previous, Next
      without a caption, Next; Page Up and Page Down while typing too (`inText` in the
      table). Written on every way out but Escape (a button or key, a step of the
      header, another screen, another dataset, the app closed), only when changed; an
      empty field takes the caption away; one that cannot be written keeps the image and
      says so. Escape puts back the file's caption, a second goes back to Images. An
      image gone from the folder: back to Images with a notice. Add images… with images
      without a caption: the notice's Caption them. The trigger word's chip waits for
      piece 3, which has the word. `train::Captioning` (`src/train/Captioning`),
      `window::CaptionPage`, `CaptionsStep.qml`; commands train.images, .captions,
      .caption, .captiontext, .previous, .next, .nextwithout, .fromprompt.
   3. **Train:** built. Name (the first free one), trigger word, the model (SDXL; the
      field's, the last training's, Create's or the first) and its original file with
      Choose… (kept per model), It learns, the length; the checks off the window's
      thread, again after a pause in the typing and on Check again, as rows (what
      cannot be passed, what is only said, what is fine), the details on hover; Start
      (asks once more under a taken name), the progress and the time left, Stop (asks),
      in Activity with Stop, a notice at the end; the earlier trainings of the dataset,
      then those of no known dataset, Remove its files and Delete each asking in place
      for 4 seconds. The trigger word and It learns start as the dataset's last
      training had them (Guillaume's choice, from its `run.json`); the trigger word is
      shown on Captions. The card (decided 2026-12-17): the image model given back
      before the checks and the start; while a job runs or waits, the checks read the
      card as it is, Start says why, and the checks run again once the line is empty;
      while a training runs every job is refused with why (`JobQueue::setCardHolder`,
      and each job command's whyNot). An import, a change of the Python packages and a
      training refuse each other. Closing the window stops a training (as before).
      `train::TrainStep` (`src/train/TrainStep`), `window::TrainPage`, `TrainStep.qml`,
      `TrainingRow.qml` (on the components page); commands train.train, .name,
      .trigger, .length, .learns, .model, .checkpoint, .check, .start, .stop,
      .removefiles, .delete.
   4. **Pick the best:** built. The training (the dataset's last with files, a row's
      Pick the best, or the step's menu); the sheet's prompt (the trigger word and a plain
      scene) and seed (777), Make the sheet and Stop, what the images are made with
      (Create's settings on the training's model, else the model's own steps and
      guidance); the sheet is a job of its own kind in the waiting line
      (`train::EpochSheetJob`, decided 2026-12-17): `EpochSheetRunner`'s thread is gone,
      `train::makeEpochSheet` is run by the job worker, so a training refuses it and it
      refuses a training as every job does. The grid of the files, "In use" on the one
      the LoRA list has, a click picks, a double click opens one large (arrows, Escape).
      Use this one (`train::keepEpoch`, the image model given back first) with Undo on
      its notice, which puts back the file the list had; a LoRA there that is none of
      the training's files is asked about in place, with no Undo (Guillaume's agreement).
      Try it in Create (the model, the LoRA ticked, the trigger word in the prompt).
      "Then make the sheet of its files" under Start, on by default and kept in the
      settings (`trainSheetAfter`, Guillaume's agreement; off on `main`). `train::PickStep`
      (`src/train/PickStep`), `window::PickPage`, `PickStep.qml`; commands train.pick,
      .pickrun, .sheetprompt, .sheetseed, .makesheet, .stopsheet, .pickimage, .use,
      .undouse, .tryit, .sheetafter.
   Seen on Windows by QA pass 44 (build `9142096`); its faults fixed in `0e76f29`, not
   seen there (no pass for now: Guillaume, 2026-12-17); what is left unchecked is in
   `qa.md`.
9. **The merge into `main`**, when the Qt window does all the SFML one does: the SFML
   window leaves `main` with it. `docs/ui.md`, `README.md` and `docs/feature_guide.md`
   are written again for the new window by then.
10. **Text** (meme, caption bar, bubble, with three ideas; saving writes a new file,
   keeps the original, and keeps the text editable): taken out of step 5 on 2026-12-15
   at Guillaume's word, as nothing is designed (`roadmap.md`, "Caption: text on an
   image or GIF"). A design round first, then the feature, about two or three of step
   4's pieces. With it, the Library's filter "With text" (from step 6). After the merge: the SFML window has no Text, so the merge does not wait
   for it.

Then the assistant, in the order of `roadmap.md`: the test set, the chat panel, the
visible clicks (need step 3), the online brain (Qt Network), the local brain, its eyes.

To judge with the chat panel, when the assistant makes real chains of presses: the
"Assistant" tag covers for 700 ms what is above the control it names (QA pass 38; left
as built, 2026-12-13). The ways seen: the tag once per chain, then the outlines alone;
the tag on the control's corner; no word at all.
