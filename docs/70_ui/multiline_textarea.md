# MultiLineTextArea

Custom multi-line text input widget (`src/ui/widgets/MultiLineTextArea.{hpp,cpp}`).

The widget owns layout (word wrap), scrolling, focus and drawing. The text, caret,
selection and undo history live in **`TextEditBuffer`** (`src/ui/TextEditBuffer.{hpp,cpp}`):
headless, no SFML, covered by `domain_tests`. Editing rules belong there, not in the widget.
The one-line fields use the same buffer through `SingleLineTextField` (see `ui_architecture.md`).

---

# Features

- word wrap, scrolling
- caret navigation: arrows, Ctrl+Left / Right (word by word: to the start of the
  previous / next word, as Windows text fields do), Home / End (start / end of the whole
  text)
- selection: Shift + any of those, Ctrl+A, mouse drag, Shift+click, double-click (word);
  drawn as a highlight over the selected text
- clipboard: Ctrl+C (the selection, or the whole field when nothing is selected),
  Ctrl+X (selection only), Ctrl+V; typing or pasting replaces the selection
- undo / redo: Ctrl+Z, Ctrl+Y or Ctrl+Shift+Z (up to 200 steps)
- UTF-8 text: non-ASCII characters can be typed and pasted

A word is a run of letters, digits, `_` and non-ASCII characters; spaces and punctuation
separate words.

Mouse: `handleClick()` takes the left press (caret, Shift+click, double-click within
400 ms at the same spot) and starts a drag; the following `MouseMoved` /
`MouseButtonReleased` are handled by `handleEvent()`, so hosts must keep delegating
those events to the active field. A drag may leave the field: the position is clamped to
the visible lines.

Shift for Shift+click comes from `ui::modifiers::shift()` (`src/ui/ModifierState.hpp`),
shared with `SingleLineTextField`. SFML mouse events carry no modifiers, so `app.cpp`
feeds every event to `ui::modifiers::track()`, which follows Shift from the key events;
a poll of the left / right Shift keys is only the fallback. Do not poll
`sf::Keyboard::isKeyPressed` for Shift in a widget: an injected Shift with no left / right
identity is invisible to it on Windows (QA pass 4, B9).

---

# Rules of the buffer

- Text is UTF-8. Positions are byte offsets, always on a character (code point)
  boundary: the caret, Backspace and Delete move by whole characters.
- `insert()` sanitises its input: line breaks and tabs become one space (`\r\n` is one
  break), other control characters and invalid UTF-8 are dropped. **Enter does nothing**:
  prompts are comma-separated, a line break has no meaning in them.
- The limit is in bytes; an insert that does not fit is cut on a character boundary.
- Undo steps: consecutive typing is one step per word (a space starts a new step),
  consecutive Backspace / Delete are one step, a paste / cut / replace is its own step.
  Moving the caret ends the current step.
- `setText()` loads a different text and **clears** the history (startup, preset).
  `replaceTextUndoable()` replaces the text as one undoable step — used for the LLM
  enhancement result, so Ctrl+Z restores the prompt from before.

---

# Constraints

- Characters missing from the UI font (CJK, emoji with the default fonts) are drawn as
  boxes; the text itself is intact and is what the tokenizer receives.
- All widths (wrapping, caret, selection, click hit-testing) come from one helper,
  `textWidth()`, which decodes UTF-8. Do not measure a byte substring with
  `sf::Text::setString(std::string)`: that reads the bytes as Latin-1.
- The caret is a 1px bar drawn at the measured position, not a character inserted into
  the line.

---

# Rules

- Do NOT manipulate cursor, scroll, or text fields directly — use the public API (`setText`, `replaceTextUndoable`, `setActive`, `handleEvent`, `handleScroll`, `handleClick`)
- Do NOT call `computeLines()` or `drawPromptField()` — those functions no longer exist
- Do NOT render or route clicks to `instructionArea` when `view.promptEnhancerAvailable` is false — the field only exists in the UI when an LLM model is loaded
