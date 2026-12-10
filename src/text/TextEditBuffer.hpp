#pragma once
// Editing state of a text field: UTF-8 text, caret, selection and undo history.
// No SFML and no layout knowledge, so the rules are covered by domain_tests;
// the widgets (MultiLineTextArea) only translate events and draw.
//
// Positions are BYTE offsets into text(), always on a character boundary (never
// inside a multi-byte UTF-8 sequence). "Character" here means one code point.
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

// Rules for numeric fields (TextEditBuffer::Accept): true when `text` is, or
// could still become, a value of that kind. The empty text is accepted.
namespace text_input {
// An optional leading '-', then digits only (the seed).
bool signedInteger(std::string_view text);
// Digits with at most one '.' (a LoRA strength).
bool decimal(std::string_view text);
// Hex digits only (a colour).
bool hexDigits(std::string_view text);
} // namespace text_input

class TextEditBuffer {
public:
    // Says whether the whole text is acceptable. See insert().
    using Accept = bool (*)(std::string_view);

    // byteLimit: maximum size of the text in bytes, enforced on insert().
    // accept: optional rule on the text (numeric fields); nullptr = any text.
    explicit TextEditBuffer(int byteLimit = 2000, Accept accept = nullptr);

    // ── State ─────────────────────────────────────────────────────────────────
    const std::string& text() const { return text_; }
    int  caret()  const { return caret_; }
    bool hasSelection() const { return caret_ != anchor_; }
    int  selectionStart() const { return caret_ < anchor_ ? caret_ : anchor_; }
    int  selectionEnd()   const { return caret_ < anchor_ ? anchor_ : caret_; }
    std::string selectedText() const;

    // Replace everything, caret at the end, history CLEARED (a different text
    // was loaded: startup, preset).
    void setText(std::string t);
    // Replace everything as ONE undoable step (an edit made on the user's
    // behalf, e.g. an LLM enhancement: Ctrl+Z brings the old text back).
    void replaceAll(std::string t);

    // ── Caret / selection ─────────────────────────────────────────────────────
    // extend = keep the anchor (Shift held): the selection grows or shrinks.
    // Without extend, Left / Right on a selection collapse to its start / end.
    void setCaret(int pos, bool extend = false);   // snapped to a boundary
    void moveLeft(bool extend = false);
    void moveRight(bool extend = false);
    void moveHome(bool extend = false);
    void moveEnd(bool extend = false);
    void selectAll();
    // Word movement (Ctrl+Left / Right): to the start of the word before the
    // caret / the start of the word after it. A word is a run of letters, digits,
    // '_' and non-ASCII characters; spaces and punctuation separate words.
    void moveWordLeft(bool extend = false);
    void moveWordRight(bool extend = false);
    // Select the word at pos (double-click). On a separator: that run of
    // separators. The caret ends up at the end of the selection.
    void selectWordAt(int pos);

    // ── Edits (each returns true if the text changed) ─────────────────────────
    // Insert at the caret, replacing the selection. The input is sanitised:
    // line breaks and tabs become one space, other control characters and
    // invalid UTF-8 are dropped; what does not fit under the limit is cut at a
    // character boundary. typing = one keystroke: consecutive ones are undone
    // together, word by word.
    // With an Accept rule, a character is kept only if the text is still
    // accepted with it in place, so a paste keeps what fits the rule ("seed:
    // 12 34" gives 1234) and nothing changes when no character is kept. The
    // rule is not asked on erase: it must accept a text with characters removed.
    bool insert(std::string_view utf8, bool typing = false);
    bool backspace();
    bool del();
    // Remove and return the selection ("" when there is none).
    std::string cut();

    bool undo();
    bool redo();
    bool canUndo() const { return !undo_.empty(); }
    bool canRedo() const { return !redo_.empty(); }

    // Byte offset of the character boundary before / after pos.
    int prevBoundary(int pos) const;
    int nextBoundary(int pos) const;

    // What insert() would keep of `raw` (before the limit is applied).
    static std::string sanitize(std::string_view raw);

private:
    struct State { std::string text; int caret; int anchor; };
    enum class Op { None, Typing, Erasing, Other };

    int  size() const { return static_cast<int>(text_.size()); }
    int  snap(int pos) const;
    bool isWordByte(int pos) const;
    void eraseSelection();
    // Save the current state for undo, unless this edit continues the last one.
    void record(Op op, bool newGroup = false);
    void moved() { lastOp_ = Op::None; }

    std::string text_;
    int         caret_  = 0;
    int         anchor_ = 0;     // == caret_ when nothing is selected
    int         limit_;
    Accept      accept_;

    std::vector<State> undo_;
    std::vector<State> redo_;
    Op   lastOp_          = Op::None;
    int  lastCaret_       = -1;  // caret right after the last edit
    bool lastTypedSpace_  = false;

    static constexpr std::size_t kMaxHistory = 200;
};
