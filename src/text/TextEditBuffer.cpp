#include "TextEditBuffer.hpp"

#include <algorithm>
#include <utility>

namespace {

bool isContinuation(char c) { return (static_cast<unsigned char>(c) & 0xC0) == 0x80; }

} // namespace

TextEditBuffer::TextEditBuffer(int byteLimit, Accept accept)
    : limit_(std::max(0, byteLimit)), accept_(accept) {}

namespace text_input {

bool signedInteger(std::string_view text) {
    if (!text.empty() && text.front() == '-') text.remove_prefix(1);
    return std::all_of(text.begin(), text.end(), [](char c) { return c >= '0' && c <= '9'; });
}

bool decimal(std::string_view text) {
    int dots = 0;
    for (char c : text) {
        if (c == '.') { if (++dots > 1) return false; }
        else if (c < '0' || c > '9') return false;
    }
    return true;
}

bool hexDigits(std::string_view text) {
    return std::all_of(text.begin(), text.end(), [](char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
    });
}

} // namespace text_input

// ── UTF-8 ─────────────────────────────────────────────────────────────────────

int TextEditBuffer::prevBoundary(int pos) const {
    pos = std::clamp(pos, 0, size());
    if (pos == 0) return 0;
    --pos;
    while (pos > 0 && isContinuation(text_[static_cast<size_t>(pos)])) --pos;
    return pos;
}

int TextEditBuffer::nextBoundary(int pos) const {
    pos = std::clamp(pos, 0, size());
    if (pos >= size()) return size();
    ++pos;
    while (pos < size() && isContinuation(text_[static_cast<size_t>(pos)])) ++pos;
    return pos;
}

int TextEditBuffer::snap(int pos) const {
    pos = std::clamp(pos, 0, size());
    while (pos > 0 && pos < size() && isContinuation(text_[static_cast<size_t>(pos)])) --pos;
    return pos;
}

std::string TextEditBuffer::sanitize(std::string_view raw) {
    std::string out;
    out.reserve(raw.size());
    const size_t n = raw.size();
    size_t i = 0;
    while (i < n) {
        const auto b = static_cast<unsigned char>(raw[i]);
        if (b < 0x80) {
            if (b == '\r') {
                // "\r\n" is one line break, not two.
                if (i + 1 < n && raw[i + 1] == '\n') ++i;
                out += ' ';
            } else if (b == '\n' || b == '\t') {
                // Breaks separate words: keep a space rather than glue them.
                out += ' ';
            } else if (b >= 32 && b != 127) {
                out += static_cast<char>(b);
            }
            ++i;
            continue;
        }
        const size_t len = (b & 0xE0) == 0xC0 ? 2 : (b & 0xF0) == 0xE0 ? 3
                         : (b & 0xF8) == 0xF0 ? 4 : 0;
        if (len == 0 || i + len > n) { ++i; continue; }
        unsigned long cp = b & (0xFFu >> (len + 1));
        bool ok = true;
        for (size_t k = 1; k < len; ++k) {
            const auto c = static_cast<unsigned char>(raw[i + k]);
            if ((c & 0xC0) != 0x80) { ok = false; break; }
            cp = (cp << 6) | (c & 0x3Fu);
        }
        if (!ok) { ++i; continue; }
        const unsigned long minCp = len == 2 ? 0x80 : len == 3 ? 0x800 : 0x10000;
        const bool valid = cp >= minCp && cp <= 0x10FFFF
                        && !(cp >= 0xD800 && cp <= 0xDFFF)   // surrogates
                        && !(cp >= 0x80 && cp <= 0x9F);      // C1 controls
        if (valid) out.append(raw.substr(i, len));
        i += len;
    }
    return out;
}

// ── State ─────────────────────────────────────────────────────────────────────

std::string TextEditBuffer::selectedText() const {
    return text_.substr(static_cast<size_t>(selectionStart()),
                        static_cast<size_t>(selectionEnd() - selectionStart()));
}

void TextEditBuffer::setText(std::string t) {
    text_   = std::move(t);
    caret_  = anchor_ = size();
    undo_.clear();
    redo_.clear();
    lastOp_ = Op::None;
}

void TextEditBuffer::replaceAll(std::string t) {
    if (t == text_) return;
    record(Op::Other);
    text_      = std::move(t);
    caret_     = anchor_ = size();
    lastCaret_ = caret_;
}

// ── Caret / selection ─────────────────────────────────────────────────────────

void TextEditBuffer::setCaret(int pos, bool extend) {
    caret_ = snap(pos);
    if (!extend) anchor_ = caret_;
    moved();
}

void TextEditBuffer::moveLeft(bool extend) {
    if (!extend && hasSelection()) setCaret(selectionStart());
    else                           setCaret(prevBoundary(caret_), extend);
}

void TextEditBuffer::moveRight(bool extend) {
    if (!extend && hasSelection()) setCaret(selectionEnd());
    else                           setCaret(nextBoundary(caret_), extend);
}

void TextEditBuffer::moveHome(bool extend) { setCaret(0, extend); }
void TextEditBuffer::moveEnd(bool extend)  { setCaret(size(), extend); }

bool TextEditBuffer::isWordByte(int pos) const {
    const auto c = static_cast<unsigned char>(text_[static_cast<size_t>(pos)]);
    return c >= 0x80 || c == '_' || (c >= '0' && c <= '9')
        || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

void TextEditBuffer::moveWordLeft(bool extend) {
    int p = caret_;
    while (p > 0 && !isWordByte(p - 1)) --p;
    while (p > 0 &&  isWordByte(p - 1)) --p;
    setCaret(p, extend);
}

void TextEditBuffer::moveWordRight(bool extend) {
    // To the START of the next word, as Windows text fields do: past the rest
    // of this word, then past the separators after it.
    int p = caret_;
    while (p < size() &&  isWordByte(p)) ++p;
    while (p < size() && !isWordByte(p)) ++p;
    setCaret(p, extend);
}

void TextEditBuffer::selectWordAt(int pos) {
    pos = snap(pos);
    if (text_.empty()) { setCaret(0); return; }
    // At the very end, take the last character's run.
    int at = pos < size() ? pos : prevBoundary(size());
    // Between a word and a separator, a double-click means the word.
    if (!isWordByte(at) && at > 0 && isWordByte(at - 1)) --at;
    const bool word = isWordByte(at);
    int a = at, b = at;
    while (a > 0      && isWordByte(a - 1) == word) --a;
    while (b < size() && isWordByte(b)     == word) ++b;
    anchor_ = snap(a);
    caret_  = snap(b);
    moved();
}

void TextEditBuffer::selectAll() {
    anchor_ = 0;
    caret_  = size();
    moved();
}

// ── Edits ─────────────────────────────────────────────────────────────────────

void TextEditBuffer::eraseSelection() {
    if (!hasSelection()) return;
    const int a = selectionStart();
    text_.erase(static_cast<size_t>(a), static_cast<size_t>(selectionEnd() - a));
    caret_ = anchor_ = a;
}

void TextEditBuffer::record(Op op, bool newGroup) {
    const bool continues = op != Op::Other && op == lastOp_ && !newGroup
                        && caret_ == lastCaret_ && !hasSelection();
    if (!continues) {
        undo_.push_back({text_, caret_, anchor_});
        if (undo_.size() > kMaxHistory) undo_.erase(undo_.begin());
    }
    redo_.clear();
    lastOp_ = op;
}

bool TextEditBuffer::insert(std::string_view utf8, bool typing) {
    std::string s = sanitize(utf8);
    // Room once the selection is gone; cut on a character boundary.
    const int room = limit_ - (size() - (selectionEnd() - selectionStart()));
    if (accept_) {
        // Character by character: keep what leaves the text acceptable.
        const std::string before = text_.substr(0, static_cast<size_t>(selectionStart()));
        const std::string after  = text_.substr(static_cast<size_t>(selectionEnd()));
        std::string kept;
        for (size_t i = 0; i < s.size(); ) {
            size_t n = 1;
            while (i + n < s.size() && isContinuation(s[i + n])) ++n;
            if (static_cast<int>(kept.size() + n) > room) break;
            if (accept_(before + kept + s.substr(i, n) + after)) kept.append(s, i, n);
            i += n;
        }
        s = std::move(kept);
    }
    if (static_cast<int>(s.size()) > room) {
        size_t cut = static_cast<size_t>(std::max(0, room));
        while (cut > 0 && isContinuation(s[cut])) --cut;
        s.resize(cut);
    }
    if (s.empty()) return false;

    // Undo goes word by word: a space after a non-space starts a new step.
    const bool space = s == " ";
    record(typing ? Op::Typing : Op::Other, typing && space && !lastTypedSpace_);
    lastTypedSpace_ = typing && space;

    eraseSelection();
    text_.insert(static_cast<size_t>(caret_), s);
    caret_ += static_cast<int>(s.size());
    anchor_ = lastCaret_ = caret_;
    return true;
}

bool TextEditBuffer::backspace() {
    if (!hasSelection() && caret_ == 0) return false;
    record(Op::Erasing);
    if (hasSelection()) {
        eraseSelection();
    } else {
        const int from = prevBoundary(caret_);
        text_.erase(static_cast<size_t>(from), static_cast<size_t>(caret_ - from));
        caret_ = anchor_ = from;
    }
    lastCaret_ = caret_;
    return true;
}

bool TextEditBuffer::del() {
    if (!hasSelection() && caret_ >= size()) return false;
    record(Op::Erasing);
    if (hasSelection()) {
        eraseSelection();
    } else {
        text_.erase(static_cast<size_t>(caret_),
                    static_cast<size_t>(nextBoundary(caret_) - caret_));
    }
    lastCaret_ = caret_;
    return true;
}

std::string TextEditBuffer::cut() {
    if (!hasSelection()) return {};
    std::string out = selectedText();
    record(Op::Other);
    eraseSelection();
    lastCaret_ = caret_;
    return out;
}

bool TextEditBuffer::undo() {
    if (undo_.empty()) return false;
    redo_.push_back({text_, caret_, anchor_});
    State s = std::move(undo_.back());
    undo_.pop_back();
    text_ = std::move(s.text); caret_ = s.caret; anchor_ = s.anchor;
    lastOp_ = Op::None;
    return true;
}

bool TextEditBuffer::redo() {
    if (redo_.empty()) return false;
    undo_.push_back({text_, caret_, anchor_});
    State s = std::move(redo_.back());
    redo_.pop_back();
    text_ = std::move(s.text); caret_ = s.caret; anchor_ = s.anchor;
    lastOp_ = Op::None;
    return true;
}
