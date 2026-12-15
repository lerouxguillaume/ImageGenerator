#include "PromptBlocks.hpp"
#include "PromptCompiler.hpp"
#include "PromptParser.hpp"

#include <algorithm>
#include <cctype>

namespace prompt_blocks {

namespace {

int indexOfName(const std::string& name) {
    for (std::size_t i = 0; i < kCount; ++i)
        if (name == kNames[i]) return static_cast<int>(i);
    return -1;
}

std::string trimmed(const std::string& s) {
    auto b = s.begin(), e = s.end();
    while (b != e && std::isspace(static_cast<unsigned char>(*b))) ++b;
    while (e != b && std::isspace(static_cast<unsigned char>(*(e - 1)))) --e;
    // A block text ending with a comma must not leave ", ," in the joined text.
    while (e != b && (*(e - 1) == ',' || std::isspace(static_cast<unsigned char>(*(e - 1))))) --e;
    return {b, e};
}

} // namespace

Prompt fromTexts(const Texts& texts, const std::string& negative) {
    Prompt out;
    out.negative = PromptParser::parse({}, negative).negative;

    std::vector<Token> all;
    for (std::size_t i = 0; i < kCount; ++i) {
        const Prompt part = PromptParser::parse(texts[i]);
        int n = 0;
        if (part.subject) { all.push_back(*part.subject); ++n; }
        for (const auto& t : part.positive) { all.push_back(t); ++n; }
        out.blocks.push_back({kNames[i], n});
    }
    if (!all.empty()) {
        out.subject = all.front();
        out.positive.assign(all.begin() + 1, all.end());
    }
    return out;
}

bool valid(const Prompt& p) {
    if (p.blocks.empty()) return false;
    int last = -1;
    std::size_t total = 0;
    for (const auto& b : p.blocks) {
        const int idx = indexOfName(b.name);
        if (idx <= last || b.count < 0) return false;   // unknown, repeated or out of order
        last = idx;
        total += static_cast<std::size_t>(b.count);
    }
    return total == (p.subject ? 1u : 0u) + p.positive.size();
}

Texts toTexts(const Prompt& p) {
    Texts texts;
    if (!valid(p)) return texts;

    std::vector<Token> all;
    if (p.subject) all.push_back(*p.subject);
    all.insert(all.end(), p.positive.begin(), p.positive.end());

    std::size_t at = 0;
    for (const auto& b : p.blocks) {
        Prompt part;
        part.positive.assign(all.begin() + static_cast<std::ptrdiff_t>(at),
                             all.begin() + static_cast<std::ptrdiff_t>(at + static_cast<std::size_t>(b.count)));
        at += static_cast<std::size_t>(b.count);
        texts[static_cast<std::size_t>(indexOfName(b.name))] =
            PromptCompiler::compile(part, ModelType::SDXL);
    }
    return texts;
}

std::string join(const Texts& texts) {
    std::string out;
    for (const auto& raw : texts) {
        const std::string t = trimmed(raw);
        if (t.empty()) continue;
        if (!out.empty()) out += ", ";
        out += t;
    }
    return out;
}

} // namespace prompt_blocks

namespace prompt_blocks {

Prompt Form::prompt(const Fields& f) const {
    return blocks_ ? fromTexts(f.blocks, f.negative) : PromptParser::parse(f.classic, f.negative);
}

std::string Form::positiveText(const Fields& f) const {
    return blocks_ ? join(f.blocks) : f.classic;
}

Fields Form::switchTo(bool blocks, Fields current) {
    if (blocks == blocks_) return current;
    if (blocks) {
        if (current.classic != joinedAtSwitch_) {
            current.blocks    = {};
            current.blocks[0] = current.classic;
        }
    } else {
        joinedAtSwitch_  = join(current.blocks);
        current.classic  = joinedAtSwitch_;
    }
    blocks_ = blocks;
    return current;
}

Fields Form::load(const Prompt& p) {
    // Without a cut: the classic text it compiles to (neutral, no model
    // boosters; the compiler applies the model at generation time).
    if (!valid(p)) return loadClassic(PromptCompiler::compile(p, ModelType::SDXL), PromptCompiler::compileNegative(p));
    Fields f;
    f.blocks        = toTexts(p);
    joinedAtSwitch_ = join(f.blocks);
    f.classic       = joinedAtSwitch_;
    f.negative      = PromptCompiler::compileNegative(p);
    blocks_         = true;
    return f;
}

Fields Form::loadClassic(const std::string& positive, const std::string& negative) {
    joinedAtSwitch_.clear();
    blocks_ = false;
    return {positive, {}, negative};
}

Fields Form::withPositive(Fields current, const std::string& positive) const {
    if (!blocks_) {
        current.classic = positive;
        return current;
    }
    current.blocks    = {};
    current.blocks[0] = positive;
    return current;
}

namespace {

std::string lowered(std::string_view text) {
    std::string out(text);
    std::transform(out.begin(), out.end(), out.begin(),
                   [](char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c; });
    return out;
}

// A letter of a word, for where one ends: every byte of an accented letter is.
bool ofWord(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_'
           || static_cast<unsigned char>(c) >= 0x80;
}

bool hasWord(const std::string& text, const std::string& word) {
    for (std::size_t at = text.find(word); at != std::string::npos; at = text.find(word, at + 1)) {
        const std::size_t end = at + word.size();
        if ((at == 0 || !ofWord(text[at - 1])) && (end == text.size() || !ofWord(text[end]))) return true;
    }
    return false;
}

} // namespace

bool Form::holds(const Fields& f, std::string_view word) const {
    const std::string asked = lowered(trimmed(std::string(word)));
    if (asked.empty()) return false;
    if (!blocks_) return hasWord(lowered(f.classic), asked);
    return std::any_of(f.blocks.begin(), f.blocks.end(),
                       [&](const std::string& text) { return hasWord(lowered(text), asked); });
}

Fields Form::withWord(Fields current, std::string_view word) const {
    const std::string added = trimmed(std::string(word));
    if (added.empty() || holds(current, added)) return current;
    std::string& text = blocks_ ? current.blocks[0] : current.classic;
    const std::size_t last = text.find_last_not_of(" \t\r\n");
    if (last == std::string::npos) text = added;
    else if (text[last] == ',') text += (last + 1 == text.size() ? " " : "") + added;
    else text += ", " + added;
    return current;
}

} // namespace prompt_blocks
