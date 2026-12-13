#include "CommandTable.hpp"

#include <algorithm>

namespace command {
namespace {

char lower(char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c; }

std::string lowered(std::string_view text) {
    std::string out(text);
    std::transform(out.begin(), out.end(), out.begin(), lower);
    return out;
}

std::vector<std::string> wordsOf(const std::string& text) {
    std::vector<std::string> words;
    std::size_t at = 0;
    while (at < text.size()) {
        const std::size_t end = std::min(text.find(' ', at), text.size());
        if (end > at) words.push_back(text.substr(at, end - at));
        at = end + 1;
    }
    return words;
}

// 0: the title starts with the text; 1: one of its words does; 2: every word
// typed is in it somewhere; -1: no match.
int rankOf(const std::string& title, const std::string& typed, const std::vector<std::string>& typedWords) {
    for (const std::string& word : typedWords)
        if (title.find(word) == std::string::npos) return -1;
    if (title.starts_with(typed)) return 0;
    for (std::size_t at = title.find(typed); at != std::string::npos; at = title.find(typed, at + 1))
        if (at > 0 && title[at - 1] == ' ') return 1;
    return 2;
}

}  // namespace

std::vector<const Spec*> match(std::string_view typed) {
    const std::vector<std::string> typedWords = wordsOf(lowered(typed));
    // The text as its words with one space between: spaces around it and
    // doubled ones are not part of what was asked.
    std::string text;
    for (const std::string& word : typedWords) text += (text.empty() ? "" : " ") + word;

    std::vector<const Spec*> found[3];
    for (const Spec& spec : kCommands) {
        if (!spec.listed()) continue;
        const int rank = rankOf(lowered(spec.title), text, typedWords);
        if (rank >= 0) found[rank].push_back(&spec);
    }
    std::vector<const Spec*> out = std::move(found[0]);
    out.insert(out.end(), found[1].begin(), found[1].end());
    out.insert(out.end(), found[2].begin(), found[2].end());
    return out;
}

std::string shortcutLabel(std::string_view shortcut) {
    std::string out;
    std::size_t at = 0;
    while (at < shortcut.size()) {
        const std::size_t      end = std::min(shortcut.find('+', at), shortcut.size());
        const std::string_view key = shortcut.substr(at, end - at);
        if (!out.empty()) out += ' ';
        out += key == "Return" ? std::string("↵") : std::string(key);
        at = end + 1;
    }
    return out;
}

Plan planOf(const Spec& spec, Origin origin, std::string_view whyNot, bool screenShown, bool hasValue) {
    Plan plan;
    if (!whyNot.empty()) {
        plan.refused = std::string(whyNot);
        return plan;
    }
    if (spec.takes == Takes::Nothing && hasValue) {
        plan.refused = "It takes no value.";
        return plan;
    }
    if (spec.takes != Takes::Nothing && !hasValue) {
        plan.refused = "It needs a value.";
        return plan;
    }
    if (spec.kind == Kind::Asks && origin == Origin::Assistant) {
        plan.refused = "The assistant does not run it by itself.";
        return plan;
    }
    plan.showScreen = origin != Origin::User && spec.screen != Screen::Any && !screenShown;
    plan.type       = spec.takes == Takes::Typed;
    plan.light      = origin == Origin::Assistant && spec.control && !plan.type;
    return plan;
}

}  // namespace command
