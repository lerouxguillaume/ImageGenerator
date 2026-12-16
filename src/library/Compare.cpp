#include "Compare.hpp"

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <string_view>
#include <utility>

namespace library {
namespace {

using Rows = std::vector<gallery::InfoRow>;

// A row's value as it is compared: the size an enlarged image was generated
// at is the same one without the words that say so.
std::string compared(const gallery::InfoRow& row) {
    constexpr std::string_view kGenerated = ", as generated";
    return row.label == "SIZE" && row.value.ends_with(kGenerated)
               ? row.value.substr(0, row.value.size() - kGenerated.size())
               : row.value;
}

// What a row is of, beside its label: the file of a LoRA, without its
// strength.
std::string thingOf(const gallery::InfoRow& row) {
    return row.label == "LORA" ? row.value.substr(0, row.value.rfind("  ")) : std::string();
}

// The words of a text, each with the spaces before it; a comma is one too, so
// that a word is the same with one after it.
std::vector<std::string> wordsOf(const std::string& text) {
    const auto space = [](char c) { return c == ' ' || c == '\n' || c == '\t' || c == '\r'; };
    std::vector<std::string> words;
    for (std::size_t at = 0; at < text.size();) {
        std::size_t end = at;
        while (end < text.size() && space(text[end])) ++end;
        if (end < text.size() && text[end] == ',') ++end;
        else
            while (end < text.size() && !space(text[end]) && text[end] != ',') ++end;
        words.push_back(text.substr(at, end - at));
        at = end;
    }
    return words;
}

std::string bare(const std::string& word) {
    const auto at = word.find_first_not_of(" \n\t\r");
    return at == std::string::npos ? std::string() : word.substr(at);
}

std::vector<Part> joined(const std::vector<std::string>& words, const std::vector<bool>& shared) {
    std::vector<Part> parts;
    for (std::size_t i = 0; i < words.size(); ++i) {
        if (parts.empty() || parts.back().lit == shared[i]) parts.push_back({"", !shared[i]});
        parts.back().text += words[i];
    }
    return parts;
}

// The longest run of words both have in the same order is what is shared.
void light(const std::string& leftText, const std::string& rightText, Difference& row) {
    // Past this a text is not a prompt: it is given whole, nothing lit.
    constexpr std::size_t kMostWords = 3000;
    const std::vector<std::string> left = wordsOf(leftText), right = wordsOf(rightText);
    if (left.size() > kMostWords || right.size() > kMostWords) {
        row.left.assign(1, {leftText});
        row.right.assign(1, {rightText});
        return;
    }
    std::vector<std::string> a, b;
    for (const std::string& word : left) a.push_back(bare(word));
    for (const std::string& word : right) b.push_back(bare(word));
    // best[i][j]: the longest one of the words from i on and from j on.
    std::vector<std::vector<int>> best(a.size() + 1, std::vector<int>(b.size() + 1, 0));
    for (std::size_t i = a.size(); i-- > 0;)
        for (std::size_t j = b.size(); j-- > 0;)
            best[i][j] = a[i] == b[j] ? best[i + 1][j + 1] + 1 : std::max(best[i + 1][j], best[i][j + 1]);
    std::vector<bool> inLeft(a.size(), false), inRight(b.size(), false);
    for (std::size_t i = 0, j = 0; i < a.size() && j < b.size();) {
        if (a[i] == b[j]) inLeft[i++] = inRight[j++] = true;
        else if (best[i + 1][j] >= best[i][j + 1]) ++i;
        else ++j;
    }
    row.left  = joined(left, inLeft);
    row.right = joined(right, inRight);
}

// The labels of both, in the order of the data: one that only the right has
// comes after the one before it there.
std::vector<std::string> labelsOf(const Rows& left, const Rows& right) {
    std::vector<std::string> labels;
    for (const gallery::InfoRow& row : left)
        if (std::find(labels.begin(), labels.end(), row.label) == labels.end()) labels.push_back(row.label);
    std::size_t after = 0;
    for (const gallery::InfoRow& row : right) {
        auto at = std::find(labels.begin(), labels.end(), row.label);
        if (at == labels.end()) at = labels.insert(labels.begin() + static_cast<std::ptrdiff_t>(after), row.label);
        after = static_cast<std::size_t>(at - labels.begin()) + 1;
    }
    return labels;
}

Rows withLabel(const Rows& rows, const std::string& label) {
    Rows out;
    std::copy_if(rows.begin(), rows.end(), std::back_inserter(out),
                 [&](const gallery::InfoRow& row) { return row.label == label; });
    return out;
}

// The word for a label in the line of what is the same; "" for one that line
// leaves out.
std::string wordFor(const std::string& label) {
    static constexpr std::pair<std::string_view, std::string_view> kWords[] = {
        {"PROMPT", "prompt"},   {"REGION", "regions"}, {"NEGATIVE", "negative prompt"}, {"MODEL", "model"},
        {"SEED", "seed"},       {"STEPS", "steps"},    {"SAMPLER", "sampler"},          {"CFG", "guidance"},
        {"SIZE", "size"},       {"HIRES", "hires"},    {"LORA", "LoRAs"},               {"SOURCE", "source"},
        {"CONTROL", "control"}, {"UPSCALE", "upscale"}, {"DETAIL", "detail"},           {"COLOUR", "colour"}};
    for (const auto& [name, word] : kWords)
        if (label == name) return std::string(word);
    return {};
}

}  // namespace

Comparison compare(const std::optional<Rows>& left, const std::optional<Rows>& right) {
    Comparison out;
    if (!left || !right) {
        // Nothing to tell it from: the data of the one that has some.
        const Rows known = left.value_or(right.value_or(Rows()));
        for (const gallery::InfoRow& row : known) {
            Difference one{row.label, row.block, {}, {}};
            (left ? one.left : one.right).push_back({row.value});
            out.rows.push_back(std::move(one));
        }
        return out;
    }
    std::vector<std::string> same;
    for (const std::string& label : labelsOf(*left, *right)) {
        Rows a = withLabel(*left, label), b = withLabel(*right, label);
        // Those both have go first: what is left is what differs.
        std::erase_if(a, [&b](const gallery::InfoRow& row) {
            const auto twin = std::find_if(b.begin(), b.end(), [&row](const gallery::InfoRow& other) {
                return compared(other) == compared(row);
            });
            if (twin == b.end()) return false;
            b.erase(twin);
            return true;
        });
        if (a.empty() && b.empty()) {
            if (std::string word = wordFor(label); !word.empty()) same.push_back(std::move(word));
            continue;
        }
        for (const gallery::InfoRow& row : a) {
            Difference one{label, row.block, {Part{row.value}}, {}};
            const auto other = std::find_if(b.begin(), b.end(), [&row](const gallery::InfoRow& candidate) {
                return thingOf(candidate) == thingOf(row);
            });
            if (other != b.end()) {
                if (row.block) light(row.value, other->value, one);
                else one.right = {Part{other->value}};
                b.erase(other);
            }
            out.rows.push_back(std::move(one));
        }
        for (const gallery::InfoRow& row : b) out.rows.push_back({label, row.block, {}, {Part{row.value}}});
    }
    if (out.rows.empty()) {
        out.same = "The same settings";
    } else if (!same.empty()) {
        out.same = "Same ";
        for (std::size_t i = 0; i < same.size(); ++i)
            out.same += (i == 0 ? "" : i + 1 == same.size() ? " and " : ", ") + same[i];
    }
    return out;
}

std::string whyNoCompare(std::size_t count) { return count == 2 ? "" : "Select two images."; }

}  // namespace library
