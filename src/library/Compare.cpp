#include "Compare.hpp"

#include <algorithm>
#include <cstddef>
#include <string_view>
#include <utility>

namespace library {
namespace {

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

// A long text of one image in words, and which of them all the others have.
struct Words {
    std::vector<std::string> words;
    std::vector<bool>        shared;
};

// Lets go, on both sides, of what is not in the longest run of words the two
// have in the same order.
void keepShared(Words& left, Words& right) {
    std::vector<std::string> a, b;
    for (const std::string& word : left.words) a.push_back(bare(word));
    for (const std::string& word : right.words) b.push_back(bare(word));
    // best[i][j]: the longest one of the words from i on and from j on.
    std::vector<std::vector<int>> best(a.size() + 1, std::vector<int>(b.size() + 1, 0));
    for (std::size_t i = a.size(); i-- > 0;)
        for (std::size_t j = b.size(); j-- > 0;)
            best[i][j] = a[i] == b[j] ? best[i + 1][j + 1] + 1 : std::max(best[i + 1][j], best[i][j + 1]);
    std::size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i] == b[j]) ++i, ++j;
        else if (best[i + 1][j] >= best[i][j + 1]) left.shared[i++] = false;
        else right.shared[j++] = false;
    }
    while (i < a.size()) left.shared[i++] = false;
    while (j < b.size()) right.shared[j++] = false;
}

// The same long text in each image that has it, the words lit that one of the
// others does not have.
std::vector<std::vector<Part>> lightWords(const std::vector<std::string>& texts) {
    // Past this a text is not a prompt: they are given whole, nothing lit.
    constexpr std::size_t kMostWords = 3000;
    std::vector<Words> all;
    for (const std::string& text : texts) {
        std::vector<std::string> words = wordsOf(text);
        const std::size_t        count = words.size();
        all.push_back({std::move(words), std::vector<bool>(count, true)});
    }
    const bool most = std::any_of(all.begin(), all.end(), [](const Words& one) { return one.words.size() > kMostWords; });
    for (std::size_t i = 0; i < all.size() && !most; ++i)
        for (std::size_t j = i + 1; j < all.size(); ++j) keepShared(all[i], all[j]);
    std::vector<std::vector<Part>> out;
    for (const Words& one : all) {
        std::vector<Part>& parts = out.emplace_back();
        for (std::size_t i = 0; i < one.words.size(); ++i) {
            if (parts.empty() || parts.back().lit == one.shared[i]) parts.push_back({"", !one.shared[i]});
            parts.back().text += one.words[i];
        }
    }
    return out;
}

// The labels of all, in the order of the data: one that only a later image has
// comes after the one before it there.
std::vector<std::string> labelsOf(const std::vector<std::optional<InfoRows>>& images) {
    std::vector<std::string> labels;
    for (const std::optional<InfoRows>& rows : images) {
        std::size_t after = 0;
        for (const gallery::InfoRow& row : rows.value_or(InfoRows())) {
            auto at = std::find(labels.begin(), labels.end(), row.label);
            if (at == labels.end()) at = labels.insert(labels.begin() + static_cast<std::ptrdiff_t>(after), row.label);
            after = std::max(after, static_cast<std::size_t>(at - labels.begin()) + 1);
        }
    }
    return labels;
}

// What each image has of one thing; nullptr for one that does not.
using Line = std::vector<const gallery::InfoRow*>;

// The rows of one label, those of the same thing on one line. The same value
// goes first: what is left is paired by its name, then by its order.
std::vector<Line> linesOf(const std::vector<std::optional<InfoRows>>& images, const std::string& label) {
    std::vector<Line> lines;
    const auto        has = [](const Line& line, const auto& same) {
        return std::any_of(line.begin(), line.end(),
                           [&same](const gallery::InfoRow* row) { return row && same(*row); });
    };
    for (std::size_t image = 0; image < images.size(); ++image) {
        if (!images[image]) continue;
        std::vector<const gallery::InfoRow*> left;
        for (const gallery::InfoRow& row : *images[image])
            if (row.label == label) left.push_back(&row);
        const auto place = [&](const auto& alike) {
            std::erase_if(left, [&](const gallery::InfoRow* row) {
                const auto line = std::find_if(lines.begin(), lines.end(), [&](const Line& candidate) {
                    return !candidate[image] && has(candidate, [&](const gallery::InfoRow& other) {
                        return alike(*row, other);
                    });
                });
                if (line == lines.end()) return false;
                (*line)[image] = row;
                return true;
            });
        };
        place([](const gallery::InfoRow& a, const gallery::InfoRow& b) { return compared(a) == compared(b); });
        place([](const gallery::InfoRow& a, const gallery::InfoRow& b) { return thingOf(a) == thingOf(b); });
        for (const gallery::InfoRow* row : left) {
            lines.emplace_back(images.size(), nullptr);
            lines.back()[image] = row;
        }
    }
    return lines;
}

}  // namespace

std::vector<ComparedRow> compare(const std::vector<std::optional<InfoRows>>& images) {
    std::vector<ComparedRow> out;
    for (const std::string& label : labelsOf(images)) {
        for (const Line& line : linesOf(images, label)) {
            const gallery::InfoRow& first = **std::find_if(line.begin(), line.end(), [](const auto* row) { return row; });
            ComparedRow row{label, first.block, false, std::vector<std::vector<Part>>(images.size())};
            for (std::size_t i = 0; i < images.size(); ++i)
                if (images[i] && (!line[i] || compared(*line[i]) != compared(first))) row.differs = true;
            std::vector<std::string> texts;
            bool                     missing = false;   // an image does not have it at all
            for (std::size_t i = 0; i < images.size(); ++i) {
                if (line[i]) texts.push_back(line[i]->value);
                else if (images[i]) missing = true;
            }
            std::vector<std::vector<Part>> lit;
            if (row.differs && row.block && !missing) lit = lightWords(texts);
            else
                for (std::string& text : texts) lit.push_back({Part{std::move(text), row.differs}});
            auto next = lit.begin();
            for (std::size_t i = 0; i < images.size(); ++i)
                if (line[i]) row.sides[i] = std::move(*next++);
            out.push_back(std::move(row));
        }
    }
    return out;
}

std::string whyNoCompare(std::size_t count) {
    return count >= 2 && count <= kMostCompared ? "" : "Select two to four images.";
}

}  // namespace library
