#include "Filter.hpp"

#include "ImageList.hpp"

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <string_view>
#include <utility>

namespace library {
namespace {

bool inWord(char c) {
    return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || static_cast<unsigned char>(c) >= 0x80;
}

// Small letters, the accented ones of Western Europe too (UTF-8, U+00C0 to
// U+00DE but the sign of multiplication).
std::string lowered(std::string_view text) {
    std::string out(text);
    for (std::size_t i = 0; i < out.size(); ++i) {
        const auto c = static_cast<unsigned char>(out[i]);
        if (c >= 'A' && c <= 'Z') out[i] = static_cast<char>(c + 0x20);
        if (c != 0xC3 || i + 1 == out.size()) continue;
        ++i;
        const auto next = static_cast<unsigned char>(out[i]);
        if (next >= 0x80 && next <= 0x9E && next != 0x97) out[i] = static_cast<char>(next + 0x20);
    }
    return out;
}

void addWords(std::vector<std::string>& words, std::string_view text) {
    std::string word;
    for (const char c : lowered(text)) {
        if (inWord(c)) {
            word += c;
        } else if (!word.empty()) {
            words.push_back(std::move(word));
            word.clear();
        }
    }
    if (!word.empty()) words.push_back(std::move(word));
}

std::string withoutExtension(const std::string& file) {
    const std::size_t dot = file.rfind('.');
    return dot == std::string::npos || dot == 0 ? file : file.substr(0, dot);
}

void sortOnce(std::vector<std::string>& words) {
    std::sort(words.begin(), words.end());
    words.erase(std::unique(words.begin(), words.end()), words.end());
}

void count(std::vector<Choice>& choices, const Maker& maker, int images) {
    if (maker.key.empty()) return;
    const auto at = std::find_if(choices.begin(), choices.end(),
                                 [&](const Choice& choice) { return choice.maker.key == maker.key; });
    // The name is the newest image's: a model can have been renamed since.
    if (at == choices.end()) choices.push_back({maker, images});
    else at->count += images;
}

void sortByName(std::vector<Choice>& choices) {
    std::sort(choices.begin(), choices.end(), [](const Choice& a, const Choice& b) {
        return std::pair(lowered(a.maker.name), a.maker.key) < std::pair(lowered(b.maker.name), b.maker.key);
    });
}

}  // namespace

Facts factsOf(const std::string& filename, const std::optional<gallery::GenerationRecord>& record) {
    Facts facts;
    addWords(facts.words, withoutExtension(filename));
    if (record) {
        const Prompt& prompt = record->prompt;
        if (prompt.subject) addWords(facts.words, prompt.subject->value);
        for (const Token& token : prompt.positive) addWords(facts.words, token.value);
        // Another tool's image has no typed prompt: its text is the compiled one.
        if (!prompt.subject && prompt.positive.empty()) addWords(facts.words, record->compiledPrompt);
        for (const region::Region& region : record->regions) addWords(facts.words, region.text);

        facts.model.key  = record->modelId.empty() ? record->modelName : record->modelId;
        facts.model.name = record->modelName.empty() ? record->modelId : record->modelName;
        for (const gallery::RecordLora& lora : record->loras) {
            Maker maker{lora.file, withoutExtension(lora.file)};
            if (!maker.key.empty() && std::find(facts.loras.begin(), facts.loras.end(), maker) == facts.loras.end())
                facts.loras.push_back(std::move(maker));
        }
        facts.otherTool = record->otherTool.enabled;
    }
    sortOnce(facts.words);
    return facts;
}

const Facts* Index::find(const gallery::ImageEntry& image) const {
    const auto at = read_.find(image.path);
    return at != read_.end() && at->second.modified == image.modified ? &at->second.facts : nullptr;
}

void Index::put(const gallery::ImageEntry& image, Facts facts) {
    read_.insert_or_assign(image.path, Read{image.modified, std::move(facts)});
}

Images Index::missing(const Images& images) const {
    Images out;
    std::copy_if(images.begin(), images.end(), std::back_inserter(out),
                 [this](const gallery::ImageEntry& image) { return !find(image); });
    return out;
}

void Index::keepOnly(const Images& images) {
    std::set<std::string> paths;
    for (const gallery::ImageEntry& image : images) paths.insert(image.path);
    std::erase_if(read_, [&paths](const auto& read) { return !paths.contains(read.first); });
}

void Filter::search(const std::string& typed) {
    typed_ = typed;
    words_.clear();
    addWords(words_, typed);
}

bool Filter::on() const {
    return !words_.empty() || !model_.key.empty() || !lora_.key.empty() || favourites_ || otherTools_;
}

bool Filter::takes(const std::string& filename, const Facts* facts, bool favourite) const {
    if (favourites_ && !favourite) return false;
    if (!facts) {
        const Facts named = factsOf(filename, std::nullopt);
        return takes(filename, &named, favourite);
    }
    if (otherTools_ && !facts->otherTool) return false;
    if (!model_.key.empty() && facts->model.key != model_.key) return false;
    if (!lora_.key.empty()
        && std::none_of(facts->loras.begin(), facts->loras.end(),
                        [this](const Maker& lora) { return lora.key == lora_.key; }))
        return false;
    // They are sorted: the first not before the word is the one it would start.
    return std::all_of(words_.begin(), words_.end(), [facts](const std::string& word) {
        const auto at = std::lower_bound(facts->words.begin(), facts->words.end(), word);
        return at != facts->words.end() && at->starts_with(word);
    });
}

Images shownOf(const Images& all, const Index& index, const Filter& filter,
               const std::set<std::string>& favourites, const std::string& held) {
    if (!filter.on()) return all;
    Images out;
    std::copy_if(all.begin(), all.end(), std::back_inserter(out), [&](const gallery::ImageEntry& image) {
        return image.filename == held
               || filter.takes(image.filename, index.find(image), favourites.contains(image.filename));
    });
    return out;
}

std::vector<Choice> modelsOf(const Images& all, const Index& index, const Maker& chosen) {
    std::vector<Choice> out;
    for (const gallery::ImageEntry& image : all)
        if (const Facts* facts = index.find(image)) count(out, facts->model, 1);
    count(out, chosen, 0);
    sortByName(out);
    return out;
}

std::vector<Choice> lorasOf(const Images& all, const Index& index, const Maker& chosen) {
    std::vector<Choice> out;
    for (const gallery::ImageEntry& image : all)
        if (const Facts* facts = index.find(image))
            for (const Maker& lora : facts->loras) count(out, lora, 1);
    count(out, chosen, 0);
    sortByName(out);
    return out;
}

std::string countText(std::size_t shown, std::size_t all, bool filtered) {
    return filtered && all > 0 ? std::to_string(shown) + " of " + countText(all) : countText(all);
}

}  // namespace library
