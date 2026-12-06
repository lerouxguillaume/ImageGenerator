#include "EnhancementApply.hpp"

#include "../prompt/PromptCompiler.hpp"
#include "../prompt/PromptMerge.hpp"
#include "../prompt/PromptParser.hpp"

#include <algorithm>
#include <cctype>
#include <string>
#include <vector>

namespace {

// Lower-case words of `text` (letters, digits and non-ASCII bytes).
std::vector<std::string> wordsOf(const std::string& text) {
    std::vector<std::string> words;
    std::string word;
    for (const char c : text) {
        const auto u = static_cast<unsigned char>(c);
        if (u >= 0x80 || std::isalnum(u) != 0) {
            word += u < 0x80 ? static_cast<char>(std::tolower(u)) : c;
        } else if (!word.empty()) {
            words.push_back(std::move(word));
            word.clear();
        }
    }
    if (!word.empty()) words.push_back(std::move(word));
    return words;
}

// Words that say nothing about the subject ("a bowl of ramen with an egg").
bool isSmallWord(const std::string& w) {
    static const char* const kLinkWords[] = {"the", "and", "with", "for", "from", "into",
                                             "onto", "over", "under", "that", "this", "its"};
    if (w.size() < 3) return true;
    for (const char* l : kLinkWords)
        if (w == l) return true;
    return false;
}

} // namespace

namespace llm {

std::optional<PromptTexts> applyEnhancement(const std::string& launchPositive,
                                            const std::string& currentPositive,
                                            const std::string& currentNegative,
                                            const LLMResponse& response,
                                            const std::string& previousRewrite,
                                            const std::vector<std::string>& modelNegatives) {
    if (!response.ok) return std::nullopt;

    const Prompt launch  = PromptParser::parse(launchPositive, {});
    Prompt       current = PromptParser::parse(currentPositive, currentNegative);
    Prompt       rewrite = PromptParser::parse(response.prompt, response.negative_prompt);
    const Prompt previous = PromptParser::parse(previousRewrite, {});
    const Prompt* previousPtr = previousRewrite.empty() ? nullptr : &previous;

    const auto has = [](const std::vector<std::string>& keys, const std::string& key) {
        return std::find(keys.begin(), keys.end(), key) != keys.end();
    };

    // The answer's negatives must be defect tags: not a sentence, not the subject.
    std::vector<std::string> dropped;
    {
        std::vector<std::string> subjectWords;
        if (launch.subject)
            for (auto& w : wordsOf(launch.subject->value))
                if (!isSmallWord(w)) subjectWords.push_back(std::move(w));
        std::erase_if(rewrite.negative, [&](const Token& t) {
            const std::vector<std::string> words = wordsOf(t.value);
            bool drop = static_cast<int>(words.size()) > kMaxNegativeWords;
            for (const auto& w : words)
                if (has(subjectWords, w)) drop = true;
            if (drop) dropped.push_back(t.value);
            return drop;
        });
    }

    // A new prompt: the negatives earlier answers added belong to another picture.
    std::vector<std::string> added = modelNegatives;
    if (!PromptMerge::continuesRewrite(launch, previousPtr)) {
        std::erase_if(current.negative, [&](const Token& t) {
            return has(added, PromptMerge::tokenKey(t.value));
        });
        added.clear();
    }

    // What this answer adds: its negatives that are not in the field already
    // (one the user typed too stays the user's).
    std::vector<std::string> inField;
    inField.reserve(current.negative.size());
    for (const auto& t : current.negative) inField.push_back(PromptMerge::tokenKey(t.value));
    for (const auto& t : rewrite.negative) {
        const std::string key = PromptMerge::tokenKey(t.value);
        if (!key.empty() && !has(inField, key) && !has(added, key)) added.push_back(key);
    }

    const Prompt merged = PromptMerge::mergeRewrite(launch, current, rewrite, previousPtr);
    return PromptTexts{PromptCompiler::compile(merged, ModelType::SDXL),
                       PromptCompiler::compileNegative(merged), std::move(added),
                       std::move(dropped)};
}

} // namespace llm
