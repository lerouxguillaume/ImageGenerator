#include "PromptChunks.hpp"
#include "PromptBlocks.hpp"
#include "PromptCompiler.hpp"
#include "WeightedPrompt.hpp"
#include "../portraits/ClipTokenizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace prompt_chunks {

namespace {

constexpr std::int64_t kBos = 49406, kEos = 49407, kComma = 267;
// Long enough for any prompt field (2000 characters, six of them).
constexpr int kEncodeAll = 8192;

std::vector<std::int64_t> contentIds(const ClipTokenizer& tok, const std::string& text) {
    const auto ids = tok.encode(text, kEncodeAll);
    std::vector<std::int64_t> out;
    for (std::size_t k = 1; k < ids.size() && ids[k] != kEos; ++k) out.push_back(ids[k]);
    return out;
}

bool isSeparator(char c) { return c == ' ' || c == ',' || c == '\n' || c == '\t'; }

// The prompt split at the word BREAK; the separators next to it are removed.
std::vector<std::string> splitAtBreak(const std::string& s) {
    std::vector<std::string> parts;
    std::size_t start = 0;
    for (std::size_t pos = 0; (pos = s.find("BREAK", pos)) != std::string::npos;) {
        const bool before = pos == 0 || isSeparator(s[pos - 1]);
        const bool after  = pos + 5 == s.size() || isSeparator(s[pos + 5]);
        if (!before || !after) { pos += 5; continue; }
        std::size_t end = pos;
        while (end > start && isSeparator(s[end - 1])) --end;
        parts.push_back(s.substr(start, end - start));
        start = pos + 5;
        while (start < s.size() && isSeparator(s[start])) ++start;
        pos = start;
    }
    parts.push_back(s.substr(start));
    return parts;
}

struct Stream {
    std::vector<std::int64_t> ids;
    std::vector<float>        weights;
};

// The content tokens of one part and the weight of each. The ids are those of
// the whole text; a weight group gives its weight to as many tokens as its own
// text makes (what the text encoder always did).
Stream tokenize(const ClipTokenizer& tok, const std::string& part) {
    const auto segs = WeightedPrompt::parseWeightedPrompt(part);
    Stream s;
    s.ids = contentIds(tok, WeightedPrompt::stripToPlain(segs));
    s.weights.assign(s.ids.size(), 1.0f);
    std::size_t pos = 0;
    for (const auto& seg : segs) {
        const std::size_t n = contentIds(tok, seg.text).size();
        for (std::size_t t = 0; t < n && pos < s.weights.size(); ++t, ++pos) s.weights[pos] = seg.weight;
    }
    return s;
}

Chunk makeChunk(const Stream& s, std::size_t begin, std::size_t end) {
    Chunk c = emptyChunk();
    for (std::size_t i = begin; i < end; ++i) {
        c.ids[1 + i - begin]     = s.ids[i];
        c.weights[1 + i - begin] = s.weights[i];
    }
    return c;
}

int tokenCount(const ClipTokenizer& tok, const std::string& compiled) {
    return static_cast<int>(contentIds(tok, WeightedPrompt::plainText(compiled)).size());
}

} // namespace

Chunk emptyChunk() {
    Chunk c;
    c.ids.assign(kChunkLength, kEos);
    c.ids[0] = kBos;
    c.weights.assign(kChunkLength, 1.0f);
    return c;
}

void padTo(Plan& p, std::size_t chunks) {
    while (p.chunks.size() < chunks) p.chunks.push_back(emptyChunk());
}

Plan plan(const ClipTokenizer& tok, const std::string& prompt, int maxChunks) {
    maxChunks = std::max(maxChunks, 1);
    std::vector<std::string> parts = splitAtBreak(WeightedPrompt::stripAngleBracketTags(prompt));
    if (maxChunks == 1 && parts.size() > 1) {
        // One chunk only: BREAK has nothing to separate.
        std::string joined;
        for (const auto& part : parts) {
            if (part.empty()) continue;
            if (!joined.empty()) joined += ", ";
            joined += part;
        }
        parts = {joined};
    }

    Plan out;
    std::vector<Chunk> all;
    const std::size_t limit = static_cast<std::size_t>(kChunkTokens);
    for (const auto& part : parts) {
        const Stream s = tokenize(tok, part);
        out.tokens += static_cast<int>(s.ids.size());
        // An empty part still is a chunk when it is the whole prompt; an empty
        // part next to a BREAK is not.
        if (s.ids.empty()) { if (parts.size() == 1) all.push_back(emptyChunk()); continue; }
        for (std::size_t begin = 0; begin < s.ids.size();) {
            std::size_t end = std::min(begin + limit, s.ids.size());
            if (end < s.ids.size() && maxChunks > 1) {
                // Over the limit: end the chunk after the last comma nearby.
                const std::size_t floor = end - std::min<std::size_t>(kCommaLookBack, end - begin);
                for (std::size_t k = end; k > floor; --k)
                    if (s.ids[k - 1] == kComma) { end = k; break; }
            }
            all.push_back(makeChunk(s, begin, end));
            if (static_cast<int>(all.size()) > maxChunks) out.dropped += static_cast<int>(end - begin);
            begin = end;
        }
    }
    if (all.empty()) all.push_back(emptyChunk());
    if (static_cast<int>(all.size()) > maxChunks) all.resize(static_cast<std::size_t>(maxChunks));
    out.chunks = std::move(all);
    for (const auto& c : out.chunks)
        for (float w : c.weights)
            if (std::abs(w - 1.0f) >= 1e-4f) out.weighted = true;
    return out;
}

std::string compileBlocks(const ClipTokenizer& tok, const Prompt& p,
                          const std::vector<Token>& extra, ModelType model) {
    Prompt whole = p;
    whole.blocks.clear();
    whole.positive.insert(whole.positive.end(), extra.begin(), extra.end());
    const std::string flat = PromptCompiler::compile(whole, model);
    if (!prompt_blocks::valid(p) || tokenCount(tok, flat) <= kChunkTokens) return flat;

    // The groups to pack: the non-empty blocks in order, then the extra tokens.
    std::vector<std::string> groups;
    for (const auto& text : prompt_blocks::toTexts(p))
        if (!text.empty()) groups.push_back(text);
    if (!extra.empty()) {
        Prompt e;
        e.positive = extra;
        groups.push_back(PromptCompiler::compile(e, model));
    }

    std::string out;
    int used = 0;   // tokens in the chunk being filled
    for (const auto& g : groups) {
        const int n = tokenCount(tok, g);
        if (used > 0 && used + 1 + n > kChunkTokens) { out += " BREAK "; used = 0; }
        else if (used > 0)                           { out += ", "; used += 1; }
        out += g;
        // A group longer than a chunk spills over: count what its last chunk holds.
        used = (used + n) > kChunkTokens ? (used + n) % kChunkTokens : used + n;
    }
    return out;
}

} // namespace prompt_chunks
