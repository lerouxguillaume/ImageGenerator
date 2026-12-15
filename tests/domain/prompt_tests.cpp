#include "TestSupport.hpp"

#include "prompt/ClipTokenizer.hpp"
#include "sd/core/TextReuse.hpp"
#include "prompt/PromptBlocks.hpp"
#include "prompt/PromptCardCounts.hpp"
#include "prompt/PromptChunks.hpp"
#include "prompt/PromptCompiler.hpp"
#include "prompt/PromptForRun.hpp"
#include "prompt/PromptJson.hpp"
#include "prompt/PromptMerge.hpp"
#include "prompt/PromptParser.hpp"
#include "prompt/PromptTokenCount.hpp"
#include "prompt/WeightedPrompt.hpp"
#include "prompt/WeightLabel.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

// ── CLIP tokenizer ────────────────────────────────────────────────────────────
// Expected ids are the reference CLIP BPE output (openai/clip-vit-large-patch14
// tokenizer) for the shipped vocab.json / merges.txt.
void testTokenizer(const fs::path& modelsDir) {
    const ClipTokenizer tok((modelsDir / "vocab.json").string(),
                            (modelsDir / "merges.txt").string());
    using V = std::vector<int64_t>;
    constexpr int64_t BOS = 49406, EOS = 49407;

    auto ids = tok.encode("a photo of a cat");
    CHECK(ids.size() == 77);
    CHECK(head(ids, 7) == (V{BOS, 320, 1125, 539, 320, 2368, EOS}));
    CHECK(ids.back() == EOS);

    // Case and whitespace are normalised.
    CHECK(tok.encode("  A Photo   of a CAT ") == ids);

    CHECK(head(tok.encode("masterpiece, best quality"), 6) == (V{BOS, 12066, 267, 949, 3027, EOS}));
    // Digits are split one per token.
    CHECK(head(tok.encode("1girl, 8k uhd"), 9) == (V{BOS, 272, 1611, 267, 279, 330, 84, 4414, EOS}));
    // Contractions stay as a single trailing word.
    CHECK(head(tok.encode("don't"), 4) == (V{BOS, 847, 713, EOS}));

    // Empty prompt: BOS + EOS padding.
    // The ids the pipeline really feeds CLIP for a raw prompt string (this is
    // the generate command, which never goes through PromptParser::parse).
    // QA passes 1-3 logged 320 7355 281 7750 ("a knight : nan") for the first one.
    for (const char* raw : {"(a knight:nan)", "(a knight:NaN)", "(a knight:-inf)",
                            "(a knight:1.0)", "(a knight:1.4)", "(a knight)",
                            "a knight <lora:foo:0.8>"}) {
        const auto got = head(tok.encode(WeightedPrompt::plainText(raw)), 4);
        CHECK(got == (V{BOS, 320, 7355, EOS}));
    }
    {
        auto segs = WeightedPrompt::parseWeightedPrompt("(a knight:nan), (castle:1.3)");
        CHECK(segs.size() == 3 && segs[0].text == "a knight" && segs[0].weight == 1.0f
              && segs[2].text == "castle" && segs[2].weight == 1.3f);
        CHECK(WeightedPrompt::anyWeighted(segs));
        CHECK(!WeightedPrompt::anyWeighted(WeightedPrompt::parseWeightedPrompt("(a knight:nan)")));
    }

    auto empty = tok.encode("");
    CHECK(empty.size() == 77 && empty[0] == BOS && empty[1] == EOS);

    // Over-long prompt: truncated to 77 with a terminating EOS, never out of range.
    std::string longPrompt;
    for (int i = 0; i < 400; ++i) longPrompt += "castle, ";
    auto lng = tok.encode(longPrompt);
    CHECK(lng.size() == 77 && lng[0] == BOS && lng[76] == EOS && lng[75] != EOS);

    // Arbitrary bytes (non-ASCII, control chars) must not crash and stay in range.
    auto odd = tok.encode("caf\xc3\xa9 \xe2\x9c\xa8 \x01\x7f (((weird:1.2");
    CHECK(odd.size() == 77);
    for (auto id : odd) CHECK(id >= 0 && id <= EOS);
}

// ── Prompt DSL ────────────────────────────────────────────────────────────────
void testPrompt() {
    auto p = PromptParser::parse("a knight, (red armor:1.3), (castle), plain", "blurry, (ugly:1.5)");
    CHECK(p.subject && p.subject->value == "a knight");
    CHECK(p.positive.size() == 3);
    CHECK(p.positive[0].value == "red armor" && std::abs(p.positive[0].weight - 1.3f) < 1e-4f);
    CHECK(p.positive[1].value == "castle" && std::abs(p.positive[1].weight - 1.1f) < 1e-4f);
    CHECK(p.negative.size() == 2);

    // Round trip.
    CHECK(PromptCompiler::compile(PromptParser::parse("a knight, castle"), ModelType::SDXL)
          == "a knight, castle");
    CHECK(PromptCompiler::compileNegative(p) == "blurry, (ugly:1.5)");

    // Empty / separators only.
    auto e = PromptParser::parse("", "");
    CHECK(!e.subject && e.positive.empty() && e.negative.empty());
    auto commas = PromptParser::parse(" , ,, ", ",");
    CHECK(!commas.subject && commas.positive.empty() && commas.negative.empty());

    // A prompt that says nothing: no word of its own, whatever the negative has.
    CHECK(e.saysNothing() && commas.saysNothing());
    CHECK(PromptParser::parse("   ", "blurry, ugly").saysNothing());
    CHECK(!PromptParser::parse("a knight", "").saysNothing());
    CHECK(!p.saysNothing());

    // Hostile weights are neutralised: never NaN/inf/negative/huge.
    for (const char* s : {"(a:nan)", "(a:inf)", "(a:-5)", "(a:1e30)", "(a:)", "(a:abc)", "(a:99)"}) {
        auto q = PromptParser::parse(s);
        CHECK(q.subject.has_value());
        if (q.subject)
            CHECK(std::isfinite(q.subject->weight) && q.subject->weight >= 0.f && q.subject->weight <= 2.0f);
    }

    // A non-finite weight is dropped, not kept as literal ":nan" prompt text.
    auto nanW = PromptParser::parse("(a knight:nan)");
    CHECK(nanW.subject && nanW.subject->value == "a knight" && nanW.subject->weight == 1.0f);
    for (const char* s : {"(a knight:NaN)", "(a knight:-inf)", "(a knight: Infinity)"}) {
        auto q = PromptParser::parse(s);
        CHECK(q.subject && q.subject->value == "a knight" && q.subject->weight == 1.0f);
    }

    // The pipeline's text encoder splits groups through the same function, so
    // generate --prompt "(a knight:nan)" tokenizes "a knight", not ":nan".
    {
        auto g = PromptParser::splitGroupWeight("a knight:nan");
        CHECK(g.text == "a knight" && g.weight == 1.0f);
        g = PromptParser::splitGroupWeight("a knight:1.4");
        CHECK(g.text == "a knight" && g.weight == 1.4f);
        g = PromptParser::splitGroupWeight("a knight:99");
        CHECK(g.text == "a knight" && g.weight == PromptParser::kMaxTokenWeight);
        g = PromptParser::splitGroupWeight("a knight");
        CHECK(g.text == "a knight" && g.weight == 1.1f);
        g = PromptParser::splitGroupWeight("ratio 16:abc");
        CHECK(g.text == "ratio 16:abc" && g.weight == 1.1f);
    }

    // Unbalanced parentheses do not crash and keep the text.
    auto u = PromptParser::parse("(foo:1.2, bar)), ((");
    CHECK(u.subject.has_value());

    // A long weighted token is not truncated and keeps its closing paren.
    Prompt big;
    big.subject = Token{std::string(900, 'x'), 1.5f};
    const std::string compiled = PromptCompiler::compile(big, ModelType::SD15);
    CHECK(compiled.size() == 900 + std::string("(:1.5)").size());
    CHECK(compiled.back() == ')');

    // Merge: dedup is case/space-insensitive, patch weight wins, subject not duplicated.
    auto base   = PromptParser::parse("knight, castle, Moody Light", "blurry");
    auto patch  = PromptParser::parse("castle, knight, (moody light:1.2), fog", "Blurry, noise");
    auto merged = PromptMerge::merge(base, patch);
    CHECK(merged.subject && merged.subject->value == "castle");
    CHECK(merged.positive.size() == 3);   // knight, moody light, fog — no second "castle"
    for (const auto& t : merged.positive) CHECK(t.value != "castle");
    CHECK(merged.negative.size() == 2);
    // Idempotent: applying the same patch again does not grow the prompt.
    auto again = PromptMerge::merge(merged, patch);
    CHECK(again.positive.size() == merged.positive.size());
    CHECK(again.negative.size() == merged.negative.size());
}

// ── Prompt in blocks ──────────────────────────────────────────────────────────
// The blocks are a cut of the flat token list.
void testPromptBlocks(const fs::path& modelsDir) {
    using prompt_blocks::Texts;
    const Texts texts = {"Mira, (red hair:1.3), green eyes", "leather jacket", "",
                         "rainy cafe, window seat,", "  (soft light)  ", "oil painting"};
    const Prompt p = prompt_blocks::fromTexts(texts, "blurry, (ugly:1.5)");

    // Same string as the classic prompt made of the texts joined in order.
    const std::string joined = prompt_blocks::join(texts);
    CHECK(joined == "Mira, (red hair:1.3), green eyes, leather jacket, rainy cafe, window seat, "
                    "(soft light), oil painting");
    const Prompt classic = PromptParser::parse(joined, "blurry, (ugly:1.5)");
    CHECK(PromptCompiler::compile(p, ModelType::SDXL) == PromptCompiler::compile(classic, ModelType::SDXL));
    CHECK(PromptCompiler::compileNegative(p) == "blurry, (ugly:1.5)");
    CHECK(p.subject && p.subject->value == "Mira" && p.positive.size() == classic.positive.size());

    // The cut: six blocks in order, the empty one with a count of 0.
    CHECK(prompt_blocks::valid(p) && !prompt_blocks::valid(classic));
    CHECK(p.blocks.size() == prompt_blocks::kCount);
    const int counts[] = {3, 1, 0, 2, 1, 1};
    for (std::size_t i = 0; i < p.blocks.size(); ++i)
        CHECK(p.blocks[i].name == prompt_blocks::kNames[i] && p.blocks[i].count == counts[i]);

    // Back to the six texts (weights written as the compiler writes them).
    const Texts back = prompt_blocks::toTexts(p);
    CHECK(back[0] == "Mira, (red hair:1.3), green eyes" && back[1] == "leather jacket" && back[2].empty());
    CHECK(back[3] == "rainy cafe, window seat" && back[4] == "(soft light:1.1)" && back[5] == "oil painting");
    // Stable from there on.
    CHECK(prompt_blocks::toTexts(prompt_blocks::fromTexts(back, "")) == back);

    // The first block may be empty: the subject is then the first token of the
    // first block that has one.
    {
        Texts t; t[3] = "forest, dusk"; t[5] = "watercolor";
        const Prompt q = prompt_blocks::fromTexts(t, "");
        CHECK(q.subject && q.subject->value == "forest" && q.positive.size() == 2);
        CHECK(prompt_blocks::valid(q) && prompt_blocks::toTexts(q) == t);
    }
    // No text at all is still a prompt in blocks (the form is kept by a preset).
    {
        const Prompt q = prompt_blocks::fromTexts(Texts{}, "blurry");
        CHECK(!q.subject && q.positive.empty() && prompt_blocks::valid(q));
        CHECK(prompt_blocks::join(prompt_blocks::toTexts(q)).empty());
    }

    // JSON round trip; a classic prompt keeps the old shape (no "blocks" key).
    {
        const nlohmann::json j = p;
        CHECK(j.contains("blocks") && j["blocks"].size() == prompt_blocks::kCount);
        Prompt r; CHECK(promptFromJsonLenient(j, r) == 0);
        CHECK(prompt_blocks::valid(r) && prompt_blocks::toTexts(r) == back);
        CHECK(!nlohmann::json(classic).contains("blocks"));

        // A reader that ignores the cut sees the classic prompt.
        nlohmann::json old = j; old.erase("blocks");
        Prompt o; CHECK(promptFromJsonLenient(old, o) == 0);
        CHECK(!prompt_blocks::valid(o)
              && PromptCompiler::compile(o, ModelType::SDXL) == PromptCompiler::compile(p, ModelType::SDXL));
    }
    // A cut that does not fit is dropped whole; the tokens stay.
    {
        const auto broken = [&](const nlohmann::json& blocks) {
            nlohmann::json j = p; j["blocks"] = blocks;
            Prompt r; const int skipped = promptFromJsonLenient(j, r);
            return skipped == 1 && r.blocks.empty() && r.positive.size() == p.positive.size();
        };
        using J = nlohmann::json;
        CHECK(broken(J::array({{{"name", "character"}, {"count", 2}}})));              // counts do not add up
        CHECK(broken(J::array({{{"name", "style"}, {"count", 4}}, {{"name", "character"}, {"count", 4}}})));  // order
        CHECK(broken(J::array({{{"name", "mood"}, {"count", 8}}})));                   // unknown name
        CHECK(broken(J::array({{{"name", "scene"}, {"count", 4}}, {{"name", "scene"}, {"count", 4}}})));     // twice
        CHECK(broken(J::array({{{"name", "scene"}, {"count", -1}}, {{"name", "style"}, {"count", 9}}})));
        CHECK(broken(J::array({{{"name", "scene"}, {"count", "8"}}})));                // wrong type
        CHECK(broken("character"));
    }
    // Fewer blocks than six is fine when they are in order and add up.
    {
        nlohmann::json j = classic;
        j["blocks"] = nlohmann::json::array({{{"name", "character"}, {"count", 4}}, {{"name", "style"}, {"count", 4}}});
        Prompt r; CHECK(promptFromJsonLenient(j, r) == 0);
        const Texts t = prompt_blocks::toTexts(r);
        CHECK(t[0] == "Mira, (red hair:1.3), green eyes, leather jacket"
              && t[5] == "rainy cafe, window seat, (soft light:1.1), oil painting" && t[3].empty());
    }

    // A merge changes the token list: its result is a classic prompt.
    CHECK(PromptMerge::merge(p, PromptParser::parse("fog")).blocks.empty());

    // Token count: what CLIP gets, weights and tags removed, no 75-token cut.
    {
        const ClipTokenizer tok((modelsDir / "vocab.json").string(), (modelsDir / "merges.txt").string());
        CHECK(prompt_tokens::count(tok, "") == 0);
        CHECK(prompt_tokens::count(tok, "a photo of a cat") == 5);
        CHECK(prompt_tokens::count(tok, "(a knight:1.4)") == 2);
        CHECK(prompt_tokens::count(tok, "a knight <lora:foo:0.8>") == 2);
        std::string longPrompt;
        for (int i = 0; i < 100; ++i) longPrompt += "castle, ";
        CHECK(prompt_tokens::count(tok, longPrompt) == 200);
    }
}

// ── The PROMPT card's form ────────────────────────────────────────────────────
// Classic or Blocks, and what a switch or a prompt loaded does to the fields
// (prompt_blocks::Form; the panel keeps only the fields and the focus).
void testPromptForm() {
    using prompt_blocks::Fields;
    using prompt_blocks::Form;
    using prompt_blocks::Texts;
    const Texts texts = {"a knight", "plate armour", "", "castle gate", "", "oil painting"};
    const std::string joined = prompt_blocks::join(texts);

    // A round trip without an edit gives the blocks back.
    {
        Form form;
        form.restore(true);
        Fields f{"", texts, "blurry"};
        f = form.switchTo(false, f);
        CHECK(!form.blocks() && f.classic == joined && f.blocks == texts && f.negative == "blurry");
        f = form.switchTo(true, f);
        CHECK(form.blocks() && f.blocks == texts && f.classic == joined);
        // The same form again changes nothing.
        CHECK(form.switchTo(true, f) == f && form.blocks());
    }
    // An edit in between: the whole text goes to the first block.
    {
        Form form;
        form.restore(true);
        Fields f = form.switchTo(false, {"", texts, ""});
        f.classic += ", at night";
        f = form.switchTo(true, f);
        Texts expected{};
        expected[0] = joined + ", at night";
        CHECK(form.blocks() && f.blocks == expected);
    }
    // At start in Classic: nothing typed keeps the (empty) blocks; something typed goes to Character.
    {
        Form form;
        form.restore(false);
        CHECK(form.switchTo(true, Fields{}).blocks == Texts{});
        form.restore(false);
        const Fields f = form.switchTo(true, {"a cat", {}, ""});
        CHECK(f.blocks[0] == "a cat" && f.blocks[1].empty());
    }
    // A prompt with a cut is loaded in Blocks, the classic field holding the
    // same text: a switch to Classic and back keeps the blocks.
    {
        Form form;
        Fields f = form.load(prompt_blocks::fromTexts(texts, "blurry"));
        CHECK(form.blocks() && f.blocks == texts && f.classic == joined && f.negative == "blurry");
        f = form.switchTo(true, form.switchTo(false, f));
        CHECK(f.blocks == texts);
        // Without a cut: Classic, its text compiled, the blocks empty.
        f = form.load(PromptParser::parse("a cat, (night:1.2)", "blurry"));
        CHECK(!form.blocks() && f.classic == "a cat, (night:1.2)" && f.blocks == Texts{} && f.negative == "blurry");
    }
    // A classic prompt loaded forgets the blocks: going back to Blocks puts its text in Character.
    {
        Form form;
        form.load(prompt_blocks::fromTexts(texts, ""));
        Fields f = form.loadClassic(joined, "neg");
        CHECK(!form.blocks() && f.classic == joined && f.blocks == Texts{} && f.negative == "neg");
        f = form.switchTo(true, f);
        CHECK(f.blocks[0] == joined && f.blocks[1].empty());
    }
    // The model's default prompt keeps the form.
    {
        Form form;
        Fields f = form.withPositive({"old", texts, "neg"}, "a portrait");
        CHECK(f.classic == "a portrait" && f.blocks == texts && f.negative == "neg");
        form.restore(true);
        f = form.withPositive({"old", texts, "neg"}, "a portrait");
        CHECK(f.classic == "old" && f.blocks[0] == "a portrait" && f.blocks[1].empty() && f.negative == "neg");
    }
    // A LoRA's word: there as a word of its own, else put at the end.
    {
        Form form;
        const auto with = [&form](const char* text, const char* word) { return form.withWord({text, {}, ""}, word).classic; };
        CHECK(with("", "kael_tw") == "kael_tw" && with("  ", " kael_tw ") == "kael_tw");
        CHECK(with("a knight", "kael_tw") == "a knight, kael_tw");
        CHECK(with("a knight,", "kael_tw") == "a knight, kael_tw" && with("a knight, ", "kael_tw") == "a knight, kael_tw");
        CHECK(with("a knight, (Kael_TW:1.2)", "kael_tw") == "a knight, (Kael_TW:1.2)");
        CHECK(with("a woman", "man") == "a woman, man" && with("man", "man") == "man" && with("a cat", " ") == "a cat");
        CHECK(!form.holds({"a cat", {}, "dog"}, "dog") && !form.holds({"a cat", {}, ""}, ""));
        // In Blocks: looked for in every block, put in the first.
        form.restore(true);
        CHECK(form.holds({"", texts, ""}, "oil painting") && !form.holds({"kael_tw", texts, ""}, "kael_tw"));
        const Fields f = form.withWord({"old", texts, "neg"}, "kael_tw");
        CHECK(f.blocks[0] == "a knight, kael_tw" && f.blocks[1] == texts[1] && f.classic == "old" && f.negative == "neg");
        CHECK(form.withWord(f, "kael_tw") == f);
    }
    CHECK(prompt::countText({12, 1, 0}) == "12 / 225 tokens");
    CHECK(prompt::countText({230, 3, 9}) == "230 tokens: the end is not read");
    // The prompt and the positive text of the fields, in each form.
    {
        Form form;
        const Fields f{"a cat", texts, "blurry"};
        CHECK(form.positiveText(f) == "a cat");
        CHECK(PromptCompiler::compile(form.prompt(f), ModelType::SDXL) == "a cat");
        CHECK(!prompt_blocks::valid(form.prompt(f)));
        form.restore(true);
        CHECK(form.positiveText(f) == joined);
        CHECK(prompt_blocks::valid(form.prompt(f)) && prompt_blocks::toTexts(form.prompt(f)) == texts);
        CHECK(PromptCompiler::compileNegative(form.prompt(f)) == "blurry");
    }
}

// ── Prompt chunks ─────────────────────────────────────────────────────────────
// A long prompt is cut into chunks
// of 75 tokens, each encoded on its own.
void testPromptChunks(const fs::path& modelsDir) {
    const ClipTokenizer tok((modelsDir / "vocab.json").string(), (modelsDir / "merges.txt").string());
    using prompt_chunks::plan;
    constexpr int64_t BOS = 49406, EOS = 49407, COMMA = 267;

    // A prompt that fits: one chunk, the ids the tokenizer always gave.
    {
        const auto p = plan(tok, "a photo of a cat");
        CHECK(p.chunks.size() == 1 && p.tokens == 5 && p.dropped == 0 && !p.weighted);
        CHECK(p.chunks[0].ids == tok.encode("a photo of a cat"));
        CHECK(p.chunks[0].weights == std::vector<float>(77, 1.0f));
        const auto e = plan(tok, "");
        CHECK(e.chunks.size() == 1 && e.tokens == 0 && e.chunks[0].ids == tok.encode(""));
        CHECK(e.chunks[0].ids == prompt_chunks::emptyChunk().ids);
    }
    // Weights go to the tokens of their group; tags are removed.
    {
        const auto p = plan(tok, "(red cape:1.3), a knight <lora:foo:0.8>");
        CHECK(p.weighted && p.chunks.size() == 1 && p.tokens == 5);
        CHECK(p.chunks[0].ids == tok.encode("red cape, a knight"));
        const auto& w = p.chunks[0].weights;
        CHECK(w[0] == 1.0f && w[1] == 1.3f && w[2] == 1.3f && w[3] == 1.0f && w[5] == 1.0f);
    }
    // Longer than a chunk: cut after a comma, nothing lost up to three chunks.
    {
        std::string longPrompt;
        for (int i = 0; i < 100; ++i) longPrompt += "castle, ";      // 200 tokens
        const auto p = plan(tok, longPrompt);
        CHECK(p.tokens == 200 && p.dropped == 0 && p.chunks.size() == 3);
        for (const auto& c : p.chunks) CHECK(c.ids.size() == 77 && c.ids[0] == BOS && c.ids[76] == EOS);
        // 75 would end on "castle": the chunk ends on the comma before, at 74.
        CHECK(p.chunks[0].ids[74] == COMMA && p.chunks[0].ids[75] == EOS);
        CHECK(p.chunks[1].ids[1] == p.chunks[0].ids[1] && p.chunks[1].ids[74] == COMMA);
        CHECK(p.chunks[2].ids[52] == COMMA && p.chunks[2].ids[53] == EOS);   // 200 - 148

        // Past three chunks the end is dropped, and counted.
        const auto big = plan(tok, longPrompt + longPrompt);
        CHECK(big.tokens == 400 && big.chunks.size() == 3 && big.dropped == 400 - 3 * 74);

        // A UNet of 77 tokens only: one chunk, cut at the limit as it always was.
        const auto one = plan(tok, longPrompt, 1);
        CHECK(one.chunks.size() == 1 && one.tokens == 200 && one.dropped == 125);
        CHECK(one.chunks[0].ids == tok.encode(WeightedPrompt::plainText(longPrompt)));
    }
    // No comma nearby: cut at the limit.
    {
        std::string words;
        for (int i = 0; i < 100; ++i) words += "castle ";
        const auto p = plan(tok, words);
        CHECK(p.chunks.size() == 2 && p.chunks[0].ids[75] != EOS && p.chunks[1].ids[25] != EOS
              && p.chunks[1].ids[26] == EOS);
    }
    // A weight group that crosses the cut keeps its weight on both sides.
    {
        std::string filler;
        for (int i = 0; i < 74; ++i) filler += "castle ";
        const auto p = plan(tok, filler + "(red cape:1.3)");
        CHECK(p.chunks.size() == 2 && p.tokens == 76);
        CHECK(p.chunks[0].weights[74] == 1.0f && p.chunks[0].weights[75] == 1.3f);
        CHECK(p.chunks[1].weights[1] == 1.3f && p.chunks[1].weights[2] == 1.0f);
    }
    // BREAK ends a chunk; the separators next to it go; a longer word is text.
    {
        const auto p = plan(tok, "a knight, BREAK, castle");
        CHECK(p.chunks.size() == 2 && p.tokens == 3);
        CHECK(p.chunks[0].ids == tok.encode("a knight") && p.chunks[1].ids == tok.encode("castle"));
        CHECK(plan(tok, "a knight BREAK castle").chunks[1].ids == tok.encode("castle"));
        CHECK(plan(tok, "a knight BREAK").chunks.size() == 1);
        CHECK(plan(tok, "BREAKFAST, a knight").chunks.size() == 1);
        CHECK(plan(tok, "a break, a knight").chunks.size() == 1);
        // One chunk only: BREAK is dropped, the parts are one text.
        const auto one = plan(tok, "a knight BREAK castle", 1);
        CHECK(one.chunks.size() == 1 && one.chunks[0].ids == tok.encode("a knight, castle"));
    }
    // Two prompts are given the same number of chunks.
    {
        auto p = plan(tok, "blurry");
        prompt_chunks::padTo(p, 3);
        CHECK(p.chunks.size() == 3 && p.chunks[2].ids == tok.encode("") && p.tokens == 1);
    }
    // The count shown on the card.
    {
        std::string longPrompt;
        for (int i = 0; i < 100; ++i) longPrompt += "castle, ";
        const auto st = prompt_tokens::stats(tok, longPrompt, prompt_chunks::kMaxChunks);
        CHECK(st.tokens == 200 && st.chunks == 3 && st.dropped == 0);
        CHECK(prompt_tokens::count(tok, "a knight BREAK castle") == 3);   // BREAK is not a token
    }

    // Blocks: whole blocks are packed into chunks, BREAK between the chunks.
    {
        const std::vector<Token> boosters{{"masterpiece", 1.0f}, {"best quality", 1.0f}};
        prompt_blocks::Texts t;
        t[0] = "a knight"; t[3] = "castle courtyard";
        const Prompt small = prompt_blocks::fromTexts(t, "");
        // Everything fits: the plain compiled string.
        CHECK(prompt_chunks::compileBlocks(tok, small, boosters, ModelType::SD15)
              == "a knight, castle courtyard, masterpiece, best quality");
        CHECK(prompt_chunks::compileBlocks(tok, PromptParser::parse("a knight, castle"), {}, ModelType::SD15)
              == "a knight, castle");

        std::string forty;   // 40 tokens
        for (int i = 0; i < 20; ++i) forty += (i ? ", castle" : "castle");
        CHECK(prompt_tokens::count(tok, forty) == 39);
        t[0] = forty; t[1] = "(red cape:1.3)"; t[3] = forty; t[5] = "oil painting";
        const Prompt big = prompt_blocks::fromTexts(t, "");
        const std::string compiled = prompt_chunks::compileBlocks(tok, big, boosters, ModelType::SD15);
        // Character + Outfit fill the first chunk; Scene would cross the limit.
        CHECK(compiled == forty + ", (red cape:1.3) BREAK " + forty + ", oil painting, masterpiece, best quality");
        const auto p = plan(tok, compiled);
        CHECK(p.chunks.size() == 2 && p.dropped == 0 && p.weighted);
        CHECK(p.chunks[0].ids == tok.encode(forty + ", red cape"));
        // The same tokens as the plain string, BREAK aside.
        Prompt flat = big; flat.blocks.clear();
        flat.positive.insert(flat.positive.end(), boosters.begin(), boosters.end());
        CHECK(p.tokens == prompt_tokens::count(tok, PromptCompiler::compile(flat, ModelType::SD15)) - 1);

        // What a run gets (prompt::compileForRun): the boosters added once, BREAK
        // between blocks only with the tokenizer and a prompt in blocks.
        {
            const std::vector<std::string> names{"masterpiece", "best quality"};
            CHECK(prompt::compileForRun(PromptParser::parse("a knight, (castle:1.2), masterpiece"), names, &tok,
                                        ModelType::SD15)
                  == "a knight, (castle:1.2), masterpiece, best quality");
            CHECK(prompt::compileForRun(PromptParser::parse("a knight"), {}, nullptr, ModelType::SDXL) == "a knight");
            CHECK(prompt::compileForRun(big, names, &tok, ModelType::SD15)
                  == forty + ", (red cape:1.3) BREAK " + forty + ", oil painting, masterpiece, best quality");
            // Without the tokenizer: the same tokens, no BREAK.
            CHECK(prompt::compileForRun(big, names, nullptr, ModelType::SD15)
                  == forty + ", (red cape:1.3), " + forty + ", oil painting, masterpiece, best quality");
        }
    }

    // What the PROMPT and REGIONS cards say (prompt::cardCounts).
    {
        const std::vector<std::string> names{"masterpiece", "best quality"};
        const Prompt typed = PromptParser::parse("a knight, (castle:1.2)");
        // The compiled line is the run's text, the same for every family.
        for (const ModelType type : {ModelType::SD15, ModelType::SDXL}) {
            const prompt::CardCounts c = prompt::cardCounts(typed, names, &tok, type, std::nullopt);
            CHECK(c.compiled == prompt::compileForRun(typed, names, &tok, type));
            CHECK(c.compiled == "a knight, (castle:1.2), masterpiece, best quality");
            CHECK(c.prompt.has_value() && !c.regions);
            if (c.prompt) {
                CHECK(c.prompt->tokens == prompt_tokens::count(tok, c.compiled));
                CHECK(c.prompt->chunks == 1 && c.prompt->dropped == 0);
            }
        }
        // Without the tokenizer files: the text, no count.
        {
            region::Card card;
            card.texts[0] = "a cat";
            const prompt::CardCounts c = prompt::cardCounts(typed, names, nullptr, ModelType::SDXL, card);
            CHECK(c.compiled == "a knight, (castle:1.2), masterpiece, best quality" && !c.prompt && !c.regions);
        }
        // The REGIONS card: the longest of its texts with the prompt after it,
        // each text compiled like the prompt.
        {
            region::Card card;
            card.layout   = region::Layout::Columns2;
            card.texts[0] = "a cat";
            card.texts[1] = "a very large brown dog, ( wet fur : 1.3 ), running on the beach";
            const prompt::CardCounts c = prompt::cardCounts(typed, names, &tok, ModelType::SDXL, card);
            const region::Card compiled = prompt::compiledCard(card, ModelType::SDXL);
            CHECK(compiled.layout == card.layout && compiled.texts[0] == "a cat");
            CHECK(compiled.texts[1] == PromptCompiler::compile(PromptParser::parse(card.texts[1]), ModelType::SDXL));
            int longest = -1;
            for (const region::Region& r : region::fromCard(compiled))
                longest = std::max(longest, prompt_tokens::count(tok, region::textOf(c.compiled, r)));
            CHECK(c.regions.has_value() && longest > 0);
            const int regionTokens = c.regions.value_or(prompt_tokens::Stats{-1, 0, 0}).tokens;
            const int promptTokens = c.prompt.value_or(prompt_tokens::Stats{-1, 0, 0}).tokens;
            CHECK(regionTokens == longest && promptTokens > 0 && regionTokens > promptTokens);
            // A card with no text has no region: no count.
            CHECK(!prompt::cardCounts(typed, names, &tok, ModelType::SDXL, region::Card{}).regions);
        }
    }
}

// The weight a chip shows after its text.
void testWeightLabel() {
    using prompt_chips::weightLabel;
    const std::string x = "\xc3\x97";             // ×
    CHECK(weightLabel(1.0f).empty());
    CHECK(weightLabel(1.005f).empty());           // within 0.01 of 1: no label
    CHECK(weightLabel(1.25f) == " 1.25" + x);     // was "1.2" (QA pass 14)
    CHECK(weightLabel(1.05f) == " 1.05" + x);     // was "1"
    CHECK(weightLabel(1.3f)  == " 1.3" + x);
    CHECK(weightLabel(1.5f)  == " 1.5" + x);
    CHECK(weightLabel(0.85f) == " 0.85" + x);
    CHECK(weightLabel(2.0f)  == " 2" + x);
    CHECK(weightLabel(0.5f)  == " 0.5" + x);
}

// What a run does about its text: the prompts of the last run are not encoded
// again, and on SDXL the text encoders leave the card once the text is there.
void testTextReuse() {
    using sd::KeptText;
    using sd::TextStepState;
    using sd::planTextStep;

    KeptText kept;                               // nothing kept yet
    CHECK(!kept.matches("", ""));
    CHECK(!kept.matches("a cat", "blurry"));
    kept.valid    = true;
    kept.prompt   = "a cat";
    kept.negative = "blurry";
    CHECK(kept.matches("a cat", "blurry"));
    CHECK(!kept.matches("a cat ", "blurry"));    // the text as typed, no trimming
    CHECK(!kept.matches("a cat", ""));
    CHECK(!kept.matches("blurry", "a cat"));

    // First SDXL run after a load (CUDA): encode, then release.
    {
        const auto s = planTextStep(KeptText{}, "a cat", "blurry", TextStepState{false, true, true, false});
        CHECK(!s.reuse && !s.reload && s.release);
    }
    // The same prompts again, encoders released: nothing is loaded or encoded.
    {
        const auto s = planTextStep(kept, "a cat", "blurry", TextStepState{true, true, true, false});
        CHECK(s.reuse && !s.reload && s.release);
    }
    // The same with a ControlNet: the encoders are not brought back for it.
    {
        const auto s = planTextStep(kept, "a cat", "blurry", TextStepState{true, true, true, true});
        CHECK(s.reuse && !s.reload && s.release);
    }
    // Another prompt, or another negative prompt: loaded again, then released.
    {
        const auto s = planTextStep(kept, "a dog", "blurry", TextStepState{true, true, true, false});
        CHECK(!s.reuse && s.reload && s.release);
        const auto n = planTextStep(kept, "a cat", "", TextStepState{true, true, true, false});
        CHECK(!n.reuse && n.reload && n.release);
    }
    // Another prompt with the encoders still there: no load.
    {
        const auto s = planTextStep(kept, "a dog", "blurry", TextStepState{false, true, true, false});
        CHECK(!s.reuse && !s.reload && s.release);
    }
    // SD 1.5: the encoder never leaves, the kept text is still used.
    {
        const auto s = planTextStep(kept, "a cat", "blurry", TextStepState{false, false, true, true});
        CHECK(s.reuse && !s.reload && !s.release);
        const auto o = planTextStep(kept, "a dog", "blurry", TextStepState{false, false, true, false});
        CHECK(!o.reuse && !o.reload && !o.release);
    }
    // SDXL with the encoders not on the card (DirectML, CPU): they stay,
    // except for a ControlNet, as before.
    {
        const auto plain = planTextStep(kept, "a dog", "blurry", TextStepState{false, true, false, false});
        CHECK(!plain.reuse && !plain.reload && !plain.release);
        const auto control = planTextStep(kept, "a dog", "blurry", TextStepState{false, true, false, true});
        CHECK(!control.reload && control.release);
        const auto after = planTextStep(kept, "a bird", "blurry", TextStepState{true, true, false, false});
        CHECK(after.reload && !after.release);
    }
}
