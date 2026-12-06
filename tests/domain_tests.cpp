// Headless regression tests for domain logic — no SFML window, no ONNX model.
// Run with:  ctest --test-dir build   (or ./build/domain_tests <models dir>)
#include "config/AppConfig.hpp"
#include "import/SafetensorsInspector.hpp"
#include "config/JsonFileIO.hpp"
#include "gallery/ImageMetadata.hpp"
#include "gallery/OutputGallery.hpp"
#include "gallery/RecordSummary.hpp"
#include "gallery/WorkQueue.hpp"
#include "controllers/DialogTask.hpp"
#include "platform/ZenityCommand.hpp"
#include "gpu/GpuMemory.hpp"
#include "headless/HeadlessArgs.hpp"
#include "inpaint/InpaintMask.hpp"
#include "inpaint/MaskCanvas.hpp"
#include "sd/GenerationParams.hpp"
#include "import/ImportPlan.hpp"
#include "import/ImportedModelRegistry.hpp"
#include "lora/LoraCatalog.hpp"
#include "import/ModelImporter.hpp"
#include "import/PythonEnvManager.hpp"
#include "import/Subprocess.hpp"
#include "llm/EnhancementApply.hpp"
#include "llm/LlmAnswer.hpp"
#include "llm/NullPromptEnhancer.hpp"
#include "managers/Logger.hpp"
#include "ui/TextEditBuffer.hpp"
#include "upscale/UpscalePlan.hpp"
#include "sd/ClipTokenizer.hpp"
#include "sd/OnnxTextLength.hpp"
#include "sd/OnnxControlInputs.hpp"
#include "sd/ControlNetInfo.hpp"
#include "controlnet/ControlNetCatalog.hpp"
#include "controlnet/ControlImageSpec.hpp"
#include "controlnet/ControlJson.hpp"
#include "detail/DetailPlan.hpp"
#include "detect/DetectorCatalog.hpp"
#include "detect/DepthFit.hpp"
#include "detect/ImageFit.hpp"
#include "detect/PoseDrawing.hpp"
#include "detect/PoseJson.hpp"
#include "detect/PoseLayout.hpp"
#include "detect/SimccDecode.hpp"
#include "detect/YoloxDecode.hpp"
#include "sd/SdLoraMatch.hpp"
#include "sd/SdModelConfig.hpp"
#include "sd/SdOnnxPatcher.hpp"
#include "sd/SdSafetensors.hpp"
#include "sd/SdScheduler.hpp"
#include "sd/TextReuse.hpp"
#include "presets/PresetManager.hpp"
#include "prompt/PromptBlocks.hpp"
#include "prompt/PromptChunks.hpp"
#include "prompt/PromptCompiler.hpp"
#include "prompt/PromptJson.hpp"
#include "prompt/PromptMerge.hpp"
#include "sd/SdNoise.hpp"
#include "sd/SdSampler.hpp"
#include "size/ImageSize.hpp"
#include "preview/LatentPreview.hpp"
#include "prompt/PromptParser.hpp"
#include "prompt/PromptTokenCount.hpp"
#include "prompt/WeightedPrompt.hpp"
#include "prompt/WeightLabel.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <signal.h>
#include <sys/types.h>
#endif

namespace fs = std::filesystem;

static int g_failed = 0;
static int g_checks = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            ++g_failed;                                                          \
            std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << "  " #cond "\n"; \
        }                                                                        \
    } while (0)

template <typename F>
static bool throws(F&& f) {
    try { f(); } catch (const std::exception&) { return true; }
    return false;
}

static std::vector<int64_t> head(const std::vector<int64_t>& v, size_t n) {
    return {v.begin(), v.begin() + static_cast<std::ptrdiff_t>(std::min(n, v.size()))};
}

// ── CLIP tokenizer ────────────────────────────────────────────────────────────
// Expected ids are the reference CLIP BPE output (openai/clip-vit-large-patch14
// tokenizer) for the shipped vocab.json / merges.txt.
static void testTokenizer(const fs::path& modelsDir) {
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
    // the --headless-generate path, which never goes through PromptParser::parse).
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
static void testPrompt() {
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
    // --headless-generate "(a knight:nan)" tokenizes "a knight", not ":nan".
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
// docs/85_prompt/prompt_dsl.md: the blocks are a cut of the flat token list.
static void testPromptBlocks(const fs::path& modelsDir) {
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

// ── Prompt chunks ─────────────────────────────────────────────────────────────
// docs/10_pipeline/pipeline_orchestration.md: a long prompt is cut into chunks
// of 75 tokens, each encoded on its own.
static void testPromptChunks(const fs::path& modelsDir) {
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
    }
}

// ── Noise generator ───────────────────────────────────────────────────────────
// Inpainting masks: soft edge outside the painted area, hard latent mask, the
// two blends (docs/10_pipeline/inpainting.md).
static void testInpaintMask() {
    CHECK(inpaint::featherRadius(512, 512) == 8);
    CHECK(inpaint::featherRadius(1024, 1024) == 16);
    CHECK(inpaint::featherRadius(1024, 512) == 8);
    CHECK(inpaint::featherRadius(64, 64) == 4);

    // A 64x64 mask with a painted square from (24,24) to (39,39).
    const int w = 64, h = 64;
    std::vector<std::uint8_t> grey(static_cast<size_t>(w) * h, 0);
    for (int y = 24; y < 40; ++y)
        for (int x = 24; x < 40; ++x) grey[static_cast<size_t>(y) * w + x] = 255;
    grey[0] = 127;   // mid-grey and below: not painted
    const auto mask = inpaint::fromGrey(grey.data(), w, h);
    auto at = [&](const std::vector<float>& m, int x, int y) { return m[static_cast<size_t>(y) * w + x]; };
    CHECK(at(mask, 24, 24) == 1.0f && at(mask, 23, 24) == 0.0f && at(mask, 0, 0) == 0.0f);
    CHECK(!inpaint::isEmpty(mask));
    CHECK(inpaint::isEmpty(std::vector<float>(16, 0.0f)));

    // Soft edge of 4 px: the painted area stays at 1, the value falls outside
    // it over those 4 px, and is 0 beyond.
    const auto soft = inpaint::feather(mask, w, h, 4);
    bool paintedKept = true, monotone = true;
    for (int y = 24; y < 40; ++y)
        for (int x = 24; x < 40; ++x) paintedKept = paintedKept && at(soft, x, y) == 1.0f;
    CHECK(paintedKept);
    for (int x = 16; x < 24; ++x) monotone = monotone && at(soft, x, 32) <= at(soft, x + 1, 32);
    CHECK(monotone);
    CHECK(at(soft, 22, 32) > 0.0f && at(soft, 22, 32) < 1.0f);
    CHECK(at(soft, 19, 32) == 0.0f && at(soft, 44, 32) == 0.0f && at(soft, 32, 19) == 0.0f);
    bool inRange = true;
    for (float v : soft) inRange = inRange && v >= 0.0f && v <= 1.0f;
    CHECK(inRange);
    // No soft edge asked: the mask as it is. A mask painted to the border works.
    CHECK(inpaint::feather(mask, w, h, 0) == mask);
    const auto full = inpaint::feather(std::vector<float>(static_cast<size_t>(w) * h, 1.0f), w, h, 4);
    CHECK(std::all_of(full.begin(), full.end(), [](float v) { return v == 1.0f; }));

    // Latent mask: 8x8 cells, 1 as soon as one pixel of the cell is touched by
    // the soft edge. The square covers cells 3..4; its edge reaches cells 2 and 5.
    const auto lat = inpaint::toLatent(soft, w, h);
    CHECK(lat.size() == 64);
    auto cell = [&](int cx, int cy) { return lat[static_cast<size_t>(cy) * 8 + cx]; };
    CHECK(cell(3, 3) == 1.0f && cell(4, 4) == 1.0f);
    CHECK(cell(2, 3) == 1.0f && cell(5, 4) == 1.0f);
    CHECK(cell(0, 0) == 0.0f && cell(7, 7) == 0.0f && cell(1, 3) == 0.0f && cell(6, 3) == 0.0f);

    // keepOutside: 2 channels of 4 cells, cells 1 and 2 are regenerated.
    {
        const std::vector<float> m{0, 1, 1, 0};
        std::vector<float> x{10, 11, 12, 13, 20, 21, 22, 23};
        const std::vector<float> src{1, 1, 1, 1, 2, 2, 2, 2};
        const std::vector<float> noise{0.5f, 0.5f, 0.5f, 0.5f, -1, -1, -1, -1};
        inpaint::keepOutside(x, src, noise, 2.0f, m, 2);
        CHECK((x == std::vector<float>{2, 11, 12, 2, 0, 21, 22, 0}));
        inpaint::keepOutside(x, src, noise, 0.0f, m, 2);   // last step: the source itself
        CHECK((x == std::vector<float>{1, 11, 12, 1, 2, 21, 22, 2}));
    }

    // pasteBack: 3 pixels of 3 channels; kept, half and half, regenerated.
    {
        std::vector<std::uint8_t> gen{200, 200, 200, 200, 100, 0, 9, 8, 7};
        const std::vector<std::uint8_t> src{10, 20, 30, 100, 200, 101, 1, 2, 3};
        inpaint::pasteBack(gen.data(), src.data(), {0.0f, 0.5f, 1.0f}, 3, 1, 3);
        CHECK((gen == std::vector<std::uint8_t>{10, 20, 30, 150, 150, 51, 9, 8, 7}));
    }
}

// Inpainting: the painted area filled from the colours around it.
static void testMaskFill() {
    const int w = 32, h = 24;
    const auto at = [&](int x, int y) { return static_cast<size_t>(y) * w + x; };
    std::vector<float> mask(static_cast<size_t>(w) * h, 0.0f);
    for (int y = 6; y < 18; ++y)
        for (int x = 10; x < 22; ++x) mask[at(x, y)] = 1.0f;

    // Nothing painted: nothing changes.
    {
        std::vector<std::uint8_t> img(mask.size());
        for (size_t i = 0; i < img.size(); ++i) img[i] = static_cast<std::uint8_t>(i * 7);
        const auto before = img;
        inpaint::fillFromSurroundings(img.data(), std::vector<float>(mask.size(), 0.0f), w, h, 1);
        CHECK(img == before);
    }
    // A plain image with something else under the mask: the area becomes plain.
    {
        std::vector<std::uint8_t> img(mask.size(), 80);
        for (size_t i = 0; i < img.size(); ++i)
            if (mask[i] > 0.0f) img[i] = 255;
        inpaint::fillFromSurroundings(img.data(), mask, w, h, 1);
        CHECK(std::all_of(img.begin(), img.end(), [](std::uint8_t v) { return v == 80; }));
    }
    // Dark on the left, light on the right: the area goes from one to the
    // other, stays between the two, and the pixels outside are not touched.
    {
        std::vector<std::uint8_t> img(mask.size());
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) img[at(x, y)] = x < w / 2 ? 20 : 220;
        const auto before = img;
        inpaint::fillFromSurroundings(img.data(), mask, w, h, 1);
        bool outsideSame = true, between = true;
        for (size_t i = 0; i < img.size(); ++i) {
            if (mask[i] <= 0.0f) outsideSame = outsideSame && img[i] == before[i];
            else                 between     = between && img[i] >= 20 && img[i] <= 220;
        }
        CHECK(outsideSame);
        CHECK(between);
        CHECK(img[at(10, 12)] < img[at(21, 12)]);      // left edge of the area darker than its right edge
        CHECK(img[at(10, 12)] < 120 && img[at(21, 12)] > 120);
        CHECK(img[at(15, 12)] != before[at(15, 12)]);  // the middle is no longer one of the two
    }
    // Three channels, each filled from its own.
    {
        std::vector<std::uint8_t> img(mask.size() * 3);
        for (size_t i = 0; i < mask.size(); ++i) {
            const bool in = mask[i] > 0.0f;
            img[i * 3] = in ? 0 : 10; img[i * 3 + 1] = in ? 0 : 100; img[i * 3 + 2] = in ? 0 : 200;
        }
        inpaint::fillFromSurroundings(img.data(), mask, w, h, 3);
        bool ok = true;
        for (size_t i = 0; i < mask.size(); ++i)
            ok = ok && img[i * 3] == 10 && img[i * 3 + 1] == 100 && img[i * 3 + 2] == 200;
        CHECK(ok);
    }
    // Painted all over: mid-grey. An odd size goes through the same halving.
    {
        std::vector<std::uint8_t> img(7 * 5, 3);
        inpaint::fillFromSurroundings(img.data(), std::vector<float>(7 * 5, 1.0f), 7, 5, 1);
        CHECK(std::all_of(img.begin(), img.end(), [](std::uint8_t v) { return v == 128; }));
        std::vector<std::uint8_t> one(7 * 5, 60);
        std::vector<float> hole(7 * 5, 0.0f);
        hole[17] = 1.0f; one[17] = 255;
        inpaint::fillFromSurroundings(one.data(), hole, 7, 5, 1);
        CHECK(one[17] == 60);
    }

    // The setting on the command line and in the generation data.
    CHECK(headless::maskFillOf("original") == MaskFill::Original);
    CHECK(headless::maskFillOf("surroundings") == MaskFill::Surroundings);
    CHECK(throws([] { headless::maskFillOf("noise"); }));
    gallery::GenerationRecord r;
    r.img2img.enabled = true; r.img2img.inpaint = true; r.img2img.source = "a.png"; r.img2img.fill = "surroundings";
    const auto back = gallery::recordFromJson(gallery::recordToJson(r));
    CHECK(back && back->img2img.inpaint && back->img2img.fill == "surroundings");
    {
        GenerationParams p;
        headless::applyRecord(r, p);
        CHECK(p.maskFill == MaskFill::Surroundings);
    }
    bool rowSaysIt = false;
    for (const auto& row : gallery::summarize(r, true))
        if (row.label == "SOURCE") rowSaysIt = row.value.find("inpainted over its surroundings") != std::string::npos;
    CHECK(rowSaysIt);
    r.img2img.fill.clear();                      // the source as it was: nothing more is said or written
    CHECK(gallery::recordToJson(r).find("fill") == std::string::npos);
    {
        GenerationParams p;
        headless::applyRecord(r, p);
        CHECK(p.maskFill == MaskFill::Original);
    }
}

// The steps a run does, as the progress bar counts them: an Edit or an
// inpainting run starts partway down, hires adds its own.
// The size of an image: what a family takes, the named sizes, the size of an
// Edit, the ceiling of the SDXL hires pass (docs/10_pipeline/image_size.md).
static void testImageSize() {
    using namespace imagesize;
    const ModelType sd = ModelType::SD15, xl = ModelType::SDXL;

    // Nothing asked: the family's own. One side asked: the other is the family's.
    CHECK((effective({0, 0}, sd) == Size{512, 512}));
    CHECK((effective({0, 0}, xl) == Size{1024, 1024}));
    CHECK((effective({768, 0}, sd) == Size{768, 512}));

    // Multiples of 64, to the nearest; sides kept within the family's.
    CHECK((snap({600, 500}, sd) == Size{576, 512}));
    CHECK((snap({608, 500}, sd) == Size{640, 512}));
    CHECK((snap({100, 512}, sd) == Size{256, 512}));
    CHECK((snap({300, 300}, xl) == Size{512, 512}));
    CHECK((snap({4000, 512}, xl) == Size{2048, 512}));
    // A size that can be run is not changed.
    for (ModelType t : {sd, xl})
        for (const NamedSize& n : named(t)) {
            CHECK(snap(n.size, t) == n.size);
            CHECK(n.size.w % kStep == 0 && n.size.h % kStep == 0);
        }
    // Too many pixels: both sides go down, the ratio is kept as far as the
    // rounding allows, and the result is within the count.
    CHECK((snap({1024, 1024}, sd) == Size{1024, 1024}));
    CHECK((snap({2048, 2048}, xl) == Size{1216, 1216}));
    CHECK((snap({1536, 1024}, xl) == Size{1536, 1024}));
    for (int w = 64; w <= 4096; w += 192)
        for (int h = 64; h <= 4096; h += 320)
            for (ModelType t : {sd, xl}) {
                const Size   s = snap({w, h}, t);
                const Limits l = limits(t);
                CHECK(s.w % kStep == 0 && s.h % kStep == 0);
                CHECK(s.w >= l.minSide && s.h >= l.minSide && s.w <= l.maxSide && s.h <= l.maxSide);
                CHECK(s.pixels() <= l.maxPixels);
                CHECK(snap(s, t) == s);
            }

    // The named sizes: the same names in both families, Square first and the
    // family's own; 0 is Square too.
    CHECK(namedIndex({0, 0}, sd) == 0 && namedIndex({512, 512}, sd) == 0);
    CHECK(namedIndex({1024, 1024}, xl) == 0);
    CHECK(namedIndex({512, 768}, sd) == 1 && namedIndex({832, 1216}, xl) == 1);
    CHECK(namedIndex({640, 640}, sd) == -1);
    for (int i = 0; i < kNamedCount; ++i)
        CHECK(std::string(named(sd)[static_cast<size_t>(i)].name) == named(xl)[static_cast<size_t>(i)].name);

    // A change of model: a named size follows its name, any other size stays.
    CHECK((fitFamily({512, 768}, xl) == Size{832, 1216}));
    CHECK((fitFamily({1344, 768}, sd) == Size{768, 448}));
    CHECK((fitFamily({512, 512}, xl) == Size{1024, 1024}));
    CHECK((fitFamily({832, 1216}, xl) == Size{832, 1216}));
    CHECK((fitFamily({640, 640}, xl) == Size{640, 640}));
    CHECK((fitFamily({0, 0}, xl) == Size{0, 0}));

    // An Edit: the source's size when it can be run, else its ratio.
    CHECK((forSource(512, 768, sd) == Size{512, 768}));
    CHECK((forSource(768, 768, sd) == Size{768, 768}));
    CHECK((forSource(2048, 2048, sd) == Size{1024, 1024}));
    CHECK((forSource(4096, 2048, sd) == Size{1024, 512}));
    CHECK((forSource(1536, 1536, xl) == Size{1216, 1216}));
    CHECK((forSource(1000, 1500, sd) == Size{704, 1024}));
    CHECK((forSource(200, 100, sd) == Size{512, 256}));
    CHECK((forSource(0, 0, xl) == Size{1024, 1024}));

    // Hires: SDXL stops at the pixels of 1536 x 1536; SD 1.5 has no ceiling.
    CHECK(hiresScaleAllowed({1024, 1024}, 1.5f, xl) == 1.5f);
    CHECK(hiresScaleAllowed({1024, 1024}, 1.2f, xl) == 1.2f);
    CHECK(hiresScaleAllowed({1216, 832}, 1.5f, xl) == 1.5f);
    const float large = hiresScaleAllowed({1536, 1024}, 1.5f, xl);
    CHECK(large > 1.22f && large < 1.23f);
    CHECK(hiresScaleAllowed({1024, 1024}, 2.0f, sd) == 2.0f);
    CHECK(hiresScaleAllowed({1536, 1536}, 0.5f, xl) == 1.0f);
}

// Live preview: the latent of a step as a small picture, and the slot the
// window picks it up from (docs/10_pipeline/live_preview.md).
static void testLatentPreview() {
    using namespace preview;
    // One pixel per cell, opaque; a latent of zeros is mid grey on SD 1.5.
    const int w = 3, h = 2;
    std::vector<float> latent(static_cast<size_t>(4 * w * h), 0.f);
    Frame f = toFrame(latent, w, h, ModelType::SD15);
    CHECK(f.w == w && f.h == h && f.rgba.size() == static_cast<size_t>(w * h * 4));
    CHECK(f.rgba[0] == 128 && f.rgba[1] == 128 && f.rgba[2] == 128 && f.rgba[3] == 255);

    // The first channel carries the lightness in both families: more of it in
    // one cell makes that pixel lighter, and no other pixel changes.
    for (ModelType type : {ModelType::SD15, ModelType::SDXL}) {
        const Frame flat = toFrame(latent, w, h, type);
        std::vector<float> lit = latent;
        lit[4] = 2.f;                                  // channel 0, cell (1, 1)
        const Frame one = toFrame(lit, w, h, type);
        for (int i = 0; i < w * h; ++i)
            for (int c = 0; c < 3; ++c) {
                const size_t k = static_cast<size_t>(i * 4 + c);
                if (i == 4) CHECK(one.rgba[k] > flat.rgba[k]);
                else        CHECK(one.rgba[k] == flat.rgba[k]);
            }
    }
    // Values out of range are kept in range; one that is not a number is black.
    std::vector<float> wild = latent;
    wild[0] = 1000.f;
    wild[1] = -1000.f;
    wild[2] = std::nanf("");
    f = toFrame(wild, w, h, ModelType::SD15);
    CHECK(f.rgba[0] == 255 && f.rgba[4] == 0 && f.rgba[8] == 0 && f.rgba[11] == 255);
    // A latent that is not 4 planes of w x h gives no frame.
    CHECK(toFrame(latent, w + 1, h, ModelType::SD15).empty());
    CHECK(toFrame({}, 0, 0, ModelType::SDXL).empty());

    // The slot: a frame is given once; a newer one replaces one not picked up;
    // clear() is itself something to pick up (there is nothing to show now).
    Slot slot;
    unsigned seen = 0;
    Frame got;
    CHECK(!slot.take(got, seen));
    slot.put(toFrame(latent, w, h, ModelType::SD15));
    slot.put(toFrame(wild, w, h, ModelType::SD15));
    CHECK(slot.take(got, seen) && got.rgba[0] == 255);
    CHECK(!slot.take(got, seen));
    slot.clear();
    CHECK(slot.take(got, seen) && got.empty());
}

// The samplers: names, the Normal noise levels, and one step of each
// (docs/10_pipeline/scheduler.md).
static void testSamplers() {
    using namespace sd;
    // Ids go to files and come back; the label is the one other tools write.
    for (Sampler s : kSamplers)
        CHECK(samplerFromId(samplerId(s)) == s);
    for (NoiseSchedule s : kSchedules)
        CHECK(scheduleFromId(scheduleId(s)) == s);
    CHECK(std::size(kSamplers) == static_cast<size_t>(kSamplerCount)
          && std::size(kSchedules) == static_cast<size_t>(kScheduleCount));
    CHECK(samplerFromId("lcm") == Sampler::Lcm && scheduleFromId("sgm_uniform") == NoiseSchedule::SgmUniform);
    CHECK(samplerLabel(Sampler::Euler, NoiseSchedule::SgmUniform) == "Euler SGM Uniform");
    CHECK(samplerLabel(Sampler::Lcm, NoiseSchedule::Normal) == "LCM");
    CHECK(!samplerFromId("") && !samplerFromId("Euler") && !scheduleFromId("exponential"));
    CHECK(samplerLabel(Sampler::DpmPp2M, NoiseSchedule::Karras) == "DPM++ 2M Karras");
    CHECK(samplerLabel(Sampler::EulerA, NoiseSchedule::Normal) == "Euler a");
    CHECK(samplerLabel(Sampler::Euler, NoiseSchedule::Karras) == "Euler Karras");

    // Normal: from the highest level of the model down, each lower than the
    // one before, then 0. Its ends are those of the Karras levels; in between
    // it stays higher (Karras spends more steps at the low levels).
    const auto ab = buildAlphasCumprod(1000, 0.00085f, 0.012f);
    const auto normal = buildNormalSchedule(ab, 20);
    const auto karras = buildKarrasSchedule(ab, 20);
    CHECK(normal.size() == 21 && normal.back() == 0.0f);
    for (size_t i = 0; i + 1 < normal.size(); ++i) CHECK(normal[i] > normal[i + 1]);
    CHECK(std::abs(normal[0] - karras[0]) < 1e-3f && std::abs(normal[19] - karras[19]) < 1e-4f);
    CHECK(normal[10] > karras[10]);
    CHECK(std::abs(normal[0] - 14.6146f) < 1e-2f);
    CHECK(buildNormalSchedule(ab, 1).size() == 2 && buildNormalSchedule(ab, 0).size() == 2);
    CHECK(std::isfinite(buildNormalSchedule(ab, 1)[0]));
    CHECK(buildSchedule(NoiseSchedule::Normal, ab, 7) == buildNormalSchedule(ab, 7));
    CHECK(buildSchedule(NoiseSchedule::Karras, ab, 7) == buildKarrasSchedule(ab, 7));

    // SGM uniform: the same highest level, each lower than the one before,
    // then 0; its last level before 0 is well above Normal's (the lowest mark
    // is left out). Four steps are the timesteps 999, 749.25, 499.5, 249.75.
    const auto sgm = buildSgmUniformSchedule(ab, 4);
    CHECK(sgm.size() == 5 && sgm.back() == 0.0f && std::abs(sgm[0] - normal[0]) < 1e-3f);
    for (size_t i = 0; i + 1 < sgm.size(); ++i) CHECK(sgm[i] > sgm[i + 1]);
    CHECK(sgm[3] > 10.0f * buildNormalSchedule(ab, 4)[3]);
    CHECK(sigmaToTimestep(sgm[1], ab) == 749 && sigmaToTimestep(sgm[2], ab) == 500
          && sigmaToTimestep(sgm[3], ab) == 250);
    CHECK(buildSgmUniformSchedule(ab, 1).size() == 2 && buildSgmUniformSchedule(ab, 0).size() == 2);
    CHECK(buildSchedule(NoiseSchedule::SgmUniform, ab, 7) == buildSgmUniformSchedule(ab, 7));

    // One step. x = clean + sigma * noise; a model that knows the clean image
    // exactly (denoised == clean) must be led to clean + sigmaNext * noise by
    // Euler and by DPM++ 2M, and to the clean image itself by the last step.
    const std::vector<float> clean{0.5f, -1.0f, 2.0f, 0.0f};
    const std::vector<float> eps{1.0f, -0.5f, 0.25f, 2.0f};
    auto noisy = [&](float sigma) {
        std::vector<float> x(clean.size());
        for (size_t i = 0; i < x.size(); ++i) x[i] = clean[i] + sigma * eps[i];
        return x;
    };
    auto close = [](const std::vector<float>& a, const std::vector<float>& b) {
        for (size_t i = 0; i < a.size(); ++i) if (std::abs(a[i] - b[i]) > 1e-4f) return false;
        return a.size() == b.size();
    };
    int draws = 0;
    const std::function<float()> noNoise = [&] { ++draws; return 0.0f; };
    for (Sampler s : {Sampler::Euler, Sampler::DpmPp2M}) {
        SamplerState state;
        std::vector<float> x = noisy(8.0f);
        samplerStep(s, x, clean, 8.0f, 3.0f, state, noNoise);
        CHECK(close(x, noisy(3.0f)));
        samplerStep(s, x, clean, 3.0f, 1.0f, state, noNoise);   // DPM++ 2M: its second-order step
        CHECK(close(x, noisy(1.0f)));
        samplerStep(s, x, clean, 1.0f, 0.0f, state, noNoise);
        CHECK(close(x, clean));
    }
    CHECK(draws == 0);   // neither of them draws noise

    // Euler a: one draw per value on a step that is not the last, none on the
    // last, which ends on the clean image. With no noise drawn it goes lower
    // than the next level (the noise is what brings it back up to it).
    {
        SamplerState state;
        std::vector<float> x = noisy(8.0f);
        samplerStep(Sampler::EulerA, x, clean, 8.0f, 3.0f, state, noNoise);
        CHECK(draws == static_cast<int>(clean.size()));
        const float up   = std::sqrt(9.0f * (64.0f - 9.0f) / 64.0f);
        const float down = std::sqrt(9.0f - up * up);
        CHECK(down < 3.0f && close(x, noisy(down)));
        // The noise added has the size that brings the level back to 3.
        std::vector<float> y = noisy(8.0f);
        samplerStep(Sampler::EulerA, y, clean, 8.0f, 3.0f, state, [] { return 1.0f; });
        for (size_t i = 0; i < y.size(); ++i) CHECK(std::abs(y[i] - (x[i] + up)) < 1e-4f);
        draws = 0;
        samplerStep(Sampler::EulerA, x, clean, down, 0.0f, state, noNoise);
        CHECK(draws == 0 && close(x, clean));
    }

    // LCM: the clean estimate plus fresh noise at the next level, whatever x
    // was; one draw per value, none on the last step, which gives the estimate.
    {
        SamplerState state;
        std::vector<float> x = noisy(8.0f);
        draws = 0;
        samplerStep(Sampler::Lcm, x, clean, 8.0f, 3.0f, state, [&] { ++draws; return 0.5f; });
        CHECK(draws == static_cast<int>(clean.size()));
        for (size_t i = 0; i < x.size(); ++i) CHECK(std::abs(x[i] - (clean[i] + 1.5f)) < 1e-5f);
        samplerStep(Sampler::Lcm, x, clean, 3.0f, 0.0f, state, noNoise);
        CHECK(draws == static_cast<int>(clean.size()) && x == clean);
    }
}

static void testRunStepCount() {
    GenerationParams p;
    p.numSteps = 25;
    CHECK(p.baseStartStep() == 0 && p.baseSteps() == 25 && p.totalDenoiseSteps() == 25);
    p.strength = 0.75f;                          // no source image: strength is not used
    CHECK(p.baseSteps() == 25);
    p.initImagePath = "source.png";
    CHECK(p.baseStartStep() == 6 && p.baseSteps() == 19 && p.totalDenoiseSteps() == 19);
    p.strength = 0.0f;                           // one step is always done
    CHECK(p.baseStartStep() == 24 && p.baseSteps() == 1);
    p.strength = 1.0f;
    CHECK(p.baseSteps() == 25);
    p.strength = 0.5f;
    p.hires.enabled  = true;
    p.hires.strength = 0.5f;
    CHECK(p.baseSteps() == 13 && p.totalDenoiseSteps() == 13 + p.hiresExtraSteps());
}

// The command line of the headless modes: a flag with two names, the seed
// counted from an image's, the settings taken from an image's data.
static void testHeadlessArgs() {
    using namespace headless;
    const auto args = [](std::vector<std::string> words) {
        return words;
    };
    const auto argvOf = [](std::vector<std::string>& words) {
        std::vector<char*> v;
        for (auto& w : words) v.push_back(w.data());
        return v;
    };
    const std::initializer_list<std::string_view> outNames = {"--out", "--output"};
    {
        // A flag that makes no sense twice: the second one used to be dropped.
        auto w = args({"app", "--headless", "--lora", "a.safetensors", "--seed", "1", "--lora", "b.safetensors"});
        auto v = argvOf(w);
        const int n = static_cast<int>(v.size());
        CHECK(argCount(n, v.data(), "--lora") == 2 && argCount(n, v.data(), "--seed") == 1);
        CHECK(argCount(n, v.data(), "--mask") == 0);
        CHECK(throws([&] { requireAtMostOnce(n, v.data(), "--lora", "one LoRA"); }));
        CHECK(!throws([&] { requireAtMostOnce(n, v.data(), "--seed", "one seed"); }));
        CHECK(!throws([&] { requireAtMostOnce(n, v.data(), "--mask", "one mask"); }));
        try { requireAtMostOnce(n, v.data(), "--lora", "the headless run takes one LoRA"); }
        catch (const std::invalid_argument& e) {
            CHECK(std::string(e.what()) == "--lora is given 2 times: the headless run takes one LoRA");
        }
    }
    {
        auto w = args({"app", "--headless-upscale", "--input", "a.png", "--output", "b.png"});
        auto v = argvOf(w);
        const int n = static_cast<int>(v.size());
        CHECK(std::string(argValueAny(n, v.data(), {"--in", "--input"}, "")) == "a.png");
        CHECK(std::string(argValueAny(n, v.data(), outNames, "")) == "b.png");
        CHECK(hasFlag(n, v.data(), "--headless-upscale") && !hasFlag(n, v.data(), "--in"));
    }
    {
        auto w = args({"app", "--in", "a.png", "--out", "b.png"});
        auto v = argvOf(w);
        const int n = static_cast<int>(v.size());
        CHECK(std::string(argValueAny(n, v.data(), {"--in", "--input"}, "")) == "a.png");
        CHECK(std::string(argValueAny(n, v.data(), outNames, "")) == "b.png");
        CHECK(argValueAny(n, v.data(), {"--mask", "--masks"}) == nullptr);
        CHECK(std::string(argValueAny(n, v.data(), {"--mask", "--masks"}, "none")) == "none");
    }
    {
        auto w = args({"app", "--out", "a.png", "--output", "b.png"});   // both names
        auto v = argvOf(w);
        const int n = static_cast<int>(v.size());
        CHECK(throws([&] { argValueAny(n, v.data(), outNames); }));
    }
    {
        auto w = args({"app", "--output", "--seed", "5"});               // no value
        auto v = argvOf(w);
        const int n = static_cast<int>(v.size());
        CHECK(throws([&] { argValueAny(n, v.data(), outNames); }));
        CHECK(std::string(argValue(n, v.data(), "--seed")) == "5");
    }

    // --seed
    CHECK(resolveSeed("42", std::nullopt) == 42);
    CHECK(resolveSeed("-1", std::nullopt) == -1);              // random, as before
    CHECK(resolveSeed("42", std::int64_t{1000}) == 42);        // a plain seed is not counted from the image's
    CHECK(resolveSeed("-1", std::int64_t{1000}) == -1);
    CHECK(resolveSeed("+1", std::int64_t{1000}) == 1001);
    CHECK(resolveSeed("+0", std::int64_t{1000}) == 1000);
    CHECK(resolveSeed("3643773663820964516", std::nullopt) == 3643773663820964516LL);
    CHECK(throws([] { resolveSeed("+1", std::nullopt); }));    // no image to count from
    CHECK(throws([] { resolveSeed("", std::nullopt); }));
    CHECK(throws([] { resolveSeed("+", std::int64_t{1}); }));
    CHECK(throws([] { resolveSeed("+-1", std::int64_t{1}); }));
    CHECK(throws([] { resolveSeed("12x", std::nullopt); }));

    // The settings of an image.
    gallery::GenerationRecord r;
    r.seed = 77; r.steps = 30; r.cfg = 6.5f; r.negativeCfg = 4.0f; r.cfgRescale = 0.7f;
    r.width = 1024; r.height = 1024;
    {
        GenerationParams p;
        p.hires.enabled = true;                  // what the record does not have is turned off
        const float scaleBefore = p.hires.scale;
        applyRecord(r, p);
        CHECK(p.seed == 77 && p.numSteps == 30 && p.width == 1024 && p.height == 1024);
        CHECK(p.guidanceScale == 6.5f && p.negativeGuidanceScale == 4.0f && p.cfgRescale == 0.7f);
        CHECK(!p.hires.enabled && p.hires.scale == scaleBefore);
        CHECK(p.strength == 1.0f && p.control.strength == 1.0f);
        CHECK(p.initImagePath.empty() && p.loras.empty() && !p.control.enabled());
    }
    r.steps = 0;                                 // a damaged record: one step at least
    r.hires.enabled = true; r.hires.mode = "latent"; r.hires.scale = 1.125f;
    r.hires.strength = 0.4f; r.hires.steps = 12;
    r.img2img.enabled = true; r.img2img.strength = 0.6f;
    r.control.enabled = true; r.control.strength = 0.45f;
    r.control.image = controlnet::CannyEdges{50, 150};
    {
        GenerationParams p;
        applyRecord(r, p);
        CHECK(p.numSteps == 1);
        CHECK(p.hires.enabled && p.hires.mode == UpscaleMode::Latent && p.hires.scale == 1.125f);
        CHECK(p.hires.strength == 0.4f && p.hires.steps == 12);
        CHECK(p.strength == 0.6f);
        CHECK(p.control.strength == 0.45f);
        CHECK((p.control.image == controlnet::ImageSpec{controlnet::CannyEdges{50, 150}}));
        CHECK(!p.control.enabled());             // the folder is the caller's to find
    }
    r.hires.mode = "upscaler"; r.control.image = controlnet::AsGiven{};
    {
        GenerationParams p;
        applyRecord(r, p);
        CHECK(p.hires.mode == UpscaleMode::Upscaler);
        CHECK(std::holds_alternative<controlnet::AsGiven>(p.control.image));
    }
    r.control.image = controlnet::CannyEdges{0, 0};   // edges, made before the thresholds were recorded
    {
        GenerationParams p;
        applyRecord(r, p);
        CHECK((p.control.image == controlnet::ImageSpec{controlnet::CannyEdges{100, 200}}));   // the defaults
    }
}

// The weight a chip shows after its text.
static void testWeightLabel() {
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
static void testTextReuse() {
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

// The mask painted in the window: size, strokes, erase, the "nothing painted"
// state the controller relies on.
static void testMaskCanvas() {
    using inpaint::MaskCanvas;
    CHECK((MaskCanvas::sizeFor(512, 768) == std::pair<int, int>{512, 768}));
    CHECK((MaskCanvas::sizeFor(4096, 2048) == std::pair<int, int>{1024, 512}));
    CHECK((MaskCanvas::sizeFor(0, 10) == std::pair<int, int>{0, 0}));

    MaskCanvas c;
    CHECK(!c.hasCanvas() && c.empty());
    c.stroke(1, 1, 2, 2, 3, true);               // no canvas: nothing happens
    CHECK(c.empty());

    c.reset(64, 32);
    CHECK(c.hasCanvas() && c.empty() && c.grey().size() == 64u * 32u);
    auto at = [&](int x, int y) { return c.grey()[static_cast<size_t>(y) * 64 + x]; };

    // A dot of radius 3 at (10, 10).
    unsigned rev = c.revision();
    c.stroke(10, 10, 10, 10, 3, true);
    CHECK(!c.empty() && c.revision() != rev);
    CHECK(at(10, 10) == 255 && at(8, 10) == 255 && at(10, 12) == 255);
    CHECK(at(14, 10) == 0 && at(10, 14) == 0 && at(13, 13) == 0);

    // A line joins its two ends without holes.
    c.stroke(10, 20, 50, 20, 2, true);
    bool solid = true;
    for (int x = 10; x <= 49; ++x) solid = solid && at(x, 20) == 255;
    CHECK(solid && at(30, 23) == 0 && at(30, 16) == 0);

    // Painting the same place again changes nothing; erasing removes it.
    rev = c.revision();
    c.stroke(10, 10, 10, 10, 3, true);
    CHECK(c.revision() == rev);
    c.stroke(10, 10, 10, 10, 5, false);
    CHECK(at(10, 10) == 0 && !c.empty());       // the line is still there
    c.stroke(0, 20, 64, 20, 6, false);
    CHECK(c.empty());

    // A stroke partly or wholly outside the canvas.
    c.stroke(-5, -5, 3, 3, 2, true);
    CHECK(at(0, 0) == 255 && at(3, 3) == 255);
    rev = c.revision();
    c.stroke(200, 200, 300, 300, 4, true);
    CHECK(c.revision() == rev);

    c.clear();
    CHECK(c.empty() && at(0, 0) == 0 && c.hasCanvas());

    // A stroke that goes past the column limit paints nothing from it on, and
    // erases nothing there either.
    c.stroke(50, 10, 50, 10, 3, true);
    c.stroke(10, 10, 60, 10, 3, true, 40);
    CHECK(at(39, 10) == 255 && at(40, 10) == 0 && at(45, 10) == 0 && at(50, 10) == 255);
    c.stroke(10, 10, 60, 10, 3, false, 40);
    CHECK(at(39, 10) == 0 && at(50, 10) == 255);
    c.clear();
    rev = c.revision();
    c.clear();                                   // already clear: no change
    CHECK(c.revision() == rev);
    c.reset(0, 0);
    CHECK(!c.hasCanvas());
}

static void testNoise() {
    // The engine is the standard one: its 10000th default-seeded output is fixed
    // by the C++ standard, so the stream is the same on every platform.
    {
        std::mt19937_64 e;
        e.discard(9999);
        CHECK(e() == 9981545732273789042ULL);
    }
    const auto draw = [](uint64_t seed, int n) {
        sd::NoiseRng rng(seed);
        std::vector<float> v(static_cast<size_t>(n));
        for (float& x : v) x = rng.normal();
        return v;
    };
    const auto near = [](const std::vector<float>& got, std::initializer_list<double> want) {
        size_t i = 0;
        for (const double w : want)
            if (i >= got.size() || std::abs(got[i++] - w) > 1e-5) return false;
        return true;
    };
    // Pinned values (computed independently of this code): a change of algorithm,
    // or a platform that draws differently, shows here.
    CHECK(near(draw(3, 4), {0.3605925, 1.0168688, -0.5844661, 0.8443027}));
    // The seed is used in full: s and s + 2^32 were the same image with srand().
    CHECK(near(draw(3 + (1ULL << 32), 4), {-1.2667106, -0.4178660, -1.1784006, 3.7746582}));
    CHECK(near(draw(3 + 0x9E3779B9ULL, 4), {-0.6440650, 2.4051967, -1.7402474, 0.0981098}));
    // A drawn seed uses both entropy words, is never negative, and leaves room
    // for the offsets the pipeline adds to it (QA pass 6: unseeded runs never
    // got a seed above 2^32).
    CHECK(sd::seedFromEntropy(0, 0) == 0);
    CHECK(sd::seedFromEntropy(1, 0) == (int64_t{1} << 30));
    CHECK(sd::seedFromEntropy(0, 4) == 1);
    CHECK(sd::seedFromEntropy(0xFFFFFFFFu, 0xFFFFFFFFu) == (int64_t{1} << 62) - 1);
    CHECK(sd::seedFromEntropy(0xFFFFFFFFu, 0xFFFFFFFFu) + 0x9E3779B9LL + 1000 > 0);
    // Same seed, same sequence; seed() restarts it, also in the middle of a pair.
    {
        sd::NoiseRng rng(42);
        const float a = rng.normal(), b = rng.normal(), c = rng.normal();
        rng.seed(42);
        CHECK(rng.normal() == a && rng.normal() == b && rng.normal() == c);
        CHECK(draw(42, 3) == (std::vector<float>{a, b, c}));
        CHECK(draw(43, 3) != draw(42, 3));
    }
    // Distribution: mean 0, variance 1, real tails, nothing non-finite.
    {
        const std::vector<float> v = draw(7, 200000);
        double sum = 0.0, sumSq = 0.0, maxAbs = 0.0;
        int beyond3 = 0;
        bool finite = true;
        for (const float x : v) {
            finite = finite && std::isfinite(x);
            sum += x; sumSq += static_cast<double>(x) * x;
            maxAbs = std::max(maxAbs, static_cast<double>(std::abs(x)));
            if (std::abs(x) > 3.0f) ++beyond3;
        }
        const double mean = sum / static_cast<double>(v.size());
        const double var  = sumSq / static_cast<double>(v.size()) - mean * mean;
        CHECK(finite);
        CHECK(std::abs(mean) < 0.01 && std::abs(var - 1.0) < 0.01);
        CHECK(maxAbs > 4.0 && maxAbs < 7.0);
        CHECK(beyond3 > 400 && beyond3 < 700);      // expected 0.27 % = 540
    }
}

// ── Scheduler ─────────────────────────────────────────────────────────────────
static void testScheduler() {
    const auto ac = sd::buildAlphasCumprod(1000, 0.00085f, 0.012f);
    CHECK(ac.size() == 1000);
    for (int steps : {-3, 0, 1, 2, 25, 50}) {
        const auto sig = sd::buildKarrasSchedule(ac, steps);
        CHECK(sig.size() == static_cast<size_t>(std::max(steps, 1)) + 1);
        CHECK(sig.back() == 0.0f);
        for (size_t i = 0; i < sig.size(); ++i) {
            CHECK(std::isfinite(sig[i]));
            if (i > 0) CHECK(sig[i] < sig[i - 1]);   // strictly decreasing
        }
    }
}

// ── Safetensors loader (untrusted input) ──────────────────────────────────────
static void writeSafetensors(const fs::path& p, const std::string& header, const std::string& data,
                             uint64_t forcedLen = UINT64_MAX) {
    std::ofstream f(p, std::ios::binary);
    const uint64_t len = forcedLen == UINT64_MAX ? header.size() : forcedLen;
    f.write(reinterpret_cast<const char*>(&len), 8);
    f << header << data;
}

static void testSafetensors(const fs::path& tmp) {
    const fs::path f = tmp / "t.safetensors";
    const std::string four(16, '\0');   // 4 × f32

    writeSafetensors(f, R"({"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}})", four);
    const auto ok = sd::loadSafetensors(f.string());
    CHECK(ok.size() == 1 && ok.begin()->second.data.size() == 4);

    auto bad = [&](const std::string& header, const std::string& data, uint64_t forced = UINT64_MAX) {
        writeSafetensors(f, header, data, forced);
        return throws([&] { sd::loadSafetensors(f.string()); });
    };
    CHECK(bad("{}", "", uint64_t{1} << 62));                                             // absurd header length
    CHECK(bad("{}", "", 5000));                                                          // header longer than file
    CHECK(bad("{}", "", sd::kSafetensorsMaxHeaderBytes + 1));                            // over the shared limit
    CHECK(bad("not json at all", ""));
    CHECK(bad(R"([1,2,3])", ""));                                                        // not an object
    CHECK(bad(R"({"w":{"shape":[2,2],"data_offsets":[0,16]}})", four));                  // no dtype
    CHECK(bad(R"({"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0]}})", four));       // 1 offset
    CHECK(bad(R"({"w":{"dtype":"F32","shape":[2,2],"data_offsets":[16,0]}})", four));    // reversed
    CHECK(bad(R"({"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,4096]}})", four));  // past EOF
    CHECK(bad(R"({"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,15]}})", four));    // not a multiple of 4
    CHECK(bad(R"({"w":{"dtype":"F32","shape":[4,4],"data_offsets":[0,16]}})", four));    // shape != data
    CHECK(bad(R"({"w":{"dtype":"F32","shape":[-1,4],"data_offsets":[0,16]}})", four));   // negative dim
    CHECK(throws([&] { sd::loadSafetensors((tmp / "missing.safetensors").string()); }));
}

// ── LoRA folder: which files the list offers ──────────────────────────────────
static void testLoraCatalog(const fs::path& tmp) {
    using namespace lora_catalog;
    const fs::path dir = tmp / "lora_folder";
    fs::create_directories(dir / "folder.safetensors");            // a directory, not a file
    const std::string t = R"(:{"dtype":"F16","shape":[1],"data_offsets":[0,2]})";
    std::string loraKeys;
    for (int i = 0; i < 6; ++i) {
        const std::string k = "\"lora_te_text_model_encoder_layers_" + std::to_string(i) + "_mlp_fc1.";
        loraKeys += (i ? "," : "") + k + "lora_down.weight\"" + t + "," + k + "lora_up.weight\"" + t;
    }
    const std::string checkpoint = R"("model.diffusion_model.input_blocks.0.0.weight")" + t
                                 + R"(,"model.diffusion_model.out.2.weight")" + t
                                 + R"(,"cond_stage_model.transformer.text_model.final_layer_norm.weight")" + t;

    writeSafetensors(dir / "b_style.safetensors", "{" + loraKeys + "}", "xx");
    writeSafetensors(dir / "A_UPPER.SAFETENSORS", "{" + loraKeys + "}", "xx");     // extension in capitals
    writeSafetensors(dir / "c_other.safetensors", R"({"some.tensor")" + t + "}", "xx");   // cannot be told
    { std::ofstream(dir / "d_broken.safetensors") << "not a safetensors file"; }   // unreadable header
    writeSafetensors(dir / "model.safetensors", "{" + checkpoint + "}", "xx");     // a checkpoint
    { std::ofstream(dir / "notes.txt") << "x"; }
    // A LoRA header on a file too large to be one: the size decides (the file
    // is sparse, nothing is written past the header).
    writeSafetensors(dir / "huge.safetensors", "{" + loraKeys + "}", "xx");
    std::error_code ec;
    fs::resize_file(dir / "huge.safetensors", kMaxLoraFileBytes + 1, ec);

    const Catalog c = scan(dir);
    std::vector<std::string> names;
    for (const Entry& e : c.loras) names.push_back(fs::path(e.path).filename().string());
    CHECK(names == std::vector<std::string>({"A_UPPER.SAFETENSORS", "b_style.safetensors",
                                             "c_other.safetensors", "d_broken.safetensors"}));
    if (c.loras.size() == 4) {
        CHECK(c.loras[0].family == Family::Sd15 && c.loras[1].family == Family::Sd15);
        CHECK(c.loras[2].family == Family::Unknown && c.loras[3].family == Family::Unknown);
    }
    if (!ec) {
        CHECK(c.skipped.size() == 2);
        if (c.skipped.size() == 2) {
            CHECK(c.skipped[0].file == "huge.safetensors"
                  && c.skipped[0].reason.find("over the 2.0 GB") != std::string::npos);
            CHECK(c.skipped[1].file == "model.safetensors"
                  && c.skipped[1].reason == "a Checkpoint, not a LoRA");
        }
    }
    // A file exactly at the limit is still offered.
    fs::resize_file(dir / "huge.safetensors", kMaxLoraFileBytes, ec);
    if (!ec) CHECK(scan(dir).loras.size() == 5);
    fs::remove(dir / "huge.safetensors");

    const Catalog none = scan(tmp / "no_such_lora_folder");
    CHECK(none.loras.empty() && none.skipped.empty());
}

// ── Output directory / gallery rules ──────────────────────────────────────────
// ── Safetensors inspection (what kind of file the import dialog was given) ────
static void testSafetensorsInspect(const fs::path& tmp) {
    using Info = SafetensorsInfo;
    const std::string t = R"(:{"dtype":"F16","shape":[1],"data_offsets":[0,2]})";
    const auto inspect = [&](const std::string& keys) {
        const fs::path f = tmp / "inspect.safetensors";
        writeSafetensors(f, "{" + keys + "}", "xx");
        return SafetensorsInspector::inspect(f);
    };
    std::string loraKeys;
    for (int i = 0; i < 6; ++i) {
        const std::string k = "\"lora_te_text_model_encoder_layers_" + std::to_string(i) + "_mlp_fc1.";
        loraKeys += "," + k + "lora_down.weight\"" + t + "," + k + "lora_up.weight\"" + t;
    }
    const std::string unet = R"("model.diffusion_model.input_blocks.0.0.weight")" + t
                           + R"(,"model.diffusion_model.out.2.weight")" + t;
    const std::string sd15 = unet + R"(,"cond_stage_model.transformer.text_model.final_layer_norm.weight")" + t;
    const std::string sdxl = unet + R"(,"conditioner.embedders.1.model.ln_final.weight")" + t;

    {
        const Info i = inspect(sd15);
        CHECK(i.valid && i.modelType == Info::ModelType::Checkpoint
              && i.architecture == Info::Architecture::SD15 && i.dtype == "F16");
    }
    // The header limit is the loader's: one constant for both readers.
    {
        const fs::path f = tmp / "inspect_limit.safetensors";
        writeSafetensors(f, "{" + sd15 + "}", "xx", sd::kSafetensorsMaxHeaderBytes + 1);
        const Info i = SafetensorsInspector::inspect(f);
        CHECK(!i.valid && i.error.find("header size") != std::string::npos);
    }
    {
        const Info i = inspect(sdxl);
        CHECK(i.valid && i.modelType == Info::ModelType::Checkpoint
              && i.architecture == Info::Architecture::SDXL);
    }
    // A full checkpoint that also carries LoRA keys is still a checkpoint (it
    // was refused as "LoRA adapters are not supported in this import flow").
    {
        const Info i = inspect(sd15 + loraKeys);
        CHECK(i.valid && i.modelType == Info::ModelType::Checkpoint
              && i.architecture == Info::Architecture::SD15);
    }
    // A LoRA is still a LoRA, also one whose key names mention the UNet.
    CHECK(inspect(loraKeys.substr(1)).modelType == Info::ModelType::LoRA);
    {
        std::string unetLora;
        for (int i = 0; i < 6; ++i) {
            const std::string k = "\"model.diffusion_model.input_blocks.0.0.weight.l" + std::to_string(i) + ".";
            unetLora += (i ? "," : "") + k + "lora_down.weight\"" + t + "," + k + "lora_up.weight\"" + t;
        }
        CHECK(inspect(unetLora).modelType == Info::ModelType::LoRA);
    }
    // The family of a LoRA (the LoRA list of the window shows one family): the
    // text width its cross-attention reads, else the text encoders it names.
    {
        const auto down = [](const std::string& key, int width) {
            return "\"" + key + R"(":{"dtype":"F16","shape":[16,)" + std::to_string(width)
                 + R"(],"data_offsets":[0,2]})";
        };
        const std::string k = "lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn2_to_k.lora_down.weight";
        const Info a = inspect(loraKeys.substr(1) + "," + down(k, 768));
        CHECK(a.modelType == Info::ModelType::LoRA && a.architecture == Info::Architecture::SD15);
        const Info b = inspect(loraKeys.substr(1) + "," + down(k, 2048));
        CHECK(b.modelType == Info::ModelType::LoRA && b.architecture == Info::Architecture::SDXL);
        CHECK(inspect(loraKeys.substr(1) + "," + down(k, 1024)).architecture == Info::Architecture::Unknown);
        // No cross-attention layer in the file: the second text encoder says SDXL.
        std::string te2;
        for (int i = 0; i < 3; ++i) {
            const std::string n = "\"lora_te2_text_model_encoder_layers_" + std::to_string(i) + "_mlp_fc1.";
            te2 += (i ? "," : "") + n + "lora_down.weight\"" + t + "," + n + "lora_up.weight\"" + t;
        }
        CHECK(inspect(te2).modelType == Info::ModelType::LoRA
              && inspect(te2).architecture == Info::Architecture::SDXL);
    }
    CHECK(inspect(R"("encoder.conv_in.weight")" + t + R"(,"decoder.conv_in.weight")" + t).modelType
          == Info::ModelType::VAE);
    CHECK(!SafetensorsInspector::inspect(tmp / "no_such_file.safetensors").valid);

    // A ControlNet, in the two layouts of the published files. Its family is
    // the width of the text it reads (768 = SD 1.5, 2048 = SDXL).
    const auto attn = [](const std::string& key, int width) {
        return "\"" + key + R"(":{"dtype":"F16","shape":[320,)" + std::to_string(width)
             + R"(],"data_offsets":[0,2]})";
    };
    const std::string hint = R"("control_model.input_hint_block.0.weight")" + t;
    const std::string attnKey = "control_model.input_blocks.1.1.transformer_blocks.0.attn2.to_k.weight";
    {
        const Info i = inspect(hint + "," + attn(attnKey, 768));
        CHECK(i.valid && i.modelType == Info::ModelType::ControlNet
              && i.architecture == Info::Architecture::SD15 && i.dtype == "F16");
        CHECK(std::string(i.modelTypeName()) == "ControlNet" && std::string(i.archArg()) == "sd15");
    }
    {
        const Info i = inspect(R"("controlnet_cond_embedding.conv_in.weight")" + t + ","
                               + attn("down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k.weight", 2048));
        CHECK(i.modelType == Info::ModelType::ControlNet && i.architecture == Info::Architecture::SDXL);
    }
    // Another text width (SD 2), or none to read: a ControlNet of unknown family.
    CHECK(inspect(hint + "," + attn(attnKey, 1024)).architecture == Info::Architecture::Unknown);
    CHECK(inspect(hint).modelType == Info::ModelType::ControlNet);
    CHECK(inspect(hint).architecture == Info::Architecture::Unknown);
    // The first ControlNet files hold a whole model too: still a ControlNet.
    CHECK(inspect(sd15 + "," + hint + "," + attn(attnKey, 768)).modelType == Info::ModelType::ControlNet);
    // A checkpoint is not one because it has cross-attention.
    CHECK(inspect(sd15 + "," + attn("model.diffusion_model.input_blocks.1.1.transformer_blocks.0.attn2.to_k.weight", 768))
              .modelType == Info::ModelType::Checkpoint);

    // The rules read the tensors, not the text of the header: what a training
    // tool wrote in `__metadata__` (key lists, dtypes, a whole header as a
    // string) decides nothing. Each of these was mislabelled by the text search.
    {
        const std::string other = R"("some.tensor")" + t;
        std::string names;
        for (int i = 0; i < 8; ++i)
            names += "lora_unet_x" + std::to_string(i) + ".lora_up.weight lora_unet_x"
                   + std::to_string(i) + ".lora_down.weight ";
        // LoRA key names and an SDXL name in a note: not a LoRA, no family.
        Info i = inspect(R"("__metadata__":{"ss_keys":")" + names
                         + R"(","note":"conditioner.embedders.1. model.diffusion_model."},)" + other);
        CHECK(i.valid && i.modelType == Info::ModelType::Unknown
              && i.architecture == Info::Architecture::Unknown && i.tensorCount == 1);
        // Dtypes named in the metadata do not outvote the tensors'.
        i = inspect(R"("__metadata__":{"a":"F32","b":"F32","c":"F32"},)" + other);
        CHECK(i.valid && i.dtype == "F16");
        // A real SD 1.5 LoRA whose metadata names the SDXL text encoder stays SD 1.5.
        const std::string k = "lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn2_to_k.lora_down.weight";
        i = inspect(R"("__metadata__":{"base":"conditioner.embedders.1.model","dtype":"F32"},)"
                    + attn(k, 768) + loraKeys);
        CHECK(i.modelType == Info::ModelType::LoRA && i.architecture == Info::Architecture::SD15);
        CHECK(i.tensorCount == 13);                       // the metadata is not a tensor
        // Metadata after the tensors, and a tensor entry that is not an object.
        i = inspect(other + R"(,"odd":5,"__metadata__":{"x":"data_offsets data_offsets"})");
        CHECK(i.valid && i.tensorCount == 1);
    }
    // A header that is not JSON, or not an object: not a file to import or list
    // as known, with a reason.
    {
        const fs::path f = tmp / "inspect_bad.safetensors";
        writeSafetensors(f, R"({"some.tensor":{"dtype":"F16", )", "xx");
        Info i = SafetensorsInspector::inspect(f);
        CHECK(!i.valid && !i.error.empty());
        writeSafetensors(f, R"([1, 2, 3])", "xx");
        i = SafetensorsInspector::inspect(f);
        CHECK(!i.valid && i.error.find("JSON object") != std::string::npos);
    }
}

static void testGallery(const fs::path& tmp) {
    const fs::path out = tmp / "gallery_out";
    fs::create_directories(out / "sub");
    const auto touch = [](const fs::path& p, int ageSeconds) {
        { std::ofstream f(p); f << "x"; }
        fs::last_write_time(p, fs::file_time_type::clock::now() - std::chrono::seconds(ageSeconds));
    };
    touch(out / "img_old.png", 300);
    touch(out / "img_new.png", 10);
    touch(out / "photo.jpg", 100);
    touch(out / "scan.jpeg", 200);
    touch(out / "notes.txt", 1);          // not an image
    touch(out / ".gitkeep", 1);
    touch(out / "sub" / "nested.png", 1); // the scan is flat
    fs::create_directories(out / "folder.png");   // a directory named like an image

    const auto entries = gallery::scan(out);
    CHECK(entries.size() == 4);
    if (entries.size() == 4) {
        CHECK(entries[0].filename == "img_new.png" && entries[1].filename == "photo.jpg");
        CHECK(entries[2].filename == "scan.jpeg"   && entries[3].filename == "img_old.png");
        CHECK(fs::path(entries[0].path) == out / "img_new.png");
    }
    CHECK(gallery::scan(tmp / "does_not_exist").empty());

    // The extension in any case; files of the same time in one order at every
    // scan (by name, descending), whatever order the directory gives them in.
    {
        const fs::path caps = tmp / "gallery_caps";
        fs::create_directories(caps);
        const auto stamp = fs::file_time_type::clock::now() - std::chrono::seconds(50);
        for (const char* name : {"img_7_1.png", "img_7_3.png", "img_7_2.png", "PHOTO.JPG", "Scan.Jpeg", "x.PNG"}) {
            { std::ofstream f(caps / name); f << "x"; }
            fs::last_write_time(caps / name, stamp);
        }
        { std::ofstream f(caps / "NOTES.TXT"); f << "x"; }
        std::vector<std::string> names;
        for (const auto& e : gallery::scan(caps)) names.push_back(e.filename);
        CHECK(names == std::vector<std::string>({"x.PNG", "img_7_3.png", "img_7_2.png", "img_7_1.png",
                                                 "Scan.Jpeg", "PHOTO.JPG"}));
    }

    CHECK(gallery::outputFileName(1796146278229130900LL) == "img_1796146278229130900.png");

    // Single image: the path itself. Batch: _N for every image, the first included.
    CHECK(gallery::batchImagePath("out/img_7.png", 1, 1) == "out/img_7.png");
    CHECK(gallery::batchImagePath("out/img_7.png", 1, 3) == "out/img_7_1.png");
    CHECK(gallery::batchImagePath("out/img_7.png", 3, 3) == "out/img_7_3.png");
    CHECK(gallery::batchImagePath("out/img_7", 2, 3) == "out/img_7_2");
    CHECK(gallery::batchImagePath("out.dir/img_7", 2, 3) == "out.dir/img_7_2");   // dot in a folder name
    CHECK(gallery::batchImagePath("C:\\out.dir\\img", 2, 2) == "C:\\out.dir\\img_2");

    // Selection after a refresh / after a delete.
    CHECK(gallery::findSelection(entries, (out / "scan.jpeg").string()) == 2);
    CHECK(gallery::findSelection(entries, "gone.png") == 0);
    CHECK(gallery::findSelection(std::vector<gallery::ImageEntry>{}, "x") == -1);
    if (entries.size() == 4) {
        CHECK(gallery::neighbourPath(entries, 2) == entries[1].path);   // previous (newer) first
        CHECK(gallery::neighbourPath(entries, 0) == entries[1].path);   // no previous: the next
        CHECK(gallery::neighbourPath(entries, -1).empty());
    }
    CHECK(gallery::neighbourPath(std::vector<gallery::ImageEntry>(1), 0).empty());

    // Delete guard: only a direct child of the output directory.
    CHECK(gallery::isDirectChild(out / "img_new.png", out));
    CHECK(gallery::isDirectChild(out / "sub" / ".." / "img_new.png", out));
    CHECK(gallery::isDirectChild(out / "already_deleted.png", out));     // need not exist
    CHECK(!gallery::isDirectChild(out / "sub" / "nested.png", out));
    CHECK(!gallery::isDirectChild(out / ".." / "registry.json", out));
    CHECK(!gallery::isDirectChild(tmp / "elsewhere.png", out));
    CHECK(!gallery::isDirectChild(out, out));
    CHECK(!gallery::isDirectChild({}, out) && !gallery::isDirectChild(out / "img_new.png", {}));
}

// ── Imported-model registry: display order ────────────────────────────────────
static void testRegistryOrder(const fs::path& tmp) {
    const fs::path dir = tmp / "order";
    nlohmann::json j;
    j["models"] = nlohmann::json::array();
    const std::pair<const char*, const char*> entries[] = {
        {"old", "2026-07-07T12:10:12Z"}, {"undatedA", ""}, {"new", "2026-12-01T19:05:12Z"},
        {"mid", "2026-12-01T14:25:46Z"}, {"undatedB", ""}};
    for (const auto& [id, at] : entries) {
        fs::create_directories(dir / id);
        nlohmann::json e = {{"id", id}, {"name", id}, {"arch", "sd15"}, {"onnxPath", (dir / id).string()}};
        if (*at) e["importedAt"] = at;
        j["models"].push_back(e);
    }
    { std::ofstream(dir / "registry.json") << j.dump(); }

    ImportedModelRegistry reg(dir / "registry.json");
    const auto sorted = reg.listNewestFirst();
    CHECK(sorted.size() == 5);
    if (sorted.size() == 5) {
        CHECK(sorted[0].id == "new" && sorted[1].id == "mid" && sorted[2].id == "old");
        CHECK(sorted[3].id == "undatedA" && sorted[4].id == "undatedB");   // registry order kept
    }
    CHECK(reg.list().size() == 5 && reg.list()[0].id == "old");            // list() itself untouched

    // add() dates the entry in memory, so a later save cannot re-date it.
    ImportedModel m;
    m.id = "undatedA"; m.name = "undatedA"; m.arch = "sd15"; m.onnxPath = dir / "undatedA";
    reg.add(m);
    std::string stampedAt;
    for (const auto& e : reg.list()) if (e.id == "undatedA") stampedAt = e.importedAt;
    CHECK(!stampedAt.empty());
    CHECK(reg.listNewestFirst()[0].id == "undatedA" || stampedAt <= "2026-12-01T19:05:12Z");
    const auto saved = nlohmann::json::parse(std::ifstream(dir / "registry.json"));
    for (const auto& e : saved["models"])
        if (e["id"] == "undatedA") CHECK(e["importedAt"] == stampedAt);
}

// ── Text field editing: selection, clipboard edits, UTF-8, undo ───────────────
static void testTextEditBuffer() {
    // Selection, replace-by-typing, cut.
    {
        TextEditBuffer b;
        b.setText("a knight, castle");
        CHECK(b.caret() == 16 && !b.hasSelection() && !b.canUndo());
        for (int i = 0; i < 6; ++i) b.moveLeft(true);
        CHECK(b.selectedText() == "castle");
        CHECK(b.insert("tower"));
        CHECK(b.text() == "a knight, tower" && !b.hasSelection());
        b.moveHome();
        b.moveRight(true);
        CHECK(b.cut() == "a" && b.text() == " knight, tower" && b.caret() == 0);
        CHECK(b.cut().empty());                       // nothing selected: no-op
        // Left / Right without Shift collapse a selection to its edge.
        b.selectAll();
        b.moveLeft();
        CHECK(b.caret() == 0 && !b.hasSelection());
        b.selectAll();
        b.moveRight();
        CHECK(b.caret() == static_cast<int>(b.text().size()));
        // Backspace / Delete remove the selection, not one more character.
        b.setText("abcdef");
        b.setCaret(1); b.setCaret(4, true);
        CHECK(b.backspace() && b.text() == "aef" && b.caret() == 1);
        b.setCaret(1); b.setCaret(2, true);
        CHECK(b.del() && b.text() == "af");
        b.moveHome();
        CHECK(!b.backspace());
        b.moveEnd();
        CHECK(!b.del());
    }
    // UTF-8: the caret and the erasing keys move by whole characters.
    {
        TextEditBuffer b;
        CHECK(b.insert("ch\xC3\xA2teau \xE2\x9C\x93"));     // "château ✓"
        CHECK(b.text().size() == 12);
        b.moveLeft();
        CHECK(b.caret() == 9);                                 // before the 3-byte ✓
        b.moveHome(); b.moveRight(); b.moveRight(); b.moveRight();
        CHECK(b.caret() == 4);                                 // after the 2-byte â
        CHECK(b.backspace() && b.text() == "chteau \xE2\x9C\x93" && b.caret() == 2);
        b.setText("\xC3\xA9t\xC3\xA9");                        // "été"
        b.setCaret(1);                                         // inside é: snapped
        CHECK(b.caret() == 0);
        CHECK(b.del() && b.text() == "t\xC3\xA9");
        b.moveEnd(); b.moveLeft(true);
        CHECK(b.selectedText() == "\xC3\xA9");
    }
    // Sanitising: breaks become one space, controls and bad UTF-8 are dropped.
    {
        CHECK(TextEditBuffer::sanitize("cat\r\ndog\tfox\nowl") == "cat dog fox owl");
        CHECK(TextEditBuffer::sanitize(std::string("a\x01" "b\x7F" "c\x00" "d", 7)) == "abcd");
        CHECK(TextEditBuffer::sanitize("a\xC3" "b") == "ab");            // truncated sequence
        CHECK(TextEditBuffer::sanitize("a\xFF\x80" "b") == "ab");        // stray bytes
        CHECK(TextEditBuffer::sanitize("a\xC0\xAF" "b") == "ab");        // overlong
        CHECK(TextEditBuffer::sanitize("a\xC2\x85" "b") == "ab");        // C1 control
        CHECK(TextEditBuffer::sanitize("\xF0\x9F\x98\x80") == "\xF0\x9F\x98\x80");
        TextEditBuffer b;
        CHECK(!b.insert("\x01\x02") && !b.canUndo());
    }
    // Byte limit: cut on a character boundary; a selection makes room.
    {
        TextEditBuffer b(5);
        CHECK(b.insert("abc\xC3\xA9\xC3\xA9"));               // "abcéé" is 7 bytes
        CHECK(b.text() == "abc\xC3\xA9");
        CHECK(!b.insert("x", true));                           // full
        b.selectAll();
        CHECK(b.insert("x", true) && b.text() == "x");
    }
    // Numeric rules: what a seed / a LoRA strength may look like while typed.
    {
        CHECK(text_input::signedInteger("") && text_input::signedInteger("-")
              && text_input::signedInteger("-42") && text_input::signedInteger("007"));
        CHECK(!text_input::signedInteger("4-2") && !text_input::signedInteger("--1")
              && !text_input::signedInteger("1.5") && !text_input::signedInteger("12a"));
        CHECK(text_input::decimal("") && text_input::decimal(".") && text_input::decimal("0.85")
              && text_input::decimal("1.") && text_input::decimal(".5"));
        CHECK(!text_input::decimal("1.2.3") && !text_input::decimal("-1") && !text_input::decimal("1e3"));
    }
    // A buffer with a rule: typing, paste, selection, limit, undo.
    {
        TextEditBuffer b(20, text_input::signedInteger);
        CHECK(!b.insert("a", true) && b.text().empty() && !b.canUndo());   // refused: no undo step
        for (const char* k : {"1", "2", "x", "3"}) b.insert(k, true);
        CHECK(b.text() == "123");
        CHECK(!b.insert("-", true) && b.text() == "123");      // '-' only in front
        b.moveHome();
        CHECK(b.insert("-", true) && b.text() == "-123");
        CHECK(b.caret() == 1);
        b.moveHome();
        CHECK(!b.insert("5", true) && b.text() == "-123");     // nothing goes before the '-'
        // A paste keeps what fits; it replaces the selection.
        b.selectAll();
        CHECK(b.insert("seed: 12 34-5\n") && b.text() == "12345");
        CHECK(b.undo() && b.text() == "-123");
        // Nothing kept: the selection stays as it was.
        b.selectAll();
        CHECK(!b.insert("abc") && b.text() == "-123" && b.selectedText() == "-123");
        // Partial selection, replaced by typing.
        b.setText("123456");
        b.setCaret(1); b.setCaret(4, true);
        CHECK(b.insert("9", true) && b.text() == "19" "56");
        // The limit counts what is kept, not what was pasted.
        b.setText("");
        CHECK(b.insert("a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6q7r8s9t0u1v2") && b.text() == "12345678901234567890");
        CHECK(!b.insert("1", true));

        TextEditBuffer s(8, text_input::decimal);
        for (const char* k : {"0", ".", "8", ".", "5"}) s.insert(k, true);
        CHECK(s.text() == "0.85");
        s.selectAll();
        CHECK(s.insert("1.2.3") && s.text() == "1.23");        // second '.' dropped
        // A '.' may be typed again once the selection that held the first is replaced.
        s.setCaret(1); s.setCaret(2, true);
        CHECK(s.selectedText() == "." && s.insert(".", true) && s.text() == "1.23");
        CHECK(s.backspace() && s.text() == "123");
    }
    // Undo / redo. Typing is undone word by word.
    {
        TextEditBuffer b;
        for (const char* k : {"r", "e", "d", " ", "c", "a", "p", "e"}) b.insert(k, true);
        CHECK(b.text() == "red cape");
        CHECK(b.undo() && b.text() == "red");
        CHECK(b.undo() && b.text().empty());
        CHECK(!b.undo());
        CHECK(b.redo() && b.text() == "red");
        CHECK(b.redo() && b.text() == "red cape");
        CHECK(!b.redo());
        // Moving the caret ends the group; a new edit drops the redo history.
        b.moveLeft(); b.moveRight();
        b.insert("s", true);
        CHECK(b.undo() && b.text() == "red cape");
        b.insert(", gold");                                    // a paste: its own step
        CHECK(!b.canRedo());
        b.backspace(); b.backspace();
        CHECK(b.text() == "red cape, go");
        CHECK(b.undo() && b.text() == "red cape, gold");       // erasing is one step
        CHECK(b.undo() && b.text() == "red cape");
        // Undo restores the selection a replace started from.
        b.selectAll();
        b.insert("x");
        CHECK(b.undo() && b.text() == "red cape" && b.selectedText() == "red cape");
        b.cut();
        CHECK(b.text().empty() && b.undo() && b.text() == "red cape");
    }
    // Word movement and word selection (Ctrl+arrows, double-click).
    {
        TextEditBuffer b;
        b.setText("a knight, ch\xC3\xA2teau_fort  x2");     // "a knight, château_fort  x2"
        b.moveWordLeft();
        CHECK(b.caret() == 25);                            // before "x2"
        b.moveWordLeft();
        CHECK(b.caret() == 10);                            // before "château_fort"
        b.moveWordLeft(true);
        CHECK(b.selectedText() == "knight, ");
        b.moveHome();
        // Ctrl+Right goes to the START of the next word (it used to stop at the
        // end of the word, unlike Windows text fields).
        b.moveWordRight();
        CHECK(b.caret() == 2);                             // before "knight"
        b.moveWordRight(); b.moveWordRight();
        CHECK(b.caret() == 25);                            // before "x2"
        b.moveWordRight();
        CHECK(b.caret() == 27);                            // no next word: the end
        b.moveWordRight();
        CHECK(b.caret() == 27);
        b.setCaret(4);                                     // inside "knight"
        b.moveWordRight(true);
        CHECK(b.selectedText() == "ight, ");
        b.selectWordAt(4);
        CHECK(b.selectedText() == "knight" && b.caret() == 8);
        b.selectWordAt(8);                                 // right after the word
        CHECK(b.selectedText() == "knight");
        b.selectWordAt(13);                                // inside the 2-byte â
        CHECK(b.selectedText() == "ch\xC3\xA2teau_fort");
        b.selectWordAt(24);                                // in the double space
        CHECK(b.selectedText() == "  ");
        b.selectWordAt(27);                                // at the very end
        CHECK(b.selectedText() == "x2");
        TextEditBuffer empty;
        empty.selectWordAt(0);
        empty.moveWordLeft(); empty.moveWordRight();
        CHECK(!empty.hasSelection() && empty.caret() == 0);
    }
    // An edit made on the user's behalf is one undoable step; loading clears.
    {
        TextEditBuffer b;
        b.setText("a knight");
        b.replaceAll("a knight, golden hour");
        CHECK(b.caret() == 21);
        CHECK(b.undo() && b.text() == "a knight");
        CHECK(b.redo() && b.text() == "a knight, golden hour");
        b.replaceAll("a knight, golden hour");                 // unchanged: no step
        CHECK(b.undo() && b.text() == "a knight" && !b.canUndo());
        b.insert("!");
        b.setText("preset");
        CHECK(!b.canUndo() && !b.canRedo());
    }
}

// ── Applying an LLM enhancement to the prompt fields ──────────────────────────
static void testEnhancementApply() {
    const std::string pos = "a knight, castle";
    const std::string neg = "blurry";

    // A failure contributes nothing: the caller leaves both fields alone. (It
    // used to come back as "original prompt + canned negative" and be merged.)
    CHECK(!llm::applyEnhancement(pos, pos, neg, LLMResponse::failure("cut off")));
    {
        NullPromptEnhancer none;
        const LLMResponse r = none.transform({pos, "", ModelType::SD15, 0.5f}, {});
        CHECK(!r.ok && !r.error.empty() && r.negative_prompt.empty());
        CHECK(!llm::applyEnhancement(pos, pos, neg, r));
    }

    // Success: the answer replaces the positive it rewrote, the negative is merged.
    const LLMResponse ok{"a knight, castle, golden hour", "blurry, watermark", true, {}};
    CHECK(ok.ok);
    {
        const auto t = llm::applyEnhancement(pos, pos, neg, ok);
        CHECK(t.has_value());
        if (t) {
            CHECK(t->positive == "a knight, castle, golden hour");
            CHECK(t->positive.find("golden hour") != std::string::npos);
            CHECK(t->negative.find("blurry") != std::string::npos);
            CHECK(t->negative.find("watermark") != std::string::npos);
        }
    }
    // An answer with no negative prompt leaves the user's negative as it was.
    {
        const LLMResponse posOnly{"a knight, castle, golden hour", "", true, {}};
        const auto t = llm::applyEnhancement(pos, pos, neg, posOnly);
        CHECK(t.has_value());
        if (t) {
            CHECK(t->positive.find("golden hour") != std::string::npos);
            CHECK(t->negative == neg);
        }
    }
    // Text typed while the model was running stays.
    {
        const auto t = llm::applyEnhancement(pos, pos + ", red cape", neg + ", extra fingers", ok);
        CHECK(t.has_value());
        if (t) {
            CHECK(t->positive.find("red cape") != std::string::npos);
            CHECK(t->positive.find("golden hour") != std::string::npos);
            CHECK(t->negative.find("extra fingers") != std::string::npos);
            CHECK(t->negative.find("watermark") != std::string::npos);
        }
    }
    // A tag deleted while the model was running does not come back on its own.
    {
        const LLMResponse r{"a knight, golden hour", "", true, {}};
        const auto t = llm::applyEnhancement(pos, "a knight", neg, r);
        CHECK(t && t->positive == "a knight, golden hour");
    }
    // Enhancing the enhanced text again does not pile up: each answer rewords
    // the previous one (sentences never match chunk for chunk), and used to be
    // added to it ("...forest glade., huddled...", 900 characters after four).
    {
        const std::string answers[] = {
            "A weary knight rests in a forest glade.",
            "A weary knight, huddled by a small fire, rests in a misty forest glade.",
            "A tired knight sits by a fire in a misty glade, soft morning light.",
            "A tired knight by a campfire, misty glade, soft morning light, detailed armor.",
        };
        std::string field = "a knight in a forest";
        for (const auto& a : answers) {
            const auto t = llm::applyEnhancement(field, field, neg, LLMResponse{a, "", true, {}});
            CHECK(t && t->positive == a);
            if (t) field = t->positive;
        }
    }
    // Text added after an answer that ends a sentence: no "., " join.
    {
        const LLMResponse r{"A knight rests in a forest glade.", "", true, {}};
        const auto t = llm::applyEnhancement(pos, pos + ", red cape", neg, r);
        CHECK(t && t->positive == "A knight rests in a forest glade, red cape");
        const LLMResponse r2{"A knight, resting in a glade.", "", true, {}};
        const auto t2 = llm::applyEnhancement(pos, "red cape, " + pos, neg, r2);
        CHECK(t2 && t2->positive == "A knight, resting in a glade, red cape");
    }
    // An answer the parser finds no subject in changes nothing in the positive.
    {
        const LLMResponse r{" , ", "watermark", true, {}};
        const auto t = llm::applyEnhancement(pos, pos, neg, r);
        CHECK(t && t->positive == pos && t->negative == "blurry, watermark");
    }

    // Words typed since the previous answer are the user's: the model was given
    // them, and when its rewrite leaves them out they are put back after it
    // (QA pass 7: "wearing a red cape" and "(red cape:1.3)" were lost).
    {
        const std::string a1 = "A chivalrous knight clad in silver armor, stands proudly, "
                               "rendered in photorealistic high quality.";
        const std::string a2 = "A chivalrous knight clad in silver armor, adorned with enamel, "
                               "stands proudly, rendered in photorealistic high quality.";
        const auto t1 = llm::applyEnhancement("a knight", "a knight", neg, LLMResponse{a1, "", true, {}});
        CHECK(t1 && t1->positive == a1);
        // Typed at the end, dropped by the rewrite: kept, once, after it.
        std::string field = a1 + ", wearing a red cape";
        const auto t2 = llm::applyEnhancement(field, field, neg, LLMResponse{a2, "", true, {}}, a1);
        const std::string kept = "A chivalrous knight clad in silver armor, adorned with enamel, "
                                 "stands proudly, rendered in photorealistic high quality, "
                                 "wearing a red cape";
        CHECK(t2 && t2->positive == kept);
        // Without the previous answer the old rule applies: the rewrite replaces all.
        const auto t2old = llm::applyEnhancement(field, field, neg, LLMResponse{a2, "", true, {}});
        CHECK(t2old && t2old->positive == a2);
        // Enhanced again without touching the field: still there, still once,
        // and nothing of the previous answer comes back.
        const auto t3 = llm::applyEnhancement(kept, kept, neg, LLMResponse{a1, "", true, {}}, a2);
        CHECK(t3 && t3->positive == "A chivalrous knight clad in silver armor, stands proudly, "
                                    "rendered in photorealistic high quality, wearing a red cape");
        // Typed in the middle and taken up by the rewrite in a sentence: not repeated.
        field = "A chivalrous knight clad in silver armor, green eyes, stands proudly, "
                "rendered in photorealistic high quality.";
        const std::string a3 = "A chivalrous knight clad in silver armor, his green eyes gleaming, "
                               "rendered in photorealistic high quality.";
        const auto t4 = llm::applyEnhancement(field, field, neg, LLMResponse{a3, "", true, {}}, a1);
        CHECK(t4 && t4->positive == a3);
        // Whole words only: "red" is not found in "adorned".
        field = a1 + ", red";
        const auto t5 = llm::applyEnhancement(field, field, neg, LLMResponse{a2, "", true, {}}, a1);
        CHECK(t5 && t5->positive.ends_with("high quality, red"));
        // A weighted token keeps its weight, dropped or not by the rewrite.
        field = a1 + ", (red cape:1.3)";
        const auto t6 = llm::applyEnhancement(field, field, neg, LLMResponse{a2, "", true, {}}, a1);
        CHECK(t6 && t6->positive.ends_with("high quality, (red cape:1.3)"));
        const auto t7 = llm::applyEnhancement(field, field, neg,
                                              LLMResponse{a2 + ", red cape", "", true, {}}, a1);
        CHECK(t7 && t7->positive.ends_with("high quality., (red cape:1.3)"));
        // A new prompt typed over the old answer is replaced as a whole.
        const auto t8 = llm::applyEnhancement("a dragon, red scales", "a dragon, red scales", neg,
                                              LLMResponse{"A dragon with crimson scales.", "", true, {}}, a1);
        CHECK(t8 && t8->positive == "A dragon with crimson scales.");
    }

    // Negatives the model added go when the prompt is a new one; typed ones stay
    // (QA pass 9: negatives of earlier, unrelated prompts piled up).
    {
        const std::string k1 = "A knight in silver armor, castle at dusk.";
        const auto e1 = llm::applyEnhancement("a knight", "a knight", "blurry",
                                              LLMResponse{k1, "blurry, rusty armor, extra limbs", true, {}});
        CHECK(e1 && e1->negative == "blurry, rusty armor, extra limbs");
        // "blurry" was typed: not the model's, although the model named it too.
        CHECK(e1 && (e1->modelNegatives == std::vector<std::string>{"rusty armor", "extra limbs"}));
        if (!e1) return;

        // The same prompt enhanced again: the negatives add up.
        const std::string k2 = "A knight in silver armor, castle at dusk, golden light.";
        const auto e2 = llm::applyEnhancement(k1, k1, e1->negative,
                                              LLMResponse{k2, "Watermark, extra limbs", true, {}},
                                              k1, e1->modelNegatives);
        CHECK(e2 && e2->negative == "blurry, rusty armor, extra limbs, Watermark");
        CHECK(e2 && (e2->modelNegatives
                     == std::vector<std::string>{"rusty armor", "extra limbs", "watermark"}));
        if (!e2) return;

        // A new prompt, and a negative typed by hand since: the model's old
        // negatives go, the typed ones stay, the new answer's are added.
        const std::string typedNeg = e2->negative + ", text";
        const auto e3 = llm::applyEnhancement("a bowl of ramen", "a bowl of ramen", typedNeg,
                                              LLMResponse{"A steaming bowl of ramen.", "overcooked", true, {}},
                                              k2, e2->modelNegatives);
        CHECK(e3 && e3->negative == "blurry, text, overcooked");
        CHECK(e3 && (e3->modelNegatives == std::vector<std::string>{"overcooked"}));

        // A new prompt whose answer has no negative leaves the typed ones only.
        const auto e4 = llm::applyEnhancement("a bowl of ramen", "a bowl of ramen", typedNeg,
                                              LLMResponse{"A steaming bowl of ramen.", "", true, {}},
                                              k2, e2->modelNegatives);
        CHECK(e4 && e4->negative == "blurry, text" && e4->modelNegatives.empty());

        // A model negative that is a sentence or names the subject is left out
        // (QA pass 9: "a poorly made bowl of ramen, with a sad, congealed mess of
        // noodles" put the ramen in the negative). The field's own are not filtered.
        const auto f1 = llm::applyEnhancement(
            "a bowl of ramen", "a bowl of ramen", "bad ramen, blurry",
            LLMResponse{"A steaming bowl of ramen.",
                        "a poorly made bowl of ramen, with a sad, congealed mess of noodles, "
                        "low quality, Soggy Ramen, a plate that is far too small, of",
                        true, {}});
        CHECK(f1 && f1->negative == "bad ramen, blurry, with a sad, congealed mess of noodles, "
                                    "low quality, of");
        CHECK(f1 && (f1->droppedNegatives == std::vector<std::string>{
                         "a poorly made bowl of ramen", "Soggy Ramen",
                         "a plate that is far too small"}));
        CHECK(f1 && (f1->modelNegatives == std::vector<std::string>{
                         "with a sad", "congealed mess of noodles", "low quality", "of"}));
        // Whole words, small words ignored: "cat" is not in "scattered", and the
        // "a" / "of" of the subject drop nothing.
        const auto f2 = llm::applyEnhancement(
            "a cat of the north", "a cat of the north", "",
            LLMResponse{"A cat of the north.", "scattered light, a bad drawing, lack of detail, "
                                               "the cat, north wind", true, {}});
        CHECK(f2 && f2->negative == "scattered light, a bad drawing, lack of detail");
        CHECK(f2 && f2->droppedNegatives.size() == 2);

        // A failure changes nothing, so the caller's list is not touched either.
        CHECK(!llm::applyEnhancement("a bowl of ramen", "a bowl of ramen", typedNeg,
                                     LLMResponse::failure("cut off"), k2, e2->modelNegatives));
    }
}

static void testLlmAnswer() {
    // The plain answer, and the positive alone.
    {
        const auto r = llm::parseAnswer(R"({"prompt":"a knight","negative_prompt":"blurry"})");
        CHECK(r && r->ok && r->prompt == "a knight" && r->negative_prompt == "blurry");
        const auto p = llm::parseAnswer(R"({"prompt":"a knight"})");
        CHECK(p && p->prompt == "a knight" && p->negative_prompt.empty());
    }
    // Wrapped in an array, with text around it.
    {
        const auto r = llm::parseAnswer(R"(Here: [{ "prompt": "a {brave} knight", "negative_prompt": "" }] done)");
        CHECK(r && r->prompt == "a {brave} knight");
    }
    // Extra keys are ignored (QA pass 7, C2: the answer was refused for them).
    {
        const auto r = llm::parseAnswer(
            R"([{ "prompt": "a knight", "negative_prompt": "blurry", "style": "photorealistic",)"
            R"( "strength": "strong", "lighting": {"kind": "golden hour"} }])");
        CHECK(r && r->prompt == "a knight" && r->negative_prompt == "blurry");
    }
    // Not an answer: no prompt, an empty one, wrong types, cut off, no JSON.
    CHECK(!llm::parseAnswer(R"({"negative_prompt":"blurry"})"));
    CHECK(!llm::parseAnswer(R"({"prompt":""})"));
    CHECK(!llm::parseAnswer(R"({"prompt":["a knight"]})"));
    CHECK(!llm::parseAnswer(R"({"prompt":"a knight","negative_prompt":3})"));
    CHECK(!llm::parseAnswer(R"({"prompt":"a knight","negative_prompt":"blur)"));
    CHECK(!llm::parseAnswer("I cannot help with that."));
    CHECK(!llm::parseAnswer(""));
    // A negative prompt written inside the prompt string does not stay in the
    // positive (QA pass 8, C6: "worst quality, ..." was pasted into Positive).
    {
        const auto r = llm::parseAnswer(
            R"({"prompt":"A knight, (golden crown:1.30), negative_prompt: worst quality, blurry"})");
        CHECK(r && r->prompt == "A knight, (golden crown:1.30)"
                && r->negative_prompt == "worst quality, blurry");
        // The answer's own negative wins; the leaked one is dropped.
        const auto own = llm::parseAnswer(
            R"({"prompt":"A knight. Negative prompt: blurry","negative_prompt":"watermark"})");
        CHECK(own && own->prompt == "A knight." && own->negative_prompt == "watermark");
        // The words in a sentence are not a label.
        const auto words = llm::parseAnswer(R"({"prompt":"a poster about the negative prompt trick"})");
        CHECK(words && words->prompt == "a poster about the negative prompt trick"
                    && words->negative_prompt.empty());
        // Nothing left before the label: not an answer.
        CHECK(!llm::parseAnswer(R"({"prompt":"negative_prompt: blurry"})"));
    }
    // The first valid object wins.
    {
        const auto r = llm::parseAnswer(R"({"note":"x"} {"prompt":"first"} {"prompt":"second"})");
        CHECK(r && r->prompt == "first");
    }
}

// ── Gallery thumbnails: bounded worker queue + reuse across refreshes ─────────
// ── Generation data in the PNG ────────────────────────────────────────────────
// A PNG with the smallest valid layout: header chunk, one (fake) image data
// chunk, end chunk. The text chunk code never looks inside the image data.
static std::vector<unsigned char> tinyPng() {
    std::vector<unsigned char> png{0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
    const auto chunk = [&png](const char* type, const std::vector<unsigned char>& data) {
        const auto be32 = [&png](std::uint32_t v) {
            for (int shift = 24; shift >= 0; shift -= 8)
                png.push_back(static_cast<unsigned char>(v >> shift));
        };
        std::vector<unsigned char> body(type, type + 4);
        body.insert(body.end(), data.begin(), data.end());
        be32(static_cast<std::uint32_t>(data.size()));
        png.insert(png.end(), body.begin(), body.end());
        be32(gallery::crc32(body.data(), body.size()));
    };
    chunk("IHDR", {0, 0, 0, 1, 0, 0, 0, 1, 8, 2, 0, 0, 0});
    chunk("IDAT", {1, 2, 3, 4, 5});
    chunk("IEND", {});
    return png;
}

static void testImageMetadata(const fs::path& tmp) {
    using Bytes = std::vector<unsigned char>;

    // CRC-32: the standard check value, and the CRC every PNG ends with.
    CHECK(gallery::crc32(reinterpret_cast<const unsigned char*>("123456789"), 9) == 0xCBF43926u);
    CHECK(gallery::crc32(reinterpret_cast<const unsigned char*>("IEND"), 4) == 0xAE426082u);

    const Bytes plain = tinyPng();
    CHECK(!gallery::readPngText(plain, "parameters"));

    // ASCII text: a tEXt chunk, right after the header, the rest untouched.
    {
        Bytes png = plain;
        CHECK(gallery::insertPngText(png, "parameters", "a cat\nSteps: 20"));
        CHECK(std::string(png.begin() + 37, png.begin() + 41) == "tEXt");
        CHECK(png.size() == plain.size() + 12 + std::string("parameters").size() + 1 + 15);
        CHECK(Bytes(png.begin(), png.begin() + 33) == Bytes(plain.begin(), plain.begin() + 33));
        CHECK(Bytes(png.end() - static_cast<std::ptrdiff_t>(plain.size() - 33), png.end())
              == Bytes(plain.begin() + 33, plain.end()));
        CHECK(gallery::readPngText(png, "parameters") == std::string("a cat\nSteps: 20"));
        CHECK(!gallery::readPngText(png, "param"));          // a prefix is another keyword
        CHECK(!gallery::readPngText(png, "image_generator"));
    }
    // Accents: an iTXt chunk, read back byte for byte.
    {
        Bytes png = plain;
        const std::string text = "un château, été — 夜";
        CHECK(gallery::insertPngText(png, "image_generator", text));
        CHECK(std::string(png.begin() + 37, png.begin() + 41) == "iTXt");
        CHECK(gallery::readPngText(png, "image_generator") == text);
        // A second chunk goes in front; both stay readable.
        CHECK(gallery::insertPngText(png, "parameters", "x"));
        CHECK(gallery::readPngText(png, "image_generator") == text);
        CHECK(gallery::readPngText(png, "parameters") == std::string("x"));

        // One flipped bit in the text: the chunk is refused, not returned.
        Bytes damaged = png;
        damaged[damaged.size() - (plain.size() - 33) - 6] ^= 0x01;
        CHECK(!gallery::readPngText(damaged, "image_generator"));
        // Cut anywhere: no crash, and no text unless the chunk is whole.
        for (std::size_t cut = 0; cut < png.size(); ++cut) {
            const Bytes part(png.begin(), png.begin() + static_cast<std::ptrdiff_t>(cut));
            const auto got = gallery::readPngText(part, "image_generator");
            CHECK(!got || *got == text);
        }
    }
    // Not a PNG, or a bad keyword: refused and left untouched.
    {
        Bytes jpeg{0xFF, 0xD8, 0xFF, 0xE0, 0, 16, 'J', 'F', 'I', 'F'};
        const Bytes before = jpeg;
        CHECK(!gallery::insertPngText(jpeg, "parameters", "x"));
        CHECK(jpeg == before);
        CHECK(!gallery::readPngText(jpeg, "parameters"));
        Bytes png = plain;
        CHECK(!gallery::insertPngText(png, "", "x"));
        CHECK(!gallery::insertPngText(png, std::string(80, 'k'), "x"));
        CHECK(!gallery::insertPngText(png, "clé", "x"));
        CHECK(png == plain);
        Bytes empty;
        CHECK(!gallery::insertPngText(empty, "parameters", "x"));
        CHECK(!gallery::readPngText(empty, "parameters"));
    }

    // The record: JSON round trip.
    gallery::GenerationRecord r;
    r.prompt.subject  = Token{"a knight", 1.0f};
    r.prompt.positive = {{"château", 1.3f}, {"night", 1.0f}};
    r.prompt.negative = {{"blurry", 1.0f}};
    r.modelId = "dreamshaper-8";
    r.modelName = "DreamShaper 8, pruned";
    r.modelType = "sd15";
    r.compiledPrompt = "a knight, (château:1.3), night, masterpiece";
    r.compiledNegative = "blurry";
    r.seed = 4611686018427387903LL;   // past 2^53: must not go through a double
    r.steps = 28;
    r.cfg = 7.5f;
    r.cfgRescale = 0.7f;
    r.width = 512;
    r.height = 768;
    r.loras = {{"Warrior_Couture.safetensors", 0.8f}};
    r.hires = {true, "pixel", 1.5f, 0.45f, 0, 768, 1152, {}, {}};

    const std::string json = gallery::recordToJson(r);
    // Numbers as set, not as a float prints (0.800000011920929, 1.2999999523162842).
    CHECK(json.find(R"("scale":0.8})") != std::string::npos);
    CHECK(json.find(R"("weight":1.3})") != std::string::npos);
    const auto back = gallery::recordFromJson(json);
    CHECK(back.has_value());
    if (back) {
        CHECK(back->version == gallery::kRecordVersion);
        CHECK(back->prompt.subject && back->prompt.subject->value == "a knight");
        CHECK(back->prompt.positive.size() == 2 && back->prompt.positive[0].value == "château");
        CHECK(back->prompt.positive.size() == 2
              && std::fabs(back->prompt.positive[0].weight - 1.3f) < 1e-4f);
        CHECK(back->prompt.negative.size() == 1);
        CHECK(back->modelId == "dreamshaper-8" && back->modelName == "DreamShaper 8, pruned");
        CHECK(back->modelType == "sd15");
        CHECK(back->compiledPrompt == r.compiledPrompt && back->compiledNegative == "blurry");
        CHECK(back->seed == 4611686018427387903LL);
        CHECK(back->steps == 28 && back->width == 512 && back->height == 768);
        CHECK(back->cfg == 7.5f && back->negativeCfg == 0.0f);
        CHECK(std::fabs(back->cfgRescale - 0.7f) < 1e-4f);
        CHECK(back->loras.size() == 1 && back->loras[0].file == "Warrior_Couture.safetensors");
        CHECK(back->loras.size() == 1 && std::fabs(back->loras[0].scale - 0.8f) < 1e-4f);
        CHECK(back->hires.enabled && back->hires.mode == "pixel");
        CHECK(back->hires.width == 768 && back->hires.height == 1152 && back->hires.steps == 0);
        CHECK(std::fabs(back->hires.strength - 0.45f) < 1e-4f);
        CHECK(!back->img2img.enabled);
    }

    // Lenient read; refused only when it is not a record at all.
    CHECK(!gallery::recordFromJson("not json"));
    CHECK(!gallery::recordFromJson("[1,2]"));
    CHECK(!gallery::recordFromJson(R"({"steps":20})"));              // no version
    {
        const auto odd = gallery::recordFromJson(
            R"({"version":1,"steps":"many","seed":7,"loras":[3,{"scale":1},{"file":"a.safetensors"}],
                "model":"x","img2img":{"source":"img_1.png","strength":0.6}})");
        CHECK(odd.has_value());
        if (odd) {
            CHECK(odd->steps == 0 && odd->seed == 7 && odd->modelId.empty());
            CHECK(odd->loras.size() == 1 && odd->loras[0].scale == 1.0f);
            CHECK(!odd->hires.enabled);
            CHECK(odd->img2img.enabled && odd->img2img.source == "img_1.png");
            CHECK(!odd->img2img.inpaint);
        }
        // An inpainted image says so, and the flag survives the round trip.
        gallery::GenerationRecord painted;
        painted.img2img = {true, "img_1.png", 0.75f, true, {}};
        const auto back2 = gallery::recordFromJson(gallery::recordToJson(painted));
        CHECK(back2 && back2->img2img.enabled && back2->img2img.inpaint);
        CHECK(back2 && !back2->control.enabled);
        CHECK(gallery::recordToJson(painted).find("controlnet") == std::string::npos);

        // ControlNet: written only when used, and read back.
        gallery::GenerationRecord controlled;
        controlled.steps = 20;
        controlled.control = {true, "control_v11p_sd15_canny", "canny", "photo.png",
                              controlnet::CannyEdges{0, 0}, 0.8f};
        const auto back3 = gallery::recordFromJson(gallery::recordToJson(controlled));
        CHECK(back3.has_value());
        if (back3) {
            CHECK(back3->control.enabled && back3->control.model == "control_v11p_sd15_canny");
            CHECK(back3->control.modelName == "canny" && back3->control.source == "photo.png");
            CHECK(controlnet::recordName(back3->control.image) == "canny"
                  && std::fabs(back3->control.strength - 0.8f) < 1e-4f);
        }
        CHECK(gallery::recordToParametersText(controlled).find("ControlNet: canny, ControlNet strength: 0.8")
              != std::string::npos);
        // Info row and Reuse note.
        bool row = false;
        for (const auto& r : gallery::summarize(controlled, true))
            if (r.label == "CONTROL") row = r.value == "canny, strength 0.8, edges of photo.png";
        CHECK(row);
        controlled.control.image = controlnet::AsGiven{};
        row = false;
        for (const auto& r : gallery::summarize(controlled, true))
            if (r.label == "CONTROL") row = r.value == "canny, strength 0.8, photo.png";
        CHECK(row);
        controlled.control.image = controlnet::PoseOf{"dwpose", false};
        row = false;
        for (const auto& r : gallery::summarize(controlled, true))
            if (r.label == "CONTROL") row = r.value == "canny, strength 0.8, pose of photo.png";
        CHECK(row);
        {
            const auto posed = gallery::recordFromJson(gallery::recordToJson(controlled));
            CHECK(posed && (posed->control.image == controlnet::ImageSpec{controlnet::PoseOf{"dwpose", false}}));
        }
        // Reuse of a pose: its detector is looked for among those installed.
        {
            const auto with = gallery::planReuse(controlled, {}, 0, {}, {{"control_v11p_sd15_canny"}, true, {"dwpose"}, {}});
            const auto poseNotes = [](const gallery::ReusePlan& p) {
                return std::count_if(p.notes.begin(), p.notes.end(), [](const std::string& n) {
                    return n.rfind("Pose detector", 0) == 0; });
            };
            CHECK(with.controlOn && !with.controlOtherDetector && poseNotes(with) == 0);
            const auto without = gallery::planReuse(controlled, {}, 0, {}, {{"control_v11p_sd15_canny"}, true, {"other"}, {}});
            CHECK(without.controlOn && without.controlOtherDetector);
            CHECK(poseNotes(without) == 1 && without.notes.back() == "Pose detector not installed: dwpose");
            controlled.control.image = controlnet::DepthOf{"da"};
            const auto depthGone = gallery::planReuse(controlled, {}, 0, {}, {{"control_v11p_sd15_canny"}, true, {"da"}, {}});
            CHECK(depthGone.controlOtherDetector && depthGone.notes.back() == "Depth detector not installed: da");
            CHECK(!gallery::planReuse(controlled, {}, 0, {}, {{"control_v11p_sd15_canny"}, true, {}, {"da"}}).controlOtherDetector);
            bool depthRow = false;
            for (const auto& r : gallery::summarize(controlled, true))
                if (r.label == "CONTROL") depthRow = r.value == "canny, strength 0.8, depth of photo.png";
            CHECK(depthRow);
            controlled.control.image = controlnet::PoseOf{};      // no detector recorded: nothing to look for
            CHECK(!gallery::planReuse(controlled, {}, 0, {}, {{"control_v11p_sd15_canny"}, true, {}, {}}).controlOtherDetector);
        }
        // Reuse: on only with the ControlNet installed and the image found.
        controlled.control.image = controlnet::CannyEdges{60, 120};
        const auto back4 = gallery::recordFromJson(gallery::recordToJson(controlled));
        CHECK((back4 && back4->control.image == controlnet::ImageSpec{controlnet::CannyEdges{60, 120}}));
        const auto has = [](const gallery::ReusePlan& p, const std::string& text) {
            return std::find(p.notes.begin(), p.notes.end(), text) != p.notes.end();
        };
        const gallery::ReusePlan none = gallery::planReuse(controlled, {}, 0, {});
        CHECK(!none.controlOn && has(none, "ControlNet not installed: canny")
              && has(none, "ControlNet image not found: photo.png"));
        const gallery::ReusePlan noImage =
            gallery::planReuse(controlled, {}, 0, {}, {{"control_v11p_sd15_canny"}, false, {}, {}});
        CHECK(!noImage.controlOn && !has(noImage, "ControlNet not installed: canny")
              && has(noImage, "ControlNet image not found: photo.png"));
        const gallery::ReusePlan all =
            gallery::planReuse(controlled, {}, 0, {}, {{"other", "control_v11p_sd15_canny"}, true, {}, {}});
        CHECK(all.controlOn);
        for (const auto& n : all.notes) CHECK(n.find("ControlNet") == std::string::npos);
        CHECK(!gallery::planReuse(gallery::GenerationRecord{}, {}, 0, {}, {{"x"}, true, {}, {}}).controlOn);
    }
    // A file name that is not UTF-8 must not throw.
    {
        gallery::GenerationRecord bad;
        bad.loras = {{std::string("caf\xE9.safetensors"), 1.0f}};
        CHECK(!throws([&] { (void)gallery::recordToJson(bad); }));
        CHECK(gallery::recordFromJson(gallery::recordToJson(bad)).has_value());
    }

    // The text other tools read.
    {
        const std::string text = gallery::recordToParametersText(r);
        CHECK(text == "a knight, (château:1.3), night, masterpiece <lora:Warrior_Couture:0.8>\n"
                      "Negative prompt: blurry\n"
                      "Steps: 28, Sampler: DPM++ 2M Karras, CFG scale: 7.5, "
                      "Seed: 4611686018427387903, Size: 512x768, Model: DreamShaper 8  pruned, "
                      "CFG Rescale: 0.7, Denoising strength: 0.45, Hires upscale: 1.5, "
                      "Hires steps: 28, Hires upscaler: Bicubic");
        // Hires mode "upscaler": the upscaler is recorded and named; the other
        // modes do not write the two fields.
        CHECK(gallery::recordToJson(r).find("upscalerName") == std::string::npos);
        gallery::GenerationRecord up = r;
        up.hires.mode = "upscaler";
        up.hires.upscaler = "realesrgan_x4plus";
        up.hires.upscalerName = "Real-ESRGAN x4plus, big";
        const auto upBack = gallery::recordFromJson(gallery::recordToJson(up));
        CHECK(upBack && upBack->hires.mode == "upscaler" && upBack->hires.upscaler == "realesrgan_x4plus"
              && upBack->hires.upscalerName == "Real-ESRGAN x4plus, big");
        CHECK(gallery::recordToParametersText(up).ends_with(", Hires upscaler: Real-ESRGAN x4plus  big"));
        bool hiresRow = false;
        for (const auto& row : gallery::summarize(up, true))
            if (row.value.find("upscaler Real-ESRGAN x4plus, big, strength 0.45") != std::string::npos) hiresRow = true;
        CHECK(hiresRow);
        up.hires.upscalerName.clear();
        CHECK(gallery::recordToParametersText(up).ends_with("Hires upscaler: realesrgan_x4plus"));
        gallery::GenerationRecord edit;
        edit.compiledPrompt = "a cat";
        edit.steps = 20; edit.cfg = 7.0f; edit.seed = 1; edit.width = 512; edit.height = 512;
        edit.img2img = {true, "img_1.png", 0.6f, false, {}};
        CHECK(gallery::recordToParametersText(edit)
              == "a cat\nNegative prompt: \nSteps: 20, Sampler: DPM++ 2M Karras, CFG scale: 7, "
                 "Seed: 1, Size: 512x512, Denoising strength: 0.6");
    }

    // On disk: both chunks, read without loading the picture.
    {
        Bytes png = plain;
        CHECK(gallery::embedRecord(png, r));
        const fs::path file = tmp / "with_data.png";
        std::ofstream(file, std::ios::binary)
            .write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
        const auto fromFile = gallery::readRecord(file);
        CHECK(fromFile && fromFile->seed == r.seed && fromFile->modelId == r.modelId);
        CHECK(gallery::readPngText(file, gallery::kParametersKeyword)
              == gallery::recordToParametersText(r));
        CHECK(gallery::readPngText(file, gallery::kRecordKeyword) == gallery::recordToJson(r));

        const fs::path bare = tmp / "without_data.png";
        std::ofstream(bare, std::ios::binary)
            .write(reinterpret_cast<const char*>(plain.data()), static_cast<std::streamsize>(plain.size()));
        CHECK(!gallery::readRecord(bare));
        CHECK(!gallery::readRecord(tmp / "missing.png"));

        // A file cut in the middle of the record.
        const fs::path cut = tmp / "cut.png";
        std::ofstream(cut, std::ios::binary).write(reinterpret_cast<const char*>(png.data()), 80);
        CHECK(!gallery::readRecord(cut));

        Bytes notPng{'h', 'e', 'l', 'l', 'o'};
        CHECK(!gallery::embedRecord(notPng, r));
        CHECK(notPng.size() == 5);
    }

    // The rows of the Info column.
    {
        const auto text = [](const std::vector<gallery::InfoRow>& rows) {
            std::string out;
            for (const auto& row : rows)
                out += row.label + (row.block ? "*" : "") + "=" + row.value + "\n";
            return out;
        };
        // The prompt as typed (no "masterpiece" booster), the model's saved name.
        CHECK(text(gallery::summarize(r, true)) ==
              "PROMPT*=a knight, (château:1.3), night\n"
              "NEGATIVE*=blurry\n"
              "MODEL=DreamShaper 8, pruned\n"
              "SEED=4611686018427387903\n"
              "STEPS=28\n"
          "SAMPLER=DPM++ 2M Karras\n"
              "CFG=7.5, rescale 0.7\n"
              "SIZE=512 \xc3\x97 768\n"
              "HIRES=768 \xc3\x97 1152, pixel, strength 0.45\n"
              "LORA=Warrior_Couture  0.8\n");
        CHECK(text(gallery::summarize(r, false)).find("MODEL=DreamShaper 8, pruned (not installed)\n")
              != std::string::npos);

        // No typed prompt in the record: the compiled strings; rows that do not
        // apply are left out.
        gallery::GenerationRecord edit;
        edit.compiledPrompt = "a cat";
        edit.modelId = "some-model";
        edit.steps = 20; edit.cfg = 7.0f; edit.negativeCfg = 5.0f; edit.seed = 1;
        edit.width = 512; edit.height = 512;
        edit.img2img = {true, "img_1.png", 0.6f, false, {}};
        CHECK(text(gallery::summarize(edit, true)) ==
              "PROMPT*=a cat\n"
              "MODEL=some-model\n"
              "SEED=1\n"
              "STEPS=20\n"
          "SAMPLER=DPM++ 2M Karras\n"
              "CFG=7, negative 5\n"
              "SIZE=512 \xc3\x97 512\n"
              "SOURCE=img_1.png, strength 0.6\n");
        CHECK(text(gallery::summarize(gallery::GenerationRecord{}, true)).find("PROMPT*=(empty)\nMODEL=(unknown)\n") == 0);

        // An upscaled copy: the source's data, plus what the upscale did.
        gallery::GenerationRecord up = edit;
        up.img2img = {};
        up.upscale = {true, "realesrgan_x4plus", "Real-ESRGAN x4plus", 2, "img_7.png", 1024, 1024};
        CHECK(text(gallery::summarize(up, true)) ==
              "PROMPT*=a cat\n"
              "MODEL=some-model\n"
              "SEED=1\n"
              "STEPS=20\n"
          "SAMPLER=DPM++ 2M Karras\n"
              "CFG=7, negative 5\n"
              "SIZE=512 \xc3\x97 512\n"
              "UPSCALE=\xc3\x97" "2 to 1024 \xc3\x97 1024, Real-ESRGAN x4plus\n"
              "FROM=img_7.png\n");
        CHECK(gallery::recordToParametersText(up).ends_with(
              "Size: 512x512, Postprocess upscale by: 2, Postprocess upscaler: Real-ESRGAN x4plus"));
        const auto back = gallery::recordFromJson(gallery::recordToJson(up));
        CHECK(back && back->upscale.enabled && back->upscale.model == "realesrgan_x4plus"
              && back->upscale.modelName == "Real-ESRGAN x4plus" && back->upscale.scale == 2
              && back->upscale.source == "img_7.png"
              && back->upscale.width == 1024 && back->upscale.height == 1024);
        // A record written before the upscaler existed has no such block.
        const auto plain = gallery::recordFromJson(gallery::recordToJson(edit));
        CHECK(plain && !plain->upscale.enabled);
        CHECK(gallery::recordToJson(edit).find("upscale") == std::string::npos);

        // A detailed copy: the source's data, plus what the detailer did.
        gallery::GenerationRecord det = edit;
        det.img2img = {};
        det.detail  = {true, "img_7.png", "dwpose", 0.4f, 2, 1};
        CHECK(text(gallery::summarize(det, true)).ends_with(
              "SIZE=512 \xc3\x97 512\n"
              "DETAIL=2 faces, 1 hand redrawn, strength 0.4\n"
              "FROM=img_7.png\n"));
        const auto detBack = gallery::recordFromJson(gallery::recordToJson(det));
        CHECK(detBack && detBack->detail.enabled && detBack->detail.source == "img_7.png"
              && detBack->detail.detector == "dwpose" && std::fabs(detBack->detail.strength - 0.4f) < 1e-4f
              && detBack->detail.faces == 2 && detBack->detail.hands == 1);
        CHECK(plain && !plain->detail.enabled);
        CHECK(gallery::recordToJson(edit).find("detail") == std::string::npos);
    }

    // Reuse: what goes back in the settings panel.
    {
        using Models = std::vector<gallery::ReuseModel>;
        const Models models{{"other-model", true}, {"dreamshaper-8", true}, {"no-lora-model", false}};
        const std::vector<std::string> loraFiles{
            "loras/goblin.safetensors", "C:\\loras\\Warrior_Couture.safetensors"};

        // Everything is there: the image's model, its LoRA, no note.
        auto plan = gallery::planReuse(r, models, 0, loraFiles);
        CHECK(plan.positive == "a knight, (château:1.3), night");   // as typed: no booster
        CHECK(plan.negative == "blurry");
        CHECK(plan.modelIndex == 1);
        CHECK(plan.loras.size() == 1 && plan.loras[0].index == 1);
        CHECK(plan.loras.size() == 1 && std::fabs(plan.loras[0].scale - 0.8f) < 1e-6f);
        CHECK(plan.notes.empty());

        // A classic prompt is not in blocks; one written in blocks says so, keeps
        // its cut through the record's JSON, and reads as the same one text.
        CHECK(!plan.inBlocks);
        {
            gallery::GenerationRecord blocks = r;
            prompt_blocks::Texts t; t[0] = "a knight"; t[3] = "(château:1.3), night";
            blocks.prompt = prompt_blocks::fromTexts(t, "blurry");
            const auto back = gallery::recordFromJson(gallery::recordToJson(blocks));
            CHECK(back && prompt_blocks::valid(back->prompt) && prompt_blocks::toTexts(back->prompt) == t);
            const auto bp = gallery::planReuse(*back, models, 0, loraFiles);
            CHECK(bp.inBlocks && bp.positive == "a knight, (château:1.3), night" && bp.negative == "blurry");
        }

        // The LoRA file is gone: named, not ticked.
        plan = gallery::planReuse(r, models, 0, {"loras/goblin.safetensors"});
        CHECK(plan.modelIndex == 1 && plan.loras.empty());
        CHECK(plan.notes == std::vector<std::string>{"LoRA not found: Warrior_Couture"});

        // The model is gone: the current one stays and is named.
        const Models without{{"other-model", true}, {"no-lora-model", false}};
        plan = gallery::planReuse(r, without, 0, loraFiles);
        CHECK(plan.modelIndex == 0 && plan.loras.size() == 1);
        CHECK(plan.notes == std::vector<std::string>{"Model not installed: DreamShaper 8, pruned"});
        // ... and when the current one takes no LoRA, none is ticked.
        plan = gallery::planReuse(r, without, 1, loraFiles);
        CHECK(plan.modelIndex == 1 && plan.loras.empty());
        CHECK(plan.notes == (std::vector<std::string>{
            "Model not installed: DreamShaper 8, pruned",
            "LoRAs not applied: the selected model takes none"}));
        // No model at all.
        plan = gallery::planReuse(r, {}, -1, loraFiles);
        CHECK(plan.modelIndex == -1 && plan.loras.empty() && plan.notes.size() == 2);

        // Made with Edit, no typed prompt: compiled strings, the source is named.
        gallery::GenerationRecord edit;
        edit.compiledPrompt = "a cat, masterpiece";
        edit.compiledNegative = "blurry";
        edit.modelId = "other-model";
        edit.img2img = {true, "img_1.png", 0.6f, false, {}};
        plan = gallery::planReuse(edit, models, 2, loraFiles);
        CHECK(plan.positive == "a cat, masterpiece" && plan.negative == "blurry");
        CHECK(plan.modelIndex == 0 && plan.loras.empty());
        CHECK(plan.notes == std::vector<std::string>{
            "Made with Edit from img_1.png: the source is not restored"});
        edit.img2img.inpaint = true;
        plan = gallery::planReuse(edit, models, 2, loraFiles);
        CHECK(plan.notes == std::vector<std::string>{
            "Inpainted from img_1.png: the source and the mask are not restored"});
        bool sourceRow = false;
        for (const auto& row : gallery::summarize(edit, true))
            if (row.label == "SOURCE") sourceRow = row.value == "img_1.png, strength 0.6, inpainted";
        CHECK(sourceRow);
    }
}

// An OS dialog off the UI thread: one at a time, the answer taken once, and
// nothing waits for a dialog that is still open.
static void testDialogTask() {
    const auto waitFor = [](const auto& done) {
        for (int i = 0; i < 4000 && !done(); ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        return done();
    };
    DialogTask<std::string> dialog;
    CHECK(!dialog.open() && !dialog.poll());

    auto release = std::make_shared<std::atomic<bool>>(false);
    CHECK(dialog.start([release] {
        while (!release->load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        return std::string("picked.png");
    }));
    CHECK(dialog.open());
    CHECK(!dialog.poll());                                        // still open: no answer, no wait
    CHECK(!dialog.start([] { return std::string("second"); }));   // one at a time
    release->store(true);
    // waitFor asks once more after a yes: the answer taken is kept.
    std::optional<std::string> answer;
    const auto taken = [&] {
        if (auto a = dialog.poll()) answer = std::move(a);
        return answer.has_value();
    };
    CHECK(waitFor(taken));
    CHECK(answer && *answer == "picked.png");
    CHECK(!dialog.open() && !dialog.poll());                      // taken once

    // A dialog closed without a choice, and one that throws: an empty answer.
    answer.reset();
    CHECK(dialog.start([] { return std::string("x").substr(1); }));
    CHECK(waitFor(taken) && answer->empty());
    answer.reset();
    CHECK(dialog.start([]() -> std::string { throw std::runtime_error("no dialog"); }));
    CHECK(waitFor(taken) && answer->empty());

    // Destroyed with its dialog open: returns at once, the thread ends later.
    auto held = std::make_shared<std::atomic<bool>>(false);
    auto ended = std::make_shared<std::atomic<bool>>(false);
    {
        DialogTask<int> open;
        CHECK(open.start([held, ended] {
            while (!held->load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            ended->store(true);
            return 1;
        }));
    }
    CHECK(!ended->load());
    held->store(true);
    CHECK(waitFor([&] { return ended->load(); }));
}

// The Linux file chooser: zenity as an argument vector (no shell, so no
// quoting), and its answer picked out of what it wrote.
static void testZenityCommand() {
    using platform::zenityArgs;
    using platform::chosenPath;
    using Args = std::vector<std::string>;

    CHECK((zenityArgs("Select folder", true, {}, "") ==
           Args{"zenity", "--file-selection", "--directory", "--title=Select folder"}));
    CHECK((zenityArgs("Select the control image", false,
                      {"Images", {"*.png", "*.jpg"}}, "") ==
           Args{"zenity", "--file-selection", "--title=Select the control image",
                "--file-filter=Images | *.png *.jpg"}));
    // The start folder is one argument whatever it holds, with one slash at its end.
    CHECK((zenityArgs("t", true, {}, "/home/o'brien/my images").back() == "--filename=/home/o'brien/my images/"));
    CHECK((zenityArgs("t", true, {}, "/a/b/").back() == "--filename=/a/b/"));
    CHECK((zenityArgs("t", false, {"Safetensors files", {"*.safetensors"}}, "/m; rm -rf $HOME") ==
           Args{"zenity", "--file-selection", "--title=t",
                "--file-filter=Safetensors files | *.safetensors", "--filename=/m; rm -rf $HOME/"}));

    const auto exists = [](const std::string& p) { return p == "/out/a.png" || p == "/out/it's here"; };
    CHECK(chosenPath({"/out/a.png"}, exists) == "/out/a.png");
    CHECK(chosenPath({"/out/it's here\r"}, exists) == "/out/it's here");
    // GTK warnings before and after the answer, and empty lines.
    CHECK(chosenPath({"Gtk-Message: 12:00:00.000: GtkDialog mapped without a transient parent.",
                      "/out/a.png", "", "(zenity:42): Gtk-WARNING **: something"}, exists) == "/out/a.png");
    // Closed without a choice: nothing that exists.
    CHECK(chosenPath({}, exists).empty());
    CHECK(chosenPath({"(zenity:42): Gtk-WARNING **: cannot open display"}, exists).empty());
}

static void testThumbnailQueue() {
    using Queue = gallery::WorkQueue<int, int>;
    const auto waitFor = [](const auto& done) {
        for (int i = 0; i < 4000 && !done(); ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        return done();
    };

    // Never more jobs at once than workers; every result is delivered once.
    {
        Queue q(3);
        CHECK(q.workerCount() == 3);
        std::atomic<int> running{0}, peak{0};
        for (int i = 0; i < 40; ++i)
            q.submit(i, [&running, &peak, i] {
                const int now = ++running;
                int seen = peak.load();
                while (now > seen && !peak.compare_exchange_weak(seen, now)) {}
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                --running;
                return i * 2;
            });
        std::vector<std::pair<int, int>> got;
        CHECK(waitFor([&] {
            for (auto& r : q.takeResults()) got.push_back(r);
            return got.size() == 40;
        }));
        CHECK(peak.load() <= 3 && peak.load() >= 1);
        CHECK(q.pending() == 0 && q.takeResults().empty());
        std::vector<bool> seen(40, false);
        for (const auto& [k, v] : got) { CHECK(v == k * 2 && !seen[k]); seen[k] = true; }
    }

    // One worker runs jobs in submission order (newest-first = display order).
    {
        Queue q(1);
        for (int i = 0; i < 10; ++i) q.submit(i, [i] { return i; });
        std::vector<int> order;
        CHECK(waitFor([&] {
            for (auto& r : q.takeResults()) order.push_back(r.first);
            return order.size() == 10;
        }));
        for (int i = 0; i < static_cast<int>(order.size()); ++i) CHECK(order[i] == i);
    }

    // clear() returns at once and drops what has not started; a throwing job
    // delivers nothing and does not take the pool down; destruction does not
    // run the jobs still queued.
    std::atomic<int>  started{0};
    std::atomic<bool> release{false};   // outlive the queue: its jobs read them
    std::thread       releaser;
    {
        Queue q(1);
        const auto blocker = [&] {
            ++started;
            while (!release) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            return 1;
        };
        q.submit(0, blocker);
        CHECK(waitFor([&] { return started.load() == 1; }));
        for (int i = 1; i <= 20; ++i) q.submit(i, [&started] { ++started; return 0; });
        CHECK(q.pending() == 21);
        q.clear();                                   // must not wait for the blocker
        CHECK(q.pending() == 1);
        q.submit(100, []() -> int { throw std::runtime_error("decode failed"); });
        q.submit(101, [] { return 7; });
        release = true;
        std::vector<std::pair<int, int>> got;
        CHECK(waitFor([&] {
            for (auto& r : q.takeResults()) got.push_back(r);
            return got.size() == 2;                  // the blocker and job 101
        }));
        CHECK(started.load() == 1);                  // none of the 20 cleared jobs ran
        CHECK(got.size() == 2 && got[0].first == 0 && got[1] == std::make_pair(101, 7));

        release = false;
        q.submit(200, blocker);
        CHECK(waitFor([&] { return started.load() == 2; }));
        for (int i = 0; i < 20; ++i) q.submit(300 + i, [&started] { ++started; return 0; });
        // Let the running job end only once the destructor is already waiting
        // on it, so the 20 queued jobs can only be skipped by the destructor.
        releaser = std::thread([&release] {
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
            release = true;
        });
    }   // ~WorkQueue: drops the queue, waits for the running job only
    releaser.join();
    CHECK(started.load() == 2);

    // Reuse across refreshes: same path AND same file time keeps its thumbnail.
    struct Item {
        std::string path;
        fs::file_time_type modified{};
        std::shared_ptr<int> thumbnail;
    };
    const fs::file_time_type t0{}, t1 = t0 + std::chrono::seconds(5);
    std::vector<Item> old = {
        {"kept.png",    t0, std::make_shared<int>(1)},
        {"changed.png", t0, std::make_shared<int>(2)},
        {"deleted.png", t0, std::make_shared<int>(3)},
        {"loading.png", t0, nullptr},               // was still queued
    };
    std::vector<Item> fresh = {
        {"new.png", t1, nullptr}, {"kept.png", t0, nullptr},
        {"changed.png", t1, nullptr}, {"loading.png", t0, nullptr},
    };
    const std::vector<std::size_t> missing = gallery::carryOverThumbnails(old, fresh);
    CHECK(fresh[1].thumbnail && *fresh[1].thumbnail == 1);
    CHECK(!fresh[0].thumbnail && !fresh[2].thumbnail && !fresh[3].thumbnail);
    CHECK((missing == std::vector<std::size_t>{0, 2, 3}));
    std::vector<Item> none;
    CHECK(gallery::carryOverThumbnails(none, none).empty());
}

// ── Import plan: model id, resume and collision rules ─────────────────────────
static void testImportPlan(const fs::path& tmp) {
    using namespace import_plan;
    const fs::path managed = tmp / "plan_managed";
    const fs::path srcDir  = tmp / "plan_src";
    fs::create_directories(managed);
    fs::create_directories(srcDir / "other");
    const auto writeFile = [](const fs::path& p, const std::string& body) {
        std::ofstream(p, std::ios::binary) << body;
    };
    const auto plan = [&](const fs::path& src, const std::vector<std::string>& reg = {}) {
        return planImport(managed, src, fingerprintOf(src), reg);
    };

    CHECK(sanitizeId("my model-v2.1") == "my_model-v2_1");
    CHECK(sanitizeId("my model") == sanitizeId("my_model"));   // why the fingerprint exists
    // Names Windows refuses as a folder, and a name long enough to pass its
    // path limit once the files of the model are under it.
    CHECK(sanitizeId("con") == "model_con" && sanitizeId("AUX") == "model_AUX");
    CHECK(sanitizeId("Nul") == "model_Nul" && sanitizeId("com1") == "model_com1");
    CHECK(sanitizeId("LPT9") == "model_LPT9");
    CHECK(sanitizeId("com0") == "com0" && sanitizeId("com10") == "com10");
    CHECK(sanitizeId("console") == "console" && sanitizeId("con_v2") == "con_v2");
    CHECK(sanitizeId(std::string(200, 'a')) == std::string(kMaxIdLength, 'a'));
    CHECK(sanitizeId(std::string(kMaxIdLength, 'b')).size() == kMaxIdLength);
    CHECK(controlNetId("aux") == "model_aux");

    // export.log is appended across runs; each run starts with this line.
    CHECK(runHeader("2026-12-03 21:04:05", "my model.safetensors", true)
          == "===== import 2026-12-03 21:04:05 | my model.safetensors | resume =====");
    CHECK(runHeader("2026-12-03 21:04:05", "a.safetensors", false)
          == "===== import 2026-12-03 21:04:05 | a.safetensors | full =====");

    // The dialog's status line skips Python warnings and the source line under them.
    CHECK(statusLine({}).empty());
    CHECK(statusLine({"[3/5  UNet]"}) == "[3/5  UNet]");
    CHECK(statusLine({"[3/5  UNet]",
                      R"(C:\env\Lib\site-packages\diffusers\unet_2d_condition.py:1109: TracerWarning: Converting a tensor)",
                      "  if dim % default_overall_up_factor != 0:",
                      "/env/lib/downsampling.py:136: UserWarning: x",
                      "  assert hidden_states.shape[1] == self.channels"}) == "[3/5  UNet]");
    // An indented line that follows no warning is a status like any other.
    CHECK(statusLine({"[3/5  UNet]", "  Saved unet.onnx  (12 MB)"}) == "  Saved unet.onnx  (12 MB)");
    CHECK(statusLine({"a.py:1: UserWarning: x", "  src"}).empty());

    const fs::path a = srcDir / "my model.safetensors";
    const fs::path b = srcDir / "my_model.safetensors";        // same id, other content
    writeFile(a, "AAAA");
    writeFile(b, "BBBBBBBB");
    const SourceFingerprint fa = fingerprintOf(a), fb = fingerprintOf(b);
    CHECK(fa.size == 4 && fb.size == 8 && !fa.sameSource(fb));

    // Absent directory: plain export under the base id.
    {
        const Plan p = plan(a);
        CHECK(p.id == "my_model" && p.mode == Mode::Fresh && p.outDir == managed / "my_model");
    }

    // Unfinished export of this same file: resume. Fingerprint round-trips.
    const fs::path dirA = managed / "my_model";
    fs::create_directories(dirA);
    writeFingerprint(dirA, fa);
    writeFile(dirA / "text_encoder.onnx", "x");
    {
        const auto back = readFingerprint(dirA);
        CHECK(back && back->sameSource(fa) && back->path == a.string());
        CHECK(plan(a).mode == Mode::Resume && plan(a).id == "my_model");
    }
    // Moving the checkpoint keeps it the same model (path is not compared).
    {
        const fs::path moved = srcDir / "other" / "my model.safetensors";
        fs::copy_file(a, moved);
        fs::last_write_time(moved, fs::last_write_time(a));
        CHECK(plan(moved).mode == Mode::Resume && plan(moved).id == "my_model");
    }
    // A DIFFERENT file with the same id must not resume into A's components: it
    // gets its own directory, and finds it again on its next import.
    {
        const Plan p = plan(b);
        CHECK(p.id == "my_model_2" && p.mode == Mode::Fresh);
        fs::create_directories(p.outDir);
        writeFingerprint(p.outDir, fb);
        CHECK(plan(b).id == "my_model_2" && plan(b).mode == Mode::Resume);
        CHECK(plan(b).resume && !plan(b).staged() && plan(b).exportDir == p.outDir);
        writeFile(p.outDir / "model.json", "{}");
        CHECK(plan(b).id == "my_model_2" && plan(b).mode == Mode::Reimport);
    }
    // Finished export of the same file: the model exists, so the new export is
    // made in a staging directory next to it, never over it.
    writeFile(dirA / "model.json", "{}");
    CHECK(plan(a).id == "my_model" && plan(a).mode == Mode::Reimport);
    {
        const fs::path staging = managed / "my_model.staging";
        Plan p = plan(a);
        CHECK(p.staged() && p.outDir == dirA && p.exportDir == staging);
        CHECK(!p.resume && !p.wipeExportDir);                 // no staging yet: full export
        // Cancelled or failed re-import of this file: its staging is resumed,
        // with or without a model.json in it.
        fs::create_directories(staging);
        writeFingerprint(staging, fa);
        p = plan(a);
        CHECK(p.mode == Mode::Reimport && p.exportDir == staging && p.resume && !p.wipeExportDir);
        writeFile(staging / "model.json", "{}");
        CHECK(plan(a).resume && !plan(a).wipeExportDir);
        // Staging left by another file, or of unknown origin: emptied first.
        writeFingerprint(staging, fb);
        p = plan(a);
        CHECK(p.exportDir == staging && !p.resume && p.wipeExportDir);
        fs::remove(staging / kFingerprintFile);
        CHECK(!plan(a).resume && plan(a).wipeExportDir);

        // The swap: the staged export becomes the model, the old one is gone.
        writeFingerprint(staging, fa);
        writeFile(staging / "unet.onnx", "NEW");
        writeFile(dirA / "unet.onnx", "OLD");
        writeFile(dirA / "only_in_old.txt", "x");
        fs::create_directories(managed / "my_model.old");     // left by an interrupted swap
        writeFile(managed / "my_model.old" / "junk", "x");
        writeFingerprint(managed / "my_model.old", fa);       // a model an import made
        swapStaged(dirA, staging);
        const auto read = [](const fs::path& f) {
            std::ifstream in(f, std::ios::binary);
            return std::string(std::istreambuf_iterator<char>(in), {});
        };
        CHECK(read(dirA / "unet.onnx") == "NEW" && !fs::exists(dirA / "only_in_old.txt"));
        CHECK(!fs::exists(staging) && !fs::exists(managed / "my_model.old"));
        CHECK(plan(a).mode == Mode::Reimport && !plan(a).resume && !plan(a).wipeExportDir);

        // A swap that cannot move the new export in leaves the model as it was.
        bool threw = false;
        try { swapStaged(dirA, managed / "no_such_staging"); }
        catch (const fs::filesystem_error&) { threw = true; }
        CHECK(threw && read(dirA / "unet.onnx") == "NEW");
        CHECK(!fs::exists(managed / "my_model.old"));
        // And one that cannot move the old model aside changes nothing.
        threw = false;
        try { swapStaged(managed / "no_such_model", staging); }
        catch (const fs::filesystem_error&) { threw = true; }
        CHECK(threw);

        // App start: staging directories go, models and `.old` directories stay.
        // A `.staging` directory without the fingerprint was not made by an
        // import (the ControlNet folder is a setting): it stays too.
        fs::create_directories(staging);
        writeFingerprint(staging, fa);
        writeFile(staging / "unet.onnx", "HALF");
        fs::create_directories(managed / "other.staging" / "sub");
        writeFile(managed / "other.staging" / kFingerprintFile, "{ cut");   // present is enough
        fs::create_directories(managed / "foreign.staging" / "sub");
        writeFile(managed / "foreign.staging" / "sub" / "data", "x");
        fs::create_directories(managed / "my_model.old");
        writeFile(managed / "file.staging", "not a directory");
        const std::vector<std::string> removed = removeStagingDirs(managed);
        CHECK(removed == std::vector<std::string>({"my_model.staging", "other.staging"}));
        CHECK(!fs::exists(staging) && !fs::exists(managed / "other.staging"));
        CHECK(fs::exists(dirA / "unet.onnx") && fs::exists(managed / "my_model.old")
              && fs::exists(managed / "file.staging")
              && fs::exists(managed / "foreign.staging" / "sub" / "data"));
        fs::remove_all(managed / "my_model.old");
        fs::remove(managed / "file.staging");
        CHECK(removeStagingDirs(managed).empty());
        fs::remove_all(managed / "foreign.staging");

        // App start, the `.old` directories. A swap that died between its two
        // renames: the model is only in `<id>.old`, and comes back.
        fs::rename(dirA, managed / "my_model.old");
        ReplacedRecovery r = recoverReplaced(managed);
        CHECK(r.restored == std::vector<std::string>({"my_model"}) && r.removed.empty() && r.kept.empty());
        CHECK(read(dirA / "unet.onnx") == "NEW" && !fs::exists(managed / "my_model.old"));
        CHECK(plan(a).id == "my_model" && plan(a).mode == Mode::Reimport);
        // A swap that died before its last step: the new model is in, the old goes.
        fs::create_directories(managed / "my_model.old");
        writeFingerprint(managed / "my_model.old", fa);
        writeFile(managed / "my_model.old" / "unet.onnx", "OLD");
        r = recoverReplaced(managed);
        CHECK(r.removed == std::vector<std::string>({"my_model"}) && r.restored.empty() && r.kept.empty());
        CHECK(read(dirA / "unet.onnx") == "NEW" && !fs::exists(managed / "my_model.old"));
        // An unfinished export where the model was: `.old` may be the only whole
        // copy, nothing is touched.
        fs::create_directories(managed / "half");
        writeFile(managed / "half" / "unet.onnx", "HALF");
        fs::create_directories(managed / "half.old");
        writeFile(managed / "half.old" / "model.json", "{}");   // a model from before fingerprints
        r = recoverReplaced(managed);
        CHECK(r.kept == std::vector<std::string>({"half"}) && r.restored.empty() && r.removed.empty());
        CHECK(fs::exists(managed / "half.old" / "model.json") && read(managed / "half" / "unet.onnx") == "HALF");
        fs::remove_all(managed / "half");
        CHECK(recoverReplaced(managed).restored == std::vector<std::string>({"half"}));
        CHECK(fs::exists(managed / "half" / "model.json"));
        fs::remove_all(managed / "half");
        // A `.old` directory that no import made is not ours: left alone at
        // start, and a swap does not delete it (it fails, the model unchanged).
        fs::create_directories(managed / "notes.old");
        writeFile(managed / "notes.old" / "todo.txt", "x");
        fs::create_directories(managed / "my_model.old");
        writeFile(managed / "my_model.old" / "todo.txt", "x");
        r = recoverReplaced(managed);
        CHECK(r.restored.empty() && r.removed.empty() && r.kept.empty());
        CHECK(fs::exists(managed / "notes.old" / "todo.txt") && !fs::exists(managed / "notes"));
        fs::create_directories(staging);
        writeFingerprint(staging, fa);
        threw = false;
        try { swapStaged(dirA, staging); }
        catch (const fs::filesystem_error&) { threw = true; }
        CHECK(threw && read(dirA / "unet.onnx") == "NEW" && fs::exists(staging));
        CHECK(fs::exists(managed / "my_model.old" / "todo.txt"));
        fs::remove_all(managed / "notes.old");
        fs::remove_all(managed / "my_model.old");
        fs::remove_all(staging);
        CHECK(recoverReplaced(managed / "no_such_dir").restored.empty());
        CHECK(removeStagingDirs(managed / "no_such_dir").empty());
    }

    // An export that ran to its end (the capabilities block is written last) and
    // is not in the registry: registered as it is, nothing exported again.
    // Registered, it is a re-import like any other. A model.json without the
    // block (written before the validation and the inference check) is not
    // "finished": that stays a re-import.
    {
        const fs::path done = srcDir / "done.safetensors";
        writeFile(done, "DDDDD");
        const fs::path doneDir = managed / "done";
        fs::create_directories(doneDir);
        writeFingerprint(doneDir, fingerprintOf(done));
        writeFile(doneDir / "model.json", R"({"type":"sdxl"})");
        CHECK(!exportFinished(doneDir) && plan(done).mode == Mode::Reimport);
        writeFile(doneDir / "model.json", R"({"type":"sdxl","capabilities":{"verified":true}})");
        CHECK(exportFinished(doneDir));
        Plan p = plan(done);
        CHECK(p.id == "done" && p.mode == Mode::AlreadyExported);
        CHECK(p.outDir == doneDir && !p.staged() && !p.resume && !p.wipeExportDir);
        p = plan(done, {"done"});
        CHECK(p.mode == Mode::Reimport && p.staged());
        writeFile(doneDir / "model.json", R"({"type":"sdxl","capabilities": )");   // cut
        CHECK(!exportFinished(doneDir) && plan(done).mode == Mode::Reimport);
        CHECK(!exportFinished(managed / "no_such_model"));

        // What a lost registry is rebuilt from: finished exports an import made.
        writeFile(doneDir / "model.json", R"({"type":"sdxl","capabilities":{}})");
        fs::create_directories(managed / "done.old");                       // never a model
        writeFingerprint(managed / "done.old", fingerprintOf(done));
        writeFile(managed / "done.old" / "model.json", R"({"type":"sdxl","capabilities":{}})");
        fs::create_directories(managed / "nofp");                           // no fingerprint
        writeFile(managed / "nofp" / "model.json", R"({"type":"sd15","capabilities":{}})");
        fs::create_directories(managed / "odd");                            // unknown type
        writeFingerprint(managed / "odd", fingerprintOf(done));
        writeFile(managed / "odd" / "model.json", R"({"type":"base","capabilities":{}})");
        const std::vector<FinishedExport> found = finishedExports(managed);
        CHECK(found.size() == 1);
        if (found.size() == 1)
            CHECK(found[0].id == "done" && found[0].arch == "sdxl" && found[0].dir == doneDir);
        CHECK(finishedExports(managed / "no_such_dir").empty());
        for (const char* d : {"done", "done.old", "nofp", "odd"}) fs::remove_all(managed / d);
    }

    // A model imported before fingerprints existed keeps its id on re-import.
    const fs::path legacy = srcDir / "legacy.safetensors";
    writeFile(legacy, "LLL");
    fs::create_directories(managed / "legacy");
    writeFile(managed / "legacy" / "model.json", "{}");
    CHECK(plan(legacy).id == "legacy" && plan(legacy).mode == Mode::Reimport);

    // Unfinished export of unknown origin: start over — but never wipe a
    // directory the registry still lists.
    const fs::path orphan = srcDir / "orphan.safetensors";
    writeFile(orphan, "OO");
    fs::create_directories(managed / "orphan");
    writeFile(managed / "orphan" / "unet.onnx", "x");
    CHECK(plan(orphan).id == "orphan" && plan(orphan).mode == Mode::WipeAndFresh);
    CHECK(plan(orphan).wipeExportDir && !plan(orphan).staged() && !plan(orphan).resume);
    CHECK(plan(orphan, {"orphan"}).mode == Mode::Reimport);
    // A corrupt fingerprint file is "unknown origin", not a crash.
    writeFile(managed / "orphan" / kFingerprintFile, "{\"size\": \"x\"");
    CHECK(!readFingerprint(managed / "orphan"));
    CHECK(plan(orphan).mode == Mode::WipeAndFresh);

    // A suffixed directory without a matching fingerprint is never claimed:
    // "legacy_2" here could be a model imported from legacy_2.safetensors.
    const fs::path legacyB = srcDir / "other" / "legacy.safetensors";
    writeFile(legacyB, "another legacy");
    fs::create_directories(managed / "legacy");
    writeFingerprint(managed / "legacy", fingerprintOf(legacy));
    fs::create_directories(managed / "legacy_2");
    writeFile(managed / "legacy_2" / "model.json", "{}");
    CHECK(plan(legacyB).id == "legacy_3" && plan(legacyB).mode == Mode::Fresh);

    // An empty id would make the output directory the managed directory itself.
    {
        const Plan p = planImport(managed, fs::path(""), fa);
        CHECK(!p.id.empty() && p.outDir != managed);
    }

    // A ControlNet: its own folder, always through a staging directory, the
    // same name replaced (no `_2`), `_fp16` not part of the id.
    {
        const fs::path nets = tmp / "plan_controlnets";   // not created yet
        const fs::path cn   = srcDir / "control_v11p_sd15_canny_fp16.safetensors";
        const fs::path cnB  = srcDir / "other" / "control_v11p_sd15_canny.safetensors";
        writeFile(cn, "CCCC");
        writeFile(cnB, "another file, same ControlNet");
        const auto cplan = [&](const fs::path& src) {
            return planControlNetImport(nets, src, fingerprintOf(src));
        };
        const auto read = [](const fs::path& f) {
            std::ifstream in(f, std::ios::binary);
            return std::string(std::istreambuf_iterator<char>(in), {});
        };
        CHECK(controlNetId("control_v11p_sd15_canny_fp16") == "control_v11p_sd15_canny");
        CHECK(controlNetId("my edges") == "my_edges");
        CHECK(controlNetId("_fp16") == "_fp16" && controlNetId("") == "controlnet");

        Plan p = cplan(cn);
        CHECK(p.id == "control_v11p_sd15_canny" && p.mode == Mode::Fresh);
        CHECK(p.outDir == nets / "control_v11p_sd15_canny");
        CHECK(p.exportDir == nets / "control_v11p_sd15_canny.staging" && p.staged());
        CHECK(!p.resume && !p.wipeExportDir);

        // An export that stopped half-way: resumed for this file, emptied for another.
        fs::create_directories(p.exportDir);
        writeFingerprint(p.exportDir, fingerprintOf(cn));
        writeFile(p.exportDir / "controlnet.onnx", "NEW");
        CHECK(cplan(cn).resume && !cplan(cn).wipeExportDir);
        CHECK(!cplan(cnB).resume && cplan(cnB).wipeExportDir);
        CHECK(cplan(cnB).id == p.id);

        // The finished export is moved in; nothing is left of the staging.
        installStaged(p.outDir, p.exportDir);
        CHECK(read(p.outDir / "controlnet.onnx") == "NEW" && !fs::exists(p.exportDir));

        // The same name again: the ControlNet is replaced, under the same id.
        p = cplan(cnB);
        CHECK(p.id == "control_v11p_sd15_canny" && p.mode == Mode::Reimport && p.staged());
        CHECK(!p.resume && !p.wipeExportDir);
        fs::create_directories(p.exportDir);
        writeFile(p.exportDir / "controlnet.onnx", "NEWER");
        installStaged(p.outDir, p.exportDir);
        CHECK(read(p.outDir / "controlnet.onnx") == "NEWER");
        CHECK(!fs::exists(p.exportDir) && !fs::exists(nets / "control_v11p_sd15_canny.old"));
    }
}

// ── Subprocess: Windows command-line quoting ──────────────────────────────────
static void testWindowsQuoting() {
    CHECK(windowsQuoteArg("abc") == R"("abc")");
    CHECK(windowsQuoteArg("a b") == R"("a b")");
    CHECK(windowsQuoteArg("") == R"("")");
    CHECK(windowsQuoteArg(R"(say "hi")") == R"("say \"hi\"")");
    // Backslashes inside a path are literal...
    CHECK(windowsQuoteArg(R"(C:\a\b.txt)") == R"("C:\a\b.txt")");
    // ...but a trailing one must be doubled, or it escapes the closing quote
    // and the argument swallows the next one.
    CHECK(windowsQuoteArg(R"(C:\models\)") == R"("C:\models\\")");
    CHECK(windowsQuoteArg(R"(a\\)") == R"("a\\\\")");
    // Backslashes right before a quote: doubled, plus one for the quote.
    CHECK(windowsQuoteArg(R"(a\"b)") == R"("a\\\"b")");
    CHECK(windowsQuoteArg(R"(\)") == R"("\\")");
    CHECK(windowsCommandLine({"py", R"(C:\dir\)", "x y"}) == R"("py" "C:\dir\\" "x y")");
    CHECK(windowsCommandLine({}).empty());
}

// ── Subprocess: whole-tree kill and cancellable runs ──────────────────────────
#ifndef _WIN32
static void testSubprocessCancel() {
    using Clock = std::chrono::steady_clock;
    const auto secondsSince = [](Clock::time_point t) {
        return std::chrono::duration<double>(Clock::now() - t).count();
    };

    // kill() must take down what the command started too. The background sleep
    // keeps the output pipe open: killing only `sh` would leave readLine()
    // blocked for the full 30 s.
    {
        Subprocess sub;
        CHECK(sub.start({"sh", "-c", "sleep 30 & echo started; wait"}));
        std::string line;
        CHECK(sub.readLine(line) && line == "started");
        const auto t0 = Clock::now();
        sub.kill();
        CHECK(!sub.readLine(line));
        CHECK(secondsSince(t0) < 5.0);
        CHECK(sub.wait() != 0);
    }
    // kill() from another thread unblocks a readLine() in progress.
    {
        Subprocess sub;
        CHECK(sub.start({"sh", "-c", "sleep 30"}));
        const auto t0 = Clock::now();
        std::thread killer([&sub] {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            sub.kill();
        });
        std::string line;
        CHECK(!sub.readLine(line));
        killer.join();
        CHECK(secondsSince(t0) < 5.0);
    }

    // runToCompletion: output, exit code, and the process handed to the owner
    // before it starts and withdrawn once it has ended.
    {
        std::vector<std::string> lines;
        int registered = 0, unregistered = 0;
        RunControl control;
        control.onProcess = [&](const std::shared_ptr<Subprocess>& p) { ++(p ? registered : unregistered); };
        const int code = runToCompletion({"sh", "-c", "echo a; echo b; exit 3"},
                                         [&](const std::string& l) { lines.push_back(l); }, control);
        CHECK(code == 3 && registered == 1 && unregistered == 1);
        CHECK((lines == std::vector<std::string>{"a", "b"}));
        CHECK(runToCompletion({"/no/such/command_xyz"}, nullptr) != 0);
    }
    // Cancel while a silent command runs (pip downloading prints nothing): the
    // owner kills the registered process, as ModelImporter::cancel() does.
    {
        std::atomic<bool> cancel{false};
        std::mutex m;
        std::shared_ptr<Subprocess> active;
        RunControl control;
        control.cancel    = &cancel;
        control.onProcess = [&](const std::shared_ptr<Subprocess>& p) {
            std::lock_guard lk(m);
            active = p;
            if (p && cancel) p->kill();
        };
        std::thread canceller([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
            cancel = true;
            std::lock_guard lk(m);
            if (active) active->kill();
        });
        const auto t0 = Clock::now();
        const int code = runToCompletion({"sh", "-c", "sleep 30 & sleep 30"}, nullptr, control);
        canceller.join();
        CHECK(code == kRunCancelled);
        CHECK(secondsSince(t0) < 5.0);
        CHECK(!active);

        // Already cancelled: nothing is started at all.
        bool ran = false;
        CHECK(runToCompletion({"sh", "-c", "echo ran"},
                              [&](const std::string&) { ran = true; }, control) == kRunCancelled);
        CHECK(!ran);
    }
}
#endif

// ── Python venv readiness ─────────────────────────────────────────────────────
// A venv outlives the Python it was built from; the sentinel alone must not make
// it "ready". Stand-in interpreters (shell scripts / links) keep this headless.
#ifndef _WIN32
static void testPythonEnvReady(const fs::path& tmp) {
    const fs::path base = tmp / "pyenv";
    const fs::path bin  = base / "python_env" / "bin";
    const fs::path py   = bin / "python3";
    const fs::path req  = base / "requirements.txt";
    fs::create_directories(bin);
    { std::ofstream(req) << "torch>=2.0.0\n"; }
    const PythonEnvManager env(base, req);
    CHECK(env.pythonPath() == py);

    // The system Pythons a venv is built from: the same on every platform.
    CHECK(PythonEnvManager::supportedVersion(3, 10) && PythonEnvManager::supportedVersion(3, 12));
    CHECK(!PythonEnvManager::supportedVersion(3, 9) && !PythonEnvManager::supportedVersion(3, 13));
    CHECK(!PythonEnvManager::supportedVersion(2, 7) && !PythonEnvManager::supportedVersion(4, 11));

    const auto fakePython = [&](const char* body) {
        std::error_code ec;
        fs::remove(py, ec);
        { std::ofstream(py) << "#!/bin/sh\n" << body << "\n"; }
        fs::permissions(py, fs::perms::owner_all);
    };
    const auto sentinel = [&](const std::string& firstLine) {
        std::ofstream(base / "python_env" / ".setup_complete") << firstLine << "\n";
    };

    fakePython("exit 0");
    CHECK(!env.isReady());                       // never set up: no sentinel
    sentinel("requirements-fnv1a:0");
    CHECK(!env.isReady());                       // set up for other requirements
    sentinel(env.requirementsSignature());
    CHECK(env.isReady());                        // healthy

    fakePython("exit 1");
    CHECK(!env.isReady());                       // starts, but packages not visible
    fs::remove(py);
    CHECK(!env.isReady());                       // interpreter gone
    fs::create_symlink(base / "no_such_python", py);
    CHECK(!env.isReady());                       // dangling link (base Python removed)
    fs::remove(py);
    { std::ofstream(py) << "not an executable"; }
    CHECK(!env.isReady());                       // present but cannot be started
}
#endif

#ifndef _WIN32
// ── Running a command: folder, launch report ──────────────────────────────────
static void testRunToCompletion(const fs::path& tmp) {
    const fs::path dir = tmp / "run_dir";
    fs::create_directories(dir);
    std::vector<std::string> lines;
    const auto collect = [&](const std::string& l) { lines.push_back(l); };

    RunReport report;
    CHECK(runToCompletion({"sh", "-c", "pwd; exit 3"}, collect, {}, dir, &report) == 3);
    CHECK(report.started && report.launchError == 0);
    CHECK(lines.size() == 1 && fs::equivalent(lines[0], dir));
    // A process that itself ends on -1 (255 for the shell) is not a launch failure.
    CHECK(runToCompletion({"sh", "-c", "exit 255"}, nullptr, {}, {}, &report) == 255 && report.started);
    // Nothing to run: not started, and the report says so.
    CHECK(runToCompletion({}, nullptr, {}, {}, &report) == kRunLaunchFailed && !report.started);
    // Arguments reach the command as they are (they are prepared before the fork).
    lines.clear();
    CHECK(runToCompletion({"sh", "-c", "printf '%s|%s\\n' \"$1\" \"$2\"", "sh", "a b", "c'd"}, collect) == 0);
    CHECK(lines == std::vector<std::string>({"a b|c'd"}));
}

// ── Importer: a cancel during the export waits for the process ────────────────
// A stand-in venv (a shell script as its Python) keeps this headless: asked for
// `-c ...` it answers the readiness probes, asked for the export script it
// writes its pid and stays.
static void testImporterCancel(const fs::path& tmp) {
    using State = ModelImporter::State;
    const fs::path dir     = tmp / "importer_cancel";
    const fs::path scripts = dir / "scripts";
    const fs::path bin     = dir / "venv" / "python_env" / "bin";
    const fs::path pidFile = dir / "export.pid";
    fs::create_directories(scripts);
    fs::create_directories(bin);
    fs::create_directories(dir / "models");
    { std::ofstream(scripts / "requirements_import.txt") << "torch\n"; }
    { std::ofstream(scripts / "import_model.py") << "# stand-in\n"; }
    {
        std::ofstream(bin / "python3")
            << "#!/bin/sh\n"
            << "[ \"$1\" = \"-c\" ] && exit 0\n"
            << "echo $$ > '" << pidFile.string() << "'\n"
            << "echo 'PROGRESS:exporting_sd15'\n"
            // The hard case: it goes on printing (the old loop left on the
            // first line read after a cancel, without waiting) and ignores the
            // polite signal (a plain wait would never end).
            << "trap '' TERM\n"
            << "while :; do echo working; sleep 0.02; done\n";
    }
    fs::permissions(bin / "python3", fs::perms::owner_all);
    {
        const PythonEnvManager env(dir / "venv", scripts / "requirements_import.txt");
        std::ofstream(dir / "venv" / "python_env" / ".setup_complete")
            << env.requirementsSignature() << "\n";
        CHECK(env.isReady());
    }

    const std::string t = R"(:{"dtype":"F16","shape":[1],"data_offsets":[0,2]})";
    const fs::path ckpt = dir / "to_cancel.safetensors";
    writeSafetensors(ckpt, R"({"model.diffusion_model.input_blocks.0.0.weight")" + t
                           + R"(,"model.diffusion_model.out.2.weight")" + t
                           + R"(,"cond_stage_model.transformer.text_model.final_layer_norm.weight")" + t + "}",
                     "xx");

    ModelImporter importer(scripts, dir / "models", dir / "venv");
    importer.start(ckpt, "auto", {});
    for (int i = 0; i < 500 && !fs::exists(pidFile); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    std::this_thread::sleep_for(std::chrono::milliseconds(50));   // the pid is written
    long pid = 0;
    { std::ifstream(pidFile) >> pid; }
    CHECK(pid > 0 && importer.getState() == State::Exporting);

    const auto t0 = std::chrono::steady_clock::now();
    importer.cancel();
    for (int i = 0; i < 1000 && importer.isRunning(); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    CHECK(importer.getState() == State::Cancelled);
    CHECK(importer.getStoppedPhase() == State::Exporting);
    CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5));
    // The state says Cancelled only once the process has ended and been waited
    // for: no such pid any more (it used to stay, as a zombie, until the next
    // import), and the export folder no longer changes.
    if (pid > 0) CHECK(::kill(static_cast<pid_t>(pid), 0) != 0);
    CHECK(fs::exists(dir / "models" / "to_cancel" / "import_source.json"));

    // The same file again at once: a resume of that folder, cancelled the same way.
    fs::remove(pidFile);
    importer.reset();
    importer.start(ckpt, "auto", {});
    for (int i = 0; i < 500 && !fs::exists(pidFile); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    CHECK(fs::exists(pidFile));
    importer.cancel();
    for (int i = 0; i < 1000 && importer.isRunning(); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    CHECK(importer.getState() == State::Cancelled);
}
#endif

// ── Imported-model registry ───────────────────────────────────────────────────
// ── Importer end states: a failure names the phase it stopped in ──────────────
static void testImporterEndState(const fs::path& tmp) {
    using State = ModelImporter::State;
    const fs::path dir = tmp / "importer_end_state";
    fs::create_directories(dir / "models");

    ModelImporter importer(dir / "scripts", dir / "models", dir / "venv");
    CHECK(importer.getState() == State::Idle);
    CHECK(importer.getStoppedPhase() == State::Idle);

    // Not a safetensors file: the run fails while analyzing, before any Python.
    const fs::path bogus = dir / "bogus.safetensors";
    { std::ofstream(bogus) << "not a safetensors file"; }
    importer.start(bogus);
    for (int i = 0; i < 500 && importer.isRunning(); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));

    CHECK(!importer.isRunning());
    CHECK(importer.getState() == State::Failed);
    // The dialog marks this step; it used to guess "Export ONNX" for any failure.
    CHECK(importer.getStoppedPhase() == State::Analyzing);
    CHECK(!importer.getStatusMsg().empty());
    CHECK(importer.getExportLogPath().empty());

    // reset() gives a clean Idle importer, ready for another file.
    importer.reset();
    CHECK(importer.getState() == State::Idle);
    CHECK(importer.getStoppedPhase() == State::Idle);
    CHECK(importer.getStatusMsg().empty());

    // A checkpoint whose export is finished on disk and not registered: Done at
    // once, with the id and the folder to register, and no Python (there is no
    // scripts folder here: an export would fail).
    {
        const std::string t = R"(:{"dtype":"F16","shape":[1],"data_offsets":[0,2]})";
        const fs::path ckpt = dir / "kept model.safetensors";
        writeSafetensors(ckpt, R"({"model.diffusion_model.input_blocks.0.0.weight")" + t
                               + R"(,"model.diffusion_model.out.2.weight")" + t
                               + R"(,"cond_stage_model.transformer.text_model.final_layer_norm.weight")" + t + "}",
                         "xx");
        const fs::path out = dir / "models" / "kept_model";
        fs::create_directories(out);
        import_plan::writeFingerprint(out, import_plan::fingerprintOf(ckpt));
        { std::ofstream(out / "model.json") << R"({"type":"sd15","capabilities":{}})"; }

        // (The registered case is a re-import, which starts the Python setup:
        // covered by the plan's own test, not run here.)
        importer.start(ckpt, "auto", {});
        for (int i = 0; i < 500 && importer.isRunning(); ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        CHECK(importer.getState() == State::Done);
        CHECK(importer.getModelId() == "kept_model" && importer.getOutputDir() == out);
        CHECK(importer.getStatusMsg().find("already exported") != std::string::npos);
        CHECK(std::string(importer.getInspectionResult().archArg()) == "sd15");
        CHECK(!fs::exists(dir / "venv"));                 // no Python environment was touched
        importer.reset();
    }
}

static std::string slurp(const fs::path& p) {
    std::ifstream f(p);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

static void testRegistry(const fs::path& tmp) {
    const fs::path regPath = tmp / "registry.json";
    const fs::path good    = tmp / "good_model";
    fs::create_directories(good);
    { std::ofstream(good / "model.json") << R"({"capabilities":{"lora_compatible":false,"hires_capable":true}})"; }

    nlohmann::json j;
    j["models"] = nlohmann::json::array({
        {{"id", 5}, {"name", nullptr}},                                              // malformed
        {{"id", "gone"}, {"name", "Gone"}, {"arch", "sdxl"}, {"onnxPath", (tmp / "gone").string()}},
        {{"id", "good"}, {"name", "Good"}, {"arch", "sd15"}, {"onnxPath", good.string()}},
        {{"id", "good"}, {"name", "Dup"},  {"arch", "sd15"}, {"onnxPath", good.string()}},
    });
    { std::ofstream(regPath) << j.dump(); }

    {
        ImportedModelRegistry reg(regPath);
        // The malformed entry in front must not hide the valid one after it.
        CHECK(reg.list().size() == 1);
        CHECK(reg.exists("good") && !reg.exists("gone"));
        // The model whose folder is missing is reported, not just dropped. The
        // malformed entry and the duplicate are not "missing models".
        CHECK(reg.missing().size() == 1);
        if (reg.missing().size() == 1) {
            const auto& m = reg.missing()[0];
            CHECK(m.id == "gone" && m.name == "Gone" && m.path == tmp / "gone");
        }
        if (!reg.list().empty()) {
            const auto& c = reg.list()[0].capabilities;
            CHECK(!c.loraCompatible && c.hiresCapable && !c.pixelHiresCapable);
            CHECK(!c.vaeEncoderAvailable);   // no vae_encoder.onnx on disk
        }

        // Adding a model must not erase the entry whose directory is merely missing.
        const fs::path second = tmp / "second_model";
        fs::create_directories(second);
        ImportedModel m;
        m.id = "second"; m.name = "Second"; m.arch = "sdxl"; m.onnxPath = second;
        reg.add(m);
    }
    {
        const auto saved = nlohmann::json::parse(std::ifstream(regPath));
        bool hasGone = false;
        for (const auto& e : saved["models"])
            if (e.contains("id") && e["id"].is_string() && e["id"] == "gone") hasGone = true;
        CHECK(hasGone);

        fs::create_directories(tmp / "gone");          // the share comes back
        ImportedModelRegistry reg(regPath);
        CHECK(reg.exists("gone") && reg.exists("good") && reg.exists("second"));
        CHECK(reg.missing().empty());
    }

    // Paths under the registry directory are stored relative to it, so the
    // whole folder can move (other drive letter, other mount point, other OS).
    {
        const auto saved = nlohmann::json::parse(std::ifstream(regPath));
        for (const auto& e : saved["models"])
            if (e.contains("id") && e["id"].is_string() && e["id"] == "second")
                CHECK(e["onnxPath"] == "second_model");

        const fs::path moved = tmp / "moved";
        fs::create_directories(moved);
        fs::copy(tmp / "second_model", moved / "second_model", fs::copy_options::recursive);
        fs::copy(tmp / "good_model",   moved / "good_model",   fs::copy_options::recursive);

        // Legacy registry: absolute paths written elsewhere (here: a Windows
        // drive path and a stale POSIX path) fall back to the sibling directory.
        nlohmann::json legacy;
        legacy["models"] = nlohmann::json::array({
            {{"id", "second"}, {"name", "Second"}, {"arch", "sdxl"}, {"onnxPath", "second_model"}},
            {{"id", "good"},   {"name", "Good"},   {"arch", "sd15"},
             {"onnxPath", "C:\\old\\place\\models\\imported\\good_model"}},
            {{"id", "lost"},   {"name", "Lost"},   {"arch", "sd15"}, {"onnxPath", "/nowhere/else/lost_model/"}},
        });
        { std::ofstream(moved / "registry.json") << legacy.dump(); }

        ImportedModelRegistry reg(moved / "registry.json");
        CHECK(reg.exists("second") && reg.exists("good") && !reg.exists("lost"));
        for (const auto& m : reg.list()) {
            CHECK(fs::is_directory(m.onnxPath));
            CHECK(fs::equivalent(m.onnxPath.parent_path(), moved));
        }

        // A model outside the registry directory keeps its absolute path.
        const fs::path outside = tmp / "outside_model";
        fs::create_directories(outside);
        ImportedModel m;
        m.id = "outside"; m.name = "Outside"; m.arch = "sd15"; m.onnxPath = outside;
        reg.add(m);
        const auto saved2 = nlohmann::json::parse(std::ifstream(moved / "registry.json"));
        bool sawOutside = false, sawLost = false;
        for (const auto& e : saved2["models"]) {
            if (e["id"] == "outside") { sawOutside = true; CHECK(fs::path(e["onnxPath"].get<std::string>()).is_absolute()); }
            if (e["id"] == "good")    CHECK(e["onnxPath"] == "good_model");   // migrated on save
            if (e["id"] == "lost")    sawLost = true;                          // still preserved
        }
        CHECK(sawOutside && sawLost);
    }

    // Garbage / truncated registry: empty list, no throw, and the file is kept
    // as `.corrupt`: the next add() writes a registry with one model over it.
    const fs::path corrupt = tmp / "registry.json.corrupt";
    const std::string truncated = R"({"models": [ {"id": "x", )";
    { std::ofstream(regPath) << truncated; }
    CHECK(!throws([&] {
        ImportedModelRegistry reg(regPath);
        CHECK(reg.list().empty() && reg.unreadable());
        CHECK(slurp(corrupt) == truncated);
        ImportedModel m;
        m.id = "good"; m.name = "Good"; m.arch = "sd15"; m.onnxPath = good;
        reg.add(m);
    }));
    CHECK(slurp(corrupt) == truncated);
    {
        ImportedModelRegistry reg(regPath);            // what add() wrote reads back
        CHECK(reg.exists("good") && !reg.unreadable());
    }
    { std::ofstream(regPath) << R"([1, 2, 3])"; }
    CHECK(!throws([&] {
        ImportedModelRegistry reg(regPath);
        CHECK(reg.list().empty() && reg.unreadable());
    }));
    CHECK(slurp(corrupt) == "[1, 2, 3]");
    // No file at all is a first start: nothing unreadable, nothing kept.
    fs::remove(regPath);
    fs::remove(corrupt);
    {
        ImportedModelRegistry reg(regPath);
        CHECK(reg.list().empty() && !reg.unreadable() && !fs::exists(corrupt));
    }

    // Two instances of the app, each with its own copy of the list: a model
    // registered by one is still there after the other registers one.
    {
        const fs::path shared = tmp / "shared_registry";
        fs::create_directories(shared / "one");
        fs::create_directories(shared / "two");
        fs::create_directories(shared / "three");
        const auto model = [&](const std::string& id) {
            ImportedModel m;
            m.id = id; m.name = id; m.arch = "sd15"; m.onnxPath = shared / id;
            return m;
        };
        ImportedModelRegistry a(shared / "registry.json");
        ImportedModelRegistry b(shared / "registry.json");
        a.add(model("one"));
        b.add(model("two"));
        CHECK(b.exists("one") && b.exists("two"));
        a.add(model("three"));
        CHECK(a.list().size() == 3);
        CHECK(ImportedModelRegistry(shared / "registry.json").list().size() == 3);
        // The file damaged meanwhile: what is in memory is saved, not an empty list.
        { std::ofstream(shared / "registry.json") << "{ cut"; }
        a.add(model("one"));
        CHECK(ImportedModelRegistry(shared / "registry.json").list().size() == 3);
    }

    // A lost registry is rebuilt from the finished exports next to it: the
    // folders an import made and ended, under their folder name.
    {
        const fs::path lost = tmp / "lost_registry";
        const auto exported = [&](const std::string& id, const std::string& modelJson) {
            fs::create_directories(lost / id);
            import_plan::writeFingerprint(lost / id, {4, 1, "x.safetensors"});
            std::ofstream(lost / id / "model.json") << modelJson;
        };
        exported("xl_one",   R"({"type":"sdxl","capabilities":{"lora_compatible":false}})");
        exported("sd_two",   R"({"type":"sd15","capabilities":{}})");
        exported("halfway",  R"({"type":"sd15"})");                 // the export did not end
        { std::ofstream(lost / "registry.json") << "{ cut"; }

        ImportedModelRegistry reg(lost / "registry.json");
        CHECK(reg.unreadable() && reg.list().empty());
        CHECK(reg.rebuildFromFolders() == std::vector<std::string>({"sd_two", "xl_one"}));
        CHECK(reg.exists("xl_one") && reg.exists("sd_two") && !reg.exists("halfway"));
        for (const auto& m : reg.list()) {
            CHECK(m.arch == (m.id == "xl_one" ? "sdxl" : "sd15") && m.name == m.id);
            CHECK(!m.importedAt.empty() && m.capabilities.loraCompatible == (m.id != "xl_one"));
        }
        CHECK(slurp(lost / "registry.json.corrupt") == "{ cut");
        // It was saved, with relative paths, and a second call finds nothing new.
        ImportedModelRegistry again(lost / "registry.json");
        CHECK(!again.unreadable() && again.list().size() == 2 && again.exists("xl_one"));
        CHECK(again.rebuildFromFolders().empty());
        const auto saved = nlohmann::json::parse(std::ifstream(lost / "registry.json"));
        for (const auto& e : saved["models"]) CHECK(e["onnxPath"] == e["id"]);
    }
}

// ── AppConfig ─────────────────────────────────────────────────────────────────
static void testAppConfig(const fs::path& tmp) {
    const std::string path    = (tmp / "config.json").string();
    const fs::path    corrupt = path + ".corrupt";

    // Absent file: defaults, nothing created.
    {
        const AppConfig c = AppConfig::load(path);
        CHECK(c.outputDir == "assets/generated" && c.defaultNumSteps == 25);
        CHECK(c.upscalerDir == "upscalers" && c.upscalerId == "realesrgan_x4plus");
        CHECK(c.controlnetDir == "controlnets");
        CHECK(!fs::exists(path) && !fs::exists(corrupt));
    }

    // Round trip.
    {
        AppConfig c;
        c.outputDir = "out"; c.loraBaseDir = "my loras";
        c.upscalerDir = "my upscalers"; c.upscalerId = "anime_x4";
        c.controlnetDir = "my controlnets";
        c.controlCard = {true, {"control_v11p_sd15_canny", "out/photo.png",
                                controlnet::ImageMethod::AsGiven, 0.25f, 1.5f, {}}};
        c.defaultNumSteps = 31; c.defaultGuidanceScale = 5.5f;
        c.lastModelId = "anything-v5_1a2b3c";
        ModelDefaults md;
        md.positivePrompt = "masterpiece"; md.negativePrompt = "blurry";
        md.numSteps = 12; md.guidanceScale = 3.5f; md.llmHint = "anime";
        md.qualityBoosters = {"best quality", "8k"};
        c.modelConfigs["model_a"] = md;
        c.modelConfigs["empty"]   = ModelDefaults{};
        c.promptEnhancer.enabled  = true;
        c.promptEnhancer.modelDir = "llm/phi";
        c.save(path);

        const AppConfig r = AppConfig::load(path);
        CHECK(r.outputDir == "out" && r.loraBaseDir == "my loras");
        CHECK(r.upscalerDir == "my upscalers" && r.upscalerId == "anime_x4");
        CHECK(r.controlnetDir == "my controlnets");
        CHECK(r.controlCard == c.controlCard);
        CHECK(AppConfig{}.controlCard == AppConfig::ControlCard{});
        CHECK(r.defaultNumSteps == 31 && r.defaultGuidanceScale == 5.5f);
        CHECK(r.lastModelId == "anything-v5_1a2b3c");
        CHECK(r.modelConfigs.size() == 2);
        const auto it = r.modelConfigs.find("model_a");
        CHECK(it != r.modelConfigs.end());
        if (it != r.modelConfigs.end()) {
            const ModelDefaults& m = it->second;
            CHECK(m.positivePrompt == "masterpiece" && m.negativePrompt == "blurry");
            CHECK(m.numSteps == 12 && m.guidanceScale == 3.5f && m.llmHint == "anime");
            CHECK(m.qualityBoosters == md.qualityBoosters);
        }
        CHECK(r.promptEnhancer.enabled && r.promptEnhancer.modelDir == "llm/phi");
        CHECK(!fs::exists(corrupt));   // a clean load leaves no .corrupt behind

        // A per-model "loras" list, written by earlier versions and never used:
        // read past without a word (no wrong-typed value, no .corrupt), and gone
        // at the next save.
        {
            auto j = nlohmann::json::parse(slurp(path));
            j["modelConfigs"]["model_a"]["loras"] = nlohmann::json::array({{{"path", "loras/a.safetensors"}, {"scale", 0.8}}});
            { std::ofstream(path) << j.dump(2); }
            const AppConfig old = AppConfig::load(path);
            CHECK(!fs::exists(corrupt) && old.modelConfigs.count("model_a") == 1);
            old.save(path);
            CHECK(slurp(path).find("\"loras\"") == std::string::npos);
            CHECK(slurp(path).find("\"qualityBoosters\"") != std::string::npos);
        }
    }

    // Wrong-typed values cost only themselves; the original is preserved.
    {
        const std::string bad = R"({
            "outputDir": "keep_me",
            "loraBaseDir": 7,
            "defaultNumSteps": "30",
            "defaultGuidanceScale": 4,
            "modelConfigs": {
                "m1": {"positivePrompt": "pp", "numSteps": "12", "guidanceScale": 2.5,
                       "qualityBoosters": "8k",
                       "loras": [{"path": "x.safetensors", "scale": "big"}, 5, {"path": "y.safetensors"}]},
                "m2": "nope"
            },
            "promptEnhancer": {"enabled": "yes", "modelDir": "llm"}
        })";
        { std::ofstream(path) << bad; }
        const AppConfig c = AppConfig::load(path);
        CHECK(c.outputDir == "keep_me");
        CHECK(c.loraBaseDir == "loras");          // default kept
        CHECK(c.defaultNumSteps == 25);           // default kept
        CHECK(c.defaultGuidanceScale == 4.0f);    // integer is a fine float
        CHECK(c.modelConfigs.count("m1") == 1 && c.modelConfigs.count("m2") == 0);
        if (c.modelConfigs.count("m1")) {
            const ModelDefaults& m = c.modelConfigs.at("m1");
            CHECK(m.positivePrompt == "pp" && m.numSteps == 0 && m.guidanceScale == 2.5f);
            CHECK(m.qualityBoosters.empty());
        }
        CHECK(!c.promptEnhancer.enabled && c.promptEnhancer.modelDir == "llm");

        // The save that follows must not be the end of the user's file.
        CHECK(fs::exists(corrupt) && slurp(corrupt) == bad);
        c.save(path);
        c.save(path);   // second save rotates the .bak away
        CHECK(slurp(corrupt) == bad);
        CHECK(AppConfig::load(path).outputDir == "keep_me");
    }

    // Unparsable / wrong-shaped file: defaults, no throw, original preserved.
    for (const char* garbage : {R"({"outputDir": "x", )", "[1, 2]", ""}) {
        { std::ofstream(path) << garbage; }
        fs::remove(corrupt);
        AppConfig c;
        CHECK(!throws([&] { c = AppConfig::load(path); }));
        CHECK(c.outputDir == "assets/generated" && c.modelConfigs.empty());
        CHECK(fs::exists(corrupt) && slurp(corrupt) == garbage);
    }
    fs::remove(corrupt);
}

// ── GPU memory: meter text, level, "does it fit" ─────────────────────────────
static void testGpuMemory() {
    using namespace gpu;
    const GpuMemory none;
    CHECK(!none.detected && none.freeMb() == 0);
    CHECK(usedFraction(none) == 0.0f && levelOf(none) == Level::Unknown);
    CHECK(meterText(none) == "GPU memory: not detected" && describe(none) == "not detected");
    CHECK(fits(none, 100) == Fit::Unknown);

    // The card of the dev box, as read on 2026-12-04.
    GpuMemory m{true, "NVIDIA GeForce RTX 4070 SUPER", 12282, 1105};
    CHECK(m.freeMb() == 11177);
    CHECK(meterText(m) == "GPU  1.1 / 12.0 GB");
    CHECK(describe(m) == "NVIDIA GeForce RTX 4070 SUPER, 1.1 of 12.0 GB used (10.9 GB free)");
    CHECK(levelOf(m) == Level::Normal);

    // Levels at 75 % and 90 %.
    m.usedMb = 9211; CHECK(levelOf(m) == Level::Normal);    // 74.99 %
    m.usedMb = 9212; CHECK(levelOf(m) == Level::Tight);
    m.usedMb = 11053; CHECK(levelOf(m) == Level::Tight);    // 89.99 %
    m.usedMb = 11054; CHECK(levelOf(m) == Level::Full);
    m.usedMb = 12282; CHECK(levelOf(m) == Level::Full && usedFraction(m) == 1.0f && m.freeMb() == 0);
    // A reading above the total (seen when memory spills into shared memory) is clamped.
    m.usedMb = 13000; CHECK(usedFraction(m) == 1.0f && m.freeMb() == 0 && fits(m, 1) == Fit::No);

    // Fit: the need plus the margin kept free (512 MiB unless said otherwise).
    m.usedMb = 12282 - 3000;                                // 3000 free
    CHECK(fits(m, 2300) == Fit::Yes);                       // 2300 + 512 <= 3000
    CHECK(fits(m, 2488) == Fit::Yes && fits(m, 2489) == Fit::No);
    CHECK(fits(m, 3000, 0) == Fit::Yes && fits(m, 3001, 0) == Fit::No);
    CHECK(fits(m, -5) == Fit::Yes);                         // a negative need counts as none
    // The upscale after an SDXL generation: 11.9 GB used, x4plus needs 2.3 GB.
    m.usedMb = 11947; CHECK(fits(m, 2300) == Fit::No);

    // Next to an SD model (hires mode "Upscaler"): from the card's total, not
    // from the reading of the moment.
    {
        GpuMemory card; card.detected = true; card.totalMb = 12282; card.usedMb = 11000;
        CHECK(fitsBeside(card, 900, kSd15ModelMb, 2300) == Fit::Yes);    // 3582 left
        CHECK(fitsBeside(card, 3970, kSd15ModelMb, 2300) == Fit::Yes);   // 512 left: just
        CHECK(fitsBeside(card, 3971, kSd15ModelMb, 2300) == Fit::No);
        CHECK(fitsBeside(card, 0, kSdxlModelMb, 2300) == Fit::No);       // SDXL on 12 GB: never
        CHECK(fitsBeside(card, 0, kSdxlModelMb, 350) == Fit::No);        // 432 left < margin
        CHECK(fitsBeside(card, 0, kSdxlModelMb, 350, 0) == Fit::Yes);
        CHECK(fitsBeside(card, -50, kSd15ModelMb, -1) == Fit::Yes);      // negatives count as none
        card.totalMb = 24564;
        CHECK(fitsBeside(card, 2000, kSdxlModelMb, 2300) == Fit::Yes);
        CHECK(fitsBeside(GpuMemory{}, 0, kSd15ModelMb, 2300) == Fit::Unknown);
    }

    // A detected card with no total is treated as not detected.
    const GpuMemory odd{true, "x", 0, 0};
    CHECK(levelOf(odd) == Level::Unknown && fits(odd, 1) == Fit::Unknown
          && meterText(odd) == "GPU memory: not detected");
    // No name: the description still reads.
    CHECK(describe(GpuMemory{true, "", 2048, 1024}) == "GPU, 1.0 of 2.0 GB used (1.0 GB free)");
}

// ── Upscaler: description files and tiling ───────────────────────────────────
static void testUpscalePlan(const fs::path& tmp) {
    using namespace upscale;

    // Tile starts along one axis.
    CHECK(tileStarts(0, 256, 16).empty());
    CHECK(tileStarts(100, 256, 16) == std::vector<int>{0});        // smaller than a tile
    CHECK(tileStarts(256, 256, 16) == std::vector<int>{0});        // exactly one tile
    CHECK((tileStarts(257, 256, 16) == std::vector<int>{0, 1}));   // last tile moved back
    CHECK((tileStarts(512, 256, 16) == std::vector<int>{0, 240, 256}));
    CHECK((tileStarts(1024, 256, 16) == std::vector<int>{0, 240, 480, 720, 768}));
    CHECK(tileCount(1024, 1024, 256, 16) == 25);                   // as measured in the trial run
    CHECK(tileCount(768, 768, 256, 16) == 16);
    CHECK(tileCount(512, 640, 256, 16) == 9);
    CHECK(tileCount(200, 1024, 256, 16) == 5);
    // An overlap as large as the tile must not loop forever.
    CHECK(tileStarts(600, 256, 256).back() == 600 - 256);
    CHECK(tileStarts(600, 256, 9999).back() == 600 - 256);

    // Blend weights.
    CHECK((blendWeights(4, 0, true, true) == std::vector<float>{1, 1, 1, 1}));
    {
        const auto w = blendWeights(8, 3, true, false);
        CHECK(w.size() == 8 && w[0] == 0.25f && w[1] == 0.5f && w[2] == 0.75f && w[3] == 1.0f
              && w[7] == 1.0f);
        const auto both = blendWeights(8, 3, true, true);
        CHECK(both[0] == 0.25f && both[7] == 0.25f && both[5] == 0.75f && both[4] == 1.0f);
        // A ramp longer than half the tile is shortened, never crossed over.
        const auto shortTile = blendWeights(4, 64, true, true);
        CHECK(shortTile.size() == 4 && shortTile[0] == shortTile[3] && shortTile[1] == shortTile[2]);
    }
    CHECK(blendWeights(0, 4, true, true).empty());

    // Every pixel of every size is covered, with a weight above zero, and no
    // tile reads outside the image.
    for (int length : {1, 31, 255, 256, 257, 300, 512, 640, 768, 1000, 1024, 1536}) {
        const int tile = 256, overlap = 16, scale = 4;
        const auto starts = tileStarts(length, tile, overlap);
        std::vector<float> sum(static_cast<std::size_t>(length * scale), 0.0f);
        bool inside = true, positive = true;
        for (std::size_t k = 0; k < starts.size(); ++k) {
            const int s = starts[k];
            const int w = std::min(tile, length);
            inside = inside && s >= 0 && s + w <= length;
            const auto bw = blendWeights(w * scale, overlap * scale, s > 0, s + w < length);
            for (int i = 0; i < w * scale; ++i) {
                positive = positive && bw[static_cast<std::size_t>(i)] > 0.0f;
                sum[static_cast<std::size_t>(s * scale + i)] += bw[static_cast<std::size_t>(i)];
            }
        }
        bool covered = true;
        for (float v : sum) covered = covered && v > 0.0f;
        CHECK(inside && positive && covered);
        // The image border is never faded: its only tile has weight 1 there.
        CHECK(sum.front() == 1.0f && sum.back() == 1.0f);
    }

    // Description files.
    const fs::path dir = tmp / "upscalers";
    fs::create_directories(dir / "sub");
    const auto write = [](const fs::path& p, const std::string& text) { std::ofstream(p) << text; };
    write(dir / "b_full.onnx", "x");
    write(dir / "b_full.json", R"({
        "name": "Full one", "description": "général, lent", "tags": ["photo", 3, "general"],
        "scale": 2, "tile": 128, "overlap": 8, "vramMb": 900, "source": "somewhere", "license": "BSD-3-Clause"
    })");
    write(dir / "a_bare.ONNX", "x");                 // no description file
    write(dir / "c_bad.onnx", "x");
    write(dir / "c_bad.json", R"({"name": 5, "scale": 40, "tile": 3, "overlap": 9000, "tags": "photo"})");
    write(dir / "d_garbage.onnx", "x");
    write(dir / "d_garbage.json", "{ not json");
    write(dir / "notes.txt", "x");                   // not a model
    write(dir / "orphan.json", "{}");                // a description without a model
    write(dir / "sub" / "nested.onnx", "x");         // not scanned

    const auto list = scan(dir);
    CHECK(list.size() == 4);
    if (list.size() == 4) {
        CHECK(list[0].id == "a_bare" && list[0].name == "a_bare" && list[0].description.empty());
        CHECK(list[0].scale == 4 && list[0].tile == 256 && list[0].overlap == 16 && list[0].tags.empty());
        CHECK(fs::path(list[0].path).filename() == "a_bare.ONNX");

        CHECK(list[1].id == "b_full" && list[1].name == "Full one");
        CHECK(list[1].description == "général, lent");
        CHECK((list[1].tags == std::vector<std::string>{"photo", "general"}));
        CHECK(list[1].scale == 2 && list[1].tile == 128 && list[1].overlap == 8);
        CHECK(list[1].vramMb == 900 && list[0].vramMb == 0);   // 0 = not known
        CHECK(list[1].source == "somewhere" && list[1].license == "BSD-3-Clause");

        // Wrong types and values out of range fall back to the defaults.
        CHECK(list[2].id == "c_bad" && list[2].name == "c_bad");
        CHECK(list[2].scale == 4 && list[2].tile == 256 && list[2].overlap == 16 && list[2].tags.empty());
        CHECK(list[3].id == "d_garbage" && list[3].name == "d_garbage" && list[3].scale == 4);
    }
    CHECK(scan(tmp / "no_such_dir").empty());

    // Selection: by id, else the first, else nothing.
    const UpscalerInfo* byId = select(list, "b_full");
    CHECK(byId && byId->id == "b_full");
    const UpscalerInfo* fallback = select(list, "gone");
    CHECK(fallback && fallback->id == "a_bare");
    CHECK(select(list, "") == fallback);
    CHECK(select({}, "b_full") == nullptr);

    // The description files shipped with the app are readable and complete.
    if (const fs::path shipped = fs::path(UPSCALERS_SOURCE_DIR); fs::exists(shipped)) {
        int found = 0;
        for (const char* id : {"realesrgan_x4plus", "realesrgan_anime_x4", "realesr_general_x4"}) {
            const UpscalerInfo u = describe(shipped / (std::string(id) + ".onnx"));
            if (!u.description.empty() && !u.tags.empty() && u.name != u.id && u.scale == 4
                && u.vramMb > 0 && !u.source.empty() && !u.license.empty())
                ++found;
        }
        CHECK(found == 3);
    }
}

// ── Presets ───────────────────────────────────────────────────────────────────
static void testPresets(const fs::path& tmp) {
    const std::string path    = (tmp / "presets.json").string();
    const fs::path    corrupt = path + ".corrupt";

    // Round trip through create / update / duplicate.
    std::string idA, idCopy;
    {
        PresetManager pm(path);
        CHECK(pm.getAllPresets().empty());

        GenerationSettings g;
        g.dsl.subject  = Token{"elf ranger", 1.2f};
        g.dsl.positive = {{"forest", 1.0f}, {"cinematic lighting", 1.3f}};
        g.dsl.negative = {{"blurry", 1.0f}};
        g.modelId = "model_a"; g.steps = 33; g.cfg = 6.5f; g.width = 768; g.height = 1024;
        g.control = {true, {"control_v11p_sd15_canny", "out/photo.png",
                            controlnet::ImageMethod::AsGiven, 0.25f, 1.5f, {}}};
        const Preset a = pm.createFromGeneration(g, "Ranger");
        idA = a.id;
        CHECK(!idA.empty() && a.createdAt > 0);

        idCopy = pm.duplicatePreset(idA, "Ranger copy").id;
        CHECK(!idCopy.empty() && idCopy != idA);   // also when made in the same millisecond
        g.steps = 40;
        g.control = {};          // saved again with the card off: the copy keeps it
        pm.updateFromGeneration(idA, g);
        pm.updateFromGeneration("no_such_preset", g);   // no-op
        CHECK(pm.duplicatePreset("no_such_preset", "x").id.empty());
    }
    {
        PresetManager pm(path);
        CHECK(pm.getAllPresets().size() == 2);
        const auto a = pm.getPreset(idA);
        CHECK(a.has_value());
        if (a) {
            CHECK(a->name == "Ranger" && a->steps == 40 && a->cfg == 6.5f);
            CHECK(a->modelId == "model_a" && a->width == 768 && a->height == 1024);
            CHECK(!a->control.enabled);
            const auto copy = pm.getPreset(idCopy);
            const PresetControl saved{true, {"control_v11p_sd15_canny", "out/photo.png",
                                              controlnet::ImageMethod::AsGiven, 0.25f, 1.5f, {}}};
            CHECK(copy && copy->control == saved);
            CHECK(a->dsl.subject && a->dsl.subject->value == "elf ranger"
                  && a->dsl.subject->weight == 1.2f);
            CHECK(a->dsl.positive.size() == 2 && a->dsl.negative.size() == 1);
            if (a->dsl.positive.size() == 2)
                CHECK(a->dsl.positive[1].value == "cinematic lighting"
                      && a->dsl.positive[1].weight == 1.3f);
        }
        // Same-millisecond ids would collide; when they differ the copy keeps the old steps.
        if (idCopy != idA) {
            const auto c = pm.getPreset(idCopy);
            CHECK(c && c->name == "Ranger copy" && c->steps == 33);
        }
        CHECK(!pm.getPreset("no_such_preset"));
        CHECK(!fs::exists(corrupt));
    }

    // Wrong-typed values: every preset survives, only the bad values are dropped.
    {
        const std::string bad = R"([
            {"id": "p1", "name": "One", "steps": "30", "cfg": 5,
             "dsl": {"subject": "legacy subject", "positive": "not an array",
                     "negative": [{"value": "blurry", "weight": 1.1}, 7, "bare string",
                                  {"value": 3}]}},
            "not a preset",
            {"id": "p2", "name": "Two", "steps": 15, "dsl": [1, 2], "createdAt": -4},
            {"id": "p3", "name": "Three", "width": 512, "height": 640,
             "dsl": {"positive": [{"value": "castle"}]}}
        ])";
        { std::ofstream(path) << bad; }
        PresetManager pm(path);
        CHECK(pm.getAllPresets().size() == 3);
        const auto p1 = pm.getPreset("p1");
        const auto p2 = pm.getPreset("p2");
        const auto p3 = pm.getPreset("p3");
        CHECK(p1 && p2 && p3);
        if (p1) {
            CHECK(p1->name == "One" && p1->steps == 20 && p1->cfg == 5.0f);
            CHECK(p1->dsl.subject && p1->dsl.subject->value == "legacy subject");
            CHECK(p1->dsl.positive.empty());
            CHECK(p1->dsl.negative.size() == 2);
            if (p1->dsl.negative.size() == 2)
                CHECK(p1->dsl.negative[0].weight == 1.1f
                      && p1->dsl.negative[1].value == "bare string");
        }
        if (p2) CHECK(p2->steps == 15 && p2->createdAt == 0 && p2->dsl.positive.empty());
        if (p3) CHECK(p3->width == 512 && p3->height == 640 && p3->dsl.positive.size() == 1);

        CHECK(fs::exists(corrupt) && slurp(corrupt) == bad);
        GenerationSettings g;
        pm.updateFromGeneration("p3", g);   // triggers a save
        CHECK(slurp(corrupt) == bad);
        CHECK(PresetManager(path).getAllPresets().size() == 3);
    }

    // Unparsable / wrong-shaped file: empty list, no throw, original preserved.
    for (const char* garbage : {R"([{"id": "p1", )", R"({"id": "p1"})"}) {
        { std::ofstream(path) << garbage; }
        fs::remove(corrupt);
        CHECK(!throws([&] { PresetManager pm(path); CHECK(pm.getAllPresets().empty()); }));
        CHECK(fs::exists(corrupt) && slurp(corrupt) == garbage);
    }
}

// ── model.json ────────────────────────────────────────────────────────────────
// controlnet.json of an exported ControlNet (ControlNetInfo.hpp).
// How a control image is made and what the CONTROLNET card holds: one
// description for the run, the PNG's data, config.json and the presets.
static void testControlImageSpec(const fs::path& tmp) {
    using namespace controlnet;
    using nlohmann::json;

    // The "Edge detail" slider and the two thresholds, both ways.
    CHECK(cannyFromDetail(0.4f) == (CannyEdges{kCannyLow, kCannyHigh}));   // the default position
    CHECK(cannyFromDetail(0.0f) == (CannyEdges{150, 300}));
    CHECK(cannyFromDetail(1.0f) == (CannyEdges{25, 50}));
    for (int step = 0; step <= 20; ++step) {                               // the slider moves by 5 %
        const float detail = static_cast<float>(step) * 0.05f;
        CHECK(std::fabs(detailFromCanny(cannyFromDetail(detail)) - detail) < 0.005f);
    }
    CHECK(detailFromCanny({0, 1000}) == 0.0f && detailFromCanny({0, 1}) == 1.0f);   // kept in 0 to 1

    // The card as a run reads it.
    CardSettings card;
    CHECK(card.method == ImageMethod::Canny && card.edgeDetail == 0.4f && card.strength == 1.0f);
    CHECK((imageSpec(card) == ImageSpec{CannyEdges{100, 200}}));
    card.edgeDetail = 0.8f;
    CHECK((imageSpec(card) == ImageSpec{CannyEdges{50, 100}}));
    card.method = ImageMethod::AsGiven;
    CHECK(imageSpec(card) == ImageSpec{AsGiven{}});

    // A record's image put back on the card (Reuse).
    applyImageSpec(CannyEdges{100, 200}, card);
    CHECK(card.method == ImageMethod::Canny && std::fabs(card.edgeDetail - 0.4f) < 1e-4f);
    card.edgeDetail = 0.65f;
    applyImageSpec(CannyEdges{0, 0}, card);            // thresholds not recorded: the card keeps its own
    CHECK(card.method == ImageMethod::Canny && card.edgeDetail == 0.65f);
    applyImageSpec(AsGiven{}, card);
    CHECK(card.method == ImageMethod::AsGiven && card.edgeDetail == 0.65f);

    CHECK(recordName(AsGiven{}).empty() && recordName(CannyEdges{}) == "canny");
    CHECK(sourcePhrase(AsGiven{}).empty() && sourcePhrase(CannyEdges{}) == "edges of ");
    CHECK((withDefaults(CannyEdges{0, 0}) == ImageSpec{CannyEdges{100, 200}}));
    CHECK((withDefaults(CannyEdges{60, 0}) == ImageSpec{CannyEdges{60, 200}}));
    CHECK(withDefaults(AsGiven{}) == ImageSpec{AsGiven{}});

    // A pose: its name, its phrase, the card and the generation data.
    CHECK(recordName(PoseOf{}) == "pose" && sourcePhrase(PoseOf{}) == "pose of ");
    CHECK((withDefaults(PoseOf{"dwpose", true}) == ImageSpec{PoseOf{"dwpose", true}}));
    {
        CardSettings poseCard;
        poseCard.edgeDetail = 0.65f;
        applyImageSpec(PoseOf{"dwpose", true}, poseCard);
        CHECK(poseCard.method == ImageMethod::Pose && poseCard.edgeDetail == 0.65f);
        CHECK((imageSpec(poseCard) == ImageSpec{PoseOf{"dwpose", false}}));   // the detector, never the hands
        CHECK(std::string(methodName(ImageMethod::Pose)) == "pose");
        ImageMethod m = ImageMethod::AsGiven;
        CHECK(methodFromName("pose", m) && m == ImageMethod::Pose);
        int skipped = 0;
        CardSettings back;
        cardFromJson(cardToJson(poseCard), back, skipped);
        CHECK(back == poseCard && skipped == 0 && back.detector == "dwpose");
        CHECK(cardToJson(poseCard).at("detector") == "dwpose");
        CHECK(!cardToJson(CardSettings{}).contains("detector"));   // none chosen: not written
        applyImageSpec(PoseOf{}, poseCard);                         // a record without a detector
        CHECK(poseCard.detector.empty() && (imageSpec(poseCard) == ImageSpec{PoseOf{}}));

        // What a ControlNet reads, from its name.
        CHECK(readsFromName("control_v11p_sd15_openpose") == Reads::Pose);
        CHECK(readsFromName("control_sdxl_OpenPose") == Reads::Pose && readsFromName("dw_pose_xl") == Reads::Pose);
        CHECK(readsFromName("control_v11p_sd15_canny") == Reads::Edges && readsFromName("control_sdxl_canny_mid") == Reads::Edges);
        CHECK(readsFromName("control_v11f1p_sd15_depth") == Reads::Depth && readsFromName("control_sdxl_depth_mid") == Reads::Depth);
        CHECK(readsFromName("control_v11p_sd15_lineart") == Reads::Unknown && readsFromName("") == Reads::Unknown);

        // The button's choices for each kind, and the click.
        using M = ImageMethod;
        CHECK((methodsFor(Reads::Edges) == std::vector<M>{M::Canny, M::AsGiven}));
        CHECK((methodsFor(Reads::Pose) == std::vector<M>{M::Pose, M::AsGiven}));
        CHECK((methodsFor(Reads::Depth) == std::vector<M>{M::Depth, M::AsGiven}));
        CHECK((methodsFor(Reads::Unknown) == std::vector<M>{M::Canny, M::Pose, M::Depth, M::AsGiven}));
        const DetectorsInstalled all{true, true}, none{false, false}, poseOnly{true, false};
        CHECK(nextMethod(Reads::Edges, M::Canny, all) == M::AsGiven && nextMethod(Reads::Edges, M::AsGiven, all) == M::Canny);
        CHECK(nextMethod(Reads::Pose, M::Pose, all) == M::AsGiven && nextMethod(Reads::Pose, M::AsGiven, all) == M::Pose);
        CHECK(nextMethod(Reads::Depth, M::Depth, all) == M::AsGiven && nextMethod(Reads::Depth, M::AsGiven, all) == M::Depth);
        CHECK(nextMethod(Reads::Unknown, M::Canny, all) == M::Pose && nextMethod(Reads::Unknown, M::Pose, all) == M::Depth);
        CHECK(nextMethod(Reads::Unknown, M::Depth, all) == M::AsGiven && nextMethod(Reads::Unknown, M::AsGiven, all) == M::Canny);
        CHECK(nextMethod(Reads::Pose, M::Canny, all) == M::Pose);        // a method the kind does not offer: its first
        CHECK(nextMethod(Reads::Edges, M::Pose, all) == M::Canny);
        // A method whose detector is not installed is passed over.
        CHECK(nextMethod(Reads::Unknown, M::Canny, none) == M::AsGiven);
        CHECK(nextMethod(Reads::Unknown, M::Canny, poseOnly) == M::Pose && nextMethod(Reads::Unknown, M::Pose, poseOnly) == M::AsGiven);
        CHECK(nextMethod(Reads::Pose, M::AsGiven, none) == M::AsGiven && nextMethod(Reads::Pose, M::Pose, none) == M::AsGiven);
        CHECK(nextMethod(Reads::Depth, M::AsGiven, poseOnly) == M::AsGiven);

        // Another ControlNet chosen: a photo method follows its kind.
        CHECK(methodForNet(Reads::Pose, M::Canny) == M::Pose && methodForNet(Reads::Edges, M::Pose) == M::Canny);
        CHECK(methodForNet(Reads::Pose, M::AsGiven) == M::AsGiven && methodForNet(Reads::Edges, M::AsGiven) == M::AsGiven);
        CHECK(methodForNet(Reads::Unknown, M::Canny) == M::Canny && methodForNet(Reads::Unknown, M::Pose) == M::Pose);
        CHECK(methodForNet(Reads::Depth, M::Canny) == M::Depth && methodForNet(Reads::Pose, M::Depth) == M::Pose);
        CHECK(methodForNet(Reads::Depth, M::AsGiven) == M::AsGiven && methodForNet(Reads::Unknown, M::Depth) == M::Depth);

        // An image of another shape than the run keeps its shape, with bars.
        CHECK((fitInside(512, 512, 512, 512) == Placement{0, 0, 512, 512}));
        CHECK((fitInside(2048, 3072, 512, 768) == Placement{0, 0, 512, 768}));       // the same shape, larger
        CHECK((fitInside(1000, 1000, 768, 512) == Placement{128, 0, 512, 512}));     // square in Wide: bars left and right
        CHECK((fitInside(1000, 1000, 512, 768) == Placement{0, 128, 512, 512}));     // square in Portrait: above and below
        CHECK((fitInside(832, 1216, 512, 768) == Placement{0, 10, 512, 748}));
        CHECK((fitInside(1023, 1024, 512, 512) == Placement{0, 0, 512, 512}));       // a pixel of rounding is no bar
        CHECK((fitInside(4000, 10, 512, 512) == Placement{0, 255, 512, 1}));         // never under a pixel
        CHECK((fitInside(0, -3, 64, 64) == Placement{0, 0, 64, 64}));
        CHECK((padToShape(640, 640, 512, 512) == Padding{640, 640, 0, 0}));          // its own canvas
        CHECK((padToShape(1000, 1000, 768, 512) == Padding{1500, 1000, 250, 0}));
        CHECK((padToShape(1000, 1000, 512, 768) == Padding{1000, 1500, 0, 250}));
        CHECK((padToShape(1023, 1024, 512, 512) == Padding{1023, 1024, 0, 0}));

        json block = json::object();
        writeRecordFields(block, PoseOf{"dwpose", true});
        CHECK(block.at("preprocess") == "pose" && block.at("detector") == "dwpose" && block.at("poseHands") == true);
        CHECK(!block.contains("poseDetector"));
        CHECK(!block.contains("cannyLow"));
        CHECK((readRecordFields(block) == ImageSpec{PoseOf{"dwpose", true}}));
        block = json::object();
        writeRecordFields(block, PoseOf{});
        CHECK(block.size() == 1 && (readRecordFields(block) == ImageSpec{PoseOf{}}));
        CHECK((readRecordFields(json::parse(R"({"preprocess": "pose", "detector": 3, "poseHands": "yes"})"))
               == ImageSpec{PoseOf{}}));                        // values of the wrong type are left out
        // The key of the first hours of 2026-12-05 is still read.
        CHECK((readRecordFields(json::parse(R"({"preprocess": "pose", "poseDetector": "dwpose"})"))
               == ImageSpec{PoseOf{"dwpose", false}}));

        // Depth: the same things.
        CHECK(recordName(DepthOf{}) == "depth" && sourcePhrase(DepthOf{}) == "depth of ");
        CHECK(detectorOf(DepthOf{"da"}) == "da" && detectorOf(PoseOf{"dw", true}) == "dw" && detectorOf(CannyEdges{}).empty());
        CHECK((withDefaults(DepthOf{"da"}) == ImageSpec{DepthOf{"da"}}));
        CardSettings depthCard;
        applyImageSpec(DepthOf{"da"}, depthCard);
        CHECK(depthCard.method == ImageMethod::Depth && depthCard.detector == "da");
        CHECK((imageSpec(depthCard) == ImageSpec{DepthOf{"da"}}));
        ImageMethod dm = ImageMethod::AsGiven;
        CHECK(methodFromName("depth", dm) && dm == ImageMethod::Depth);
        CardSettings depthBack;
        cardFromJson(cardToJson(depthCard), depthBack, skipped);
        CHECK(depthBack == depthCard && skipped == 0);
        block = json::object();
        writeRecordFields(block, DepthOf{"da"});
        CHECK(block.size() == 2 && block.at("preprocess") == "depth" && block.at("detector") == "da");
        CHECK((readRecordFields(block) == ImageSpec{DepthOf{"da"}}));
        CHECK((readRecordFields(json::parse(R"({"preprocess": "depth"})")) == ImageSpec{DepthOf{}}));
    }

    const CardSettings wild = clamped({"id", "img", ImageMethod::Canny, 3.0f, -1.0f, {}});
    CHECK(wild.edgeDetail == 1.0f && wild.strength == 0.0f && wild.id == "id" && wild.image == "img");

    // The card's JSON: one writer and reader.
    {
        const CardSettings saved{"control_v11p_sd15_canny", "out/photo.png", ImageMethod::AsGiven, 0.25f, 1.5f, {}};
        const json j = cardToJson(saved);
        CHECK(j.size() == 5 && j.at("method") == "none" && j.at("id") == "control_v11p_sd15_canny");
        CHECK(!j.contains("detectEdges"));
        CardSettings back;
        int skipped = 0;
        cardFromJson(j, back, skipped);
        CHECK(back == saved && skipped == 0);
        CHECK(cardToJson(CardSettings{}).at("method") == "canny");
    }
    // A file written before "method" existed: the switch "detectEdges".
    {
        CardSettings back;
        int skipped = 0;
        cardFromJson(json::parse(R"({"id": "c", "image": "p.png", "detectEdges": false,
                                     "edgeDetail": 0.25, "strength": 1.5})"), back, skipped);
        CHECK(back == (CardSettings{"c", "p.png", ImageMethod::AsGiven, 0.25f, 1.5f, {}}) && skipped == 0);
        CardSettings edges;
        edges.method = ImageMethod::AsGiven;
        cardFromJson(json::parse(R"({"detectEdges": true})"), edges, skipped);
        CHECK(edges.method == ImageMethod::Canny && skipped == 0);
        // "method" wins over an old key left in the file.
        cardFromJson(json::parse(R"({"method": "none", "detectEdges": true})"), edges, skipped);
        CHECK(edges.method == ImageMethod::AsGiven && skipped == 0);
    }
    // Nothing about the method: the card keeps what it has. A method this
    // version does not know, or of the wrong type, costs only itself.
    {
        CardSettings back;
        back.method = ImageMethod::AsGiven;
        int skipped = 0;
        cardFromJson(json::parse(R"({"id": "c"})"), back, skipped);
        CHECK(back.method == ImageMethod::AsGiven && back.id == "c" && skipped == 0);
        cardFromJson(json::parse(R"({"method": "something new", "strength": 0.5})"), back, skipped);
        CHECK(back.method == ImageMethod::AsGiven && back.strength == 0.5f && skipped == 1);
        cardFromJson(json::parse(R"({"method": 3, "detectEdges": "yes"})"), back, skipped);
        CHECK(back.method == ImageMethod::AsGiven && skipped == 2);
        cardFromJson(json::parse(R"({"detectEdges": "yes"})"), back, skipped);
        CHECK(back.method == ImageMethod::AsGiven && skipped == 3);
    }

    // The spec in a PNG's generation data: the keys of before 2026-12-05.
    {
        json block = {{"model", "m"}};
        writeRecordFields(block, AsGiven{});
        CHECK(block.dump() == R"({"model":"m"})");
        writeRecordFields(block, CannyEdges{60, 120});
        CHECK(block.dump() == R"({"cannyHigh":120,"cannyLow":60,"model":"m","preprocess":"canny"})");
        CHECK((readRecordFields(block) == ImageSpec{CannyEdges{60, 120}}));
        CHECK((readRecordFields(json::parse(R"({"preprocess": "canny"})")) == ImageSpec{CannyEdges{0, 0}}));
        CHECK((readRecordFields(json::parse(R"({"preprocess": "canny", "cannyLow": "x", "cannyHigh": 90})"))
              == ImageSpec{CannyEdges{0, 90}}));
        CHECK(readRecordFields(json::parse(R"({})")) == ImageSpec{AsGiven{}});
        CHECK(readRecordFields(json::parse(R"({"preprocess": ""})")) == ImageSpec{AsGiven{}});
        CHECK(readRecordFields(json::parse(R"({"preprocess": "something new", "cannyLow": 5})"))
              == ImageSpec{AsGiven{}});
        CHECK(readRecordFields(json::parse(R"({"preprocess": 7})")) == ImageSpec{AsGiven{}});
    }
    // A whole record, as images made before this change hold it.
    {
        const auto old = gallery::recordFromJson(R"({"version": 1, "steps": 20, "controlnet": {
            "model": "control_v11p_sd15_canny", "name": "canny", "source": "photo.png",
            "preprocess": "canny", "cannyLow": 75, "cannyHigh": 150, "strength": 0.8}})");
        CHECK((old && old->control.enabled && old->control.image == ImageSpec{CannyEdges{75, 150}}));
        if (old) {
            const json again = json::parse(gallery::recordToJson(*old));
            CHECK(again.at("controlnet") == json::parse(R"({"model": "control_v11p_sd15_canny",
                "name": "canny", "source": "photo.png", "preprocess": "canny", "cannyLow": 75,
                "cannyHigh": 150, "strength": 0.8})"));
        }
        const auto given = gallery::recordFromJson(R"({"version": 1, "controlnet": {
            "model": "m", "name": "n", "source": "edges.png", "strength": 1.0}})");
        CHECK(given && given->control.enabled && given->control.image == ImageSpec{AsGiven{}});
        if (given) CHECK(!json::parse(gallery::recordToJson(*given)).at("controlnet").contains("preprocess"));
    }

    // config.json and presets.json written before this change are read the same.
    {
        const fs::path dir = tmp / "control_spec";
        fs::create_directories(dir);
        const auto write = [](const fs::path& p, const std::string& body) {
            std::ofstream f(p, std::ios::binary);
            f << body;
        };
        const CardSettings expected{"control_v11p_sd15_canny", "out/photo.png", ImageMethod::AsGiven, 0.25f, 1.5f, {}};

        const fs::path configPath = dir / "config.json";
        write(configPath, R"({"controlCard": {"on": true, "id": "control_v11p_sd15_canny",
            "image": "out/photo.png", "detectEdges": false, "edgeDetail": 0.25, "strength": 1.5}})");
        AppConfig config = AppConfig::load(configPath.string());
        CHECK(config.controlCard.on && config.controlCard.settings == expected);
        CHECK(!fs::exists(configPath.string() + ".corrupt"));
        config.save(configPath.string());                  // written in today's form
        {
            std::ifstream f(configPath);
            const json saved = json::parse(f);
            CHECK(saved.at("controlCard").at("method") == "none" && saved.at("controlCard").at("on") == true);
            CHECK(!saved.at("controlCard").contains("detectEdges"));
        }
        CHECK(AppConfig::load(configPath.string()).controlCard == config.controlCard);

        const fs::path presetPath = dir / "presets.json";
        write(presetPath, R"([{"id": "preset_1", "name": "Old", "steps": 20, "cfg": 7.0,
            "controlnet": {"id": "control_v11p_sd15_canny", "image": "out/photo.png",
                           "detectEdges": false, "edgeDetail": 0.25, "strength": 1.5}},
            {"id": "preset_2", "name": "Edges",
             "controlnet": {"id": "c", "image": "p.png", "detectEdges": true, "edgeDetail": 0.6, "strength": 1.0}},
            {"id": "preset_3", "name": "No card"}])");
        PresetManager pm(presetPath.string());
        const auto p1 = pm.getPreset("preset_1");
        const auto p2 = pm.getPreset("preset_2");
        const auto p3 = pm.getPreset("preset_3");
        CHECK(p1 && p1->control.enabled && p1->control.settings == expected);
        CHECK(p2 && p2->control.enabled
              && p2->control.settings == (CardSettings{"c", "p.png", ImageMethod::Canny, 0.6f, 1.0f, {}}));
        CHECK(p3 && !p3->control.enabled);
        CHECK(!fs::exists(presetPath.string() + ".corrupt"));
    }
}

// Detectors: the catalog, the geometry between an image and a model's input,
// the two decoders, the skeleton's layout and what is drawn of it.
// The detailer's rules: what is redrawn, in which part of the image, through
// which mask (detail/DetailPlan.hpp).
static void testDetailPlan() {
    using namespace detail;
    const auto throws = [](const auto& call) {
        try { call(); } catch (const std::exception&) { return true; }
        return false;
    };
    const auto near = [](float a, float b) { return std::fabs(a - b) < 0.01f; };

    // ── Regions from a pose ──
    {
        // A face whose points fill 0.40 to 0.60 across and 0.20 to 0.40 down, in
        // an image of 1000 x 500: 200 x 100 pixels from (400, 100).
        detect::Person person;
        for (std::size_t i = 0; i < detect::kFacePoints; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(detect::kFacePoints - 1);
            person.face[i] = {0.40f + 0.20f * t, i % 2 ? 0.20f : 0.40f, 0.8f};
        }
        detect::Pose pose;
        pose.people.push_back(person);
        const auto regions = regionsOf(pose, 1000, 500, {});
        CHECK(regions.size() == 1 && regions[0].kind == Kind::Face);
        // A fifth more on each side, 45 % more above (the forehead), 15 % below.
        const detect::PixelBox& b = regions[0].box;
        CHECK(near(b.x0, 360.0f) && near(b.x1, 640.0f) && near(b.y0, 55.0f) && near(b.y1, 215.0f));
        CHECK(near(b.score, 0.8f));

        // Too few points seen: no face. Points under the visible score do not count.
        detect::Pose faint = pose;
        for (std::size_t i = kMinFacePoints - 1; i < detect::kFacePoints; ++i) faint.people[0].face[i].score = 0.1f;
        CHECK(regionsOf(faint, 1000, 500, {}).empty());
        faint.people[0].face[kMinFacePoints - 1].score = 0.5f;
        CHECK(regionsOf(faint, 1000, 500, {}).size() == 1);

        // Hands only when asked; faces first, then left and right hands.
        for (std::size_t i = 0; i < detect::kHandPoints; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(detect::kHandPoints - 1);
            pose.people[0].rightHand[i] = {0.10f + 0.05f * t, 0.80f + 0.10f * t, 0.9f};
        }
        CHECK(regionsOf(pose, 1000, 500, {}).size() == 1);
        const auto both = regionsOf(pose, 1000, 500, {true, true});
        CHECK(both.size() == 2 && both[0].kind == Kind::Face && both[1].kind == Kind::Hand);
        // 50 x 50 pixels from (100, 400), 30 % more on each side, kept inside the image.
        CHECK(near(both[1].box.x0, 85.0f) && near(both[1].box.x1, 165.0f)
              && near(both[1].box.y0, 385.0f) && near(both[1].box.y1, 465.0f));
        CHECK(regionsOf(pose, 1000, 500, {false, true}).size() == 1);
        CHECK(regionsOf(pose, 1000, 500, {false, false}).empty());

        // Both hands found at nearly the same place are one hand: the better seen.
        detect::Pose twice = pose;
        for (std::size_t i = 0; i < detect::kHandPoints; ++i) {
            twice.people[0].leftHand[i] = twice.people[0].rightHand[i];
            twice.people[0].leftHand[i].x += 0.004f;
            twice.people[0].leftHand[i].score = 0.5f;
        }
        const auto once = regionsOf(twice, 1000, 500, {false, true});
        CHECK(once.size() == 1 && near(once[0].box.score, 0.9f) && near(once[0].box.x0, 85.0f));
        // Apart, they are two.
        for (auto& k : twice.people[0].leftHand) k.x += 0.3f;
        CHECK(regionsOf(twice, 1000, 500, {false, true}).size() == 2);

        // The largest face first, whatever the order of the people.
        detect::Pose crowd;
        detect::Person smallOne = person;
        for (auto& k : smallOne.face) { k.x = 0.1f + (k.x - 0.4f) * 0.25f; k.y = 0.6f + (k.y - 0.2f) * 0.25f; }
        crowd.people = {smallOne, person};
        const auto faces = regionsOf(crowd, 1000, 500, {});
        CHECK(faces.size() == 2 && near(faces[0].box.x0, 360.0f) && faces[1].box.x1 < 200.0f);

        // A box that would leave the image stops at its edge; a tiny one is no region.
        detect::Pose corner = pose;
        for (auto& k : corner.people[0].face) { k.x -= 0.40f; k.y -= 0.20f; }
        const auto atCorner = regionsOf(corner, 1000, 500, {});
        CHECK(atCorner.size() == 1 && atCorner[0].box.x0 == 0.0f && atCorner[0].box.y0 == 0.0f);
        CHECK(regionsOf(pose, 20, 10, {}).empty());
        CHECK(regionsOf(detect::Pose{}, 1000, 500, {true, true}).empty());
        CHECK(std::string(kindName(Kind::Face)) == "face" && std::string(kindName(Kind::Hand)) == "hand");
    }

    // ── The area around a box ──
    {
        // 100 x 80 around (500, 300): twice the larger side, square for a square run.
        const detect::PixelBox box{450.0f, 260.0f, 550.0f, 340.0f, 1.0f};
        CHECK(areaAround(box, 1024, 1024, 512, 512) == (Area{400, 200, 200, 200}));
        // A run that is not square gives its shape to the area.
        CHECK(areaAround(box, 1024, 1024, 768, 512) == (Area{380, 220, 240, 160}));
        CHECK(areaAround(box, 1024, 1024, 512, 768) == (Area{400, 150, 200, 300}));
        // Near an edge the area moves inside rather than shrinking.
        const detect::PixelBox edge{0.0f, 0.0f, 100.0f, 100.0f, 1.0f};
        CHECK(areaAround(edge, 1024, 1024, 512, 512) == (Area{0, 0, 200, 200}));
        const detect::PixelBox far{950.0f, 950.0f, 1024.0f, 1024.0f, 1.0f};
        CHECK(areaAround(far, 1024, 1024, 512, 512) == (Area{876, 876, 148, 148}));
        // An image too small for it: the largest area of the run's shape.
        const detect::PixelBox big{100.0f, 50.0f, 500.0f, 350.0f, 1.0f};
        CHECK(areaAround(big, 600, 400, 512, 512) == (Area{100, 0, 400, 400}));
        CHECK(areaAround(box, 1024, 1024, 512, 512, 3.0f) == (Area{350, 150, 300, 300}));
        CHECK(throws([&] { areaAround(detect::PixelBox{5.0f, 5.0f, 5.0f, 9.0f, 1.0f}, 100, 100, 512, 512); }));
        CHECK(throws([&] { areaAround(box, 0, 100, 512, 512); }));
        CHECK(throws([&] { areaAround(box, 1024, 1024, 512, 0); }));
    }

    // ── Worth redrawing ──
    {
        CHECK(gains(Area{0, 0, 200, 200}, 512, 512));
        CHECK(gains(Area{0, 0, 409, 409}, 512, 512));
        CHECK(!gains(Area{0, 0, 410, 410}, 512, 512));   // under a quarter more
        CHECK(!gains(Area{0, 0, 600, 600}, 512, 512));
        CHECK(gains(Area{0, 0, 600, 600}, 1024, 1024));
        CHECK(!gains(Area{}, 512, 512));
    }

    // ── The mask of a box in its area ──
    {
        // The box is the middle half of its area: an ellipse of radius 4 in a mask of 16.
        const Area area{400, 200, 200, 200};
        const detect::PixelBox box{450.0f, 250.0f, 550.0f, 350.0f, 1.0f};
        const auto mask = areaMask(box, area, 16, 16);
        CHECK(mask.size() == 256);
        const auto at = [&](int x, int y) { return mask[static_cast<std::size_t>(y) * 16 + x]; };
        CHECK(at(8, 8) == 255 && at(7, 7) == 255 && at(4, 8) == 255 && at(11, 7) == 255);
        CHECK(at(3, 8) == 0 && at(12, 8) == 0 && at(8, 3) == 0 && at(8, 12) == 0);
        CHECK(at(4, 4) == 0 && at(11, 11) == 0);   // the corners of the box are outside the ellipse
        CHECK(at(0, 0) == 0 && at(15, 15) == 0);
        // Stretched with the area: a mask that is not square.
        const auto wide = areaMask(box, area, 32, 16);
        CHECK(wide.size() == 512 && wide[8 * 32 + 9] == 255 && wide[8 * 32 + 7] == 0);
        // A box that leaves its area is cut at the edge, not an error.
        const auto cut = areaMask(detect::PixelBox{300.0f, 250.0f, 500.0f, 350.0f, 1.0f}, area, 16, 16);
        CHECK(cut[8 * 16 + 0] == 255 && cut[8 * 16 + 9] == 0);
        CHECK(areaMask(box, area, 0, 16).empty());
    }
}

static void testDetection(const fs::path& tmp) {
    using namespace detect;
    const auto near = [](float a, float b) { return std::fabs(a - b) < 1e-3f; };
    const auto throws = [](const auto& call) {
        try { call(); } catch (const std::exception&) { return true; }
        return false;
    };

    // ── An image fitted in a detector's input, and back ──
    {
        const Letterbox fit = letterbox(1024, 512, 640, 640);
        CHECK(near(fit.ratio, 0.625f) && fit.contentW == 640 && fit.contentH == 320);
        const Letterbox tall = letterbox(300, 900, 640, 640);
        CHECK(tall.contentH == 640 && tall.contentW == 213);
        const PixelBox back = toImage(PixelBox{64.0f, 32.0f, 320.0f, 160.0f, 0.9f}, fit, 1024, 512);
        CHECK(near(back.x0, 102.4f) && near(back.y0, 51.2f) && near(back.x1, 512.0f) && near(back.y1, 256.0f));
        CHECK(back.score == 0.9f);
        const PixelBox outside = toImage(PixelBox{-20.0f, -5.0f, 700.0f, 400.0f, 0.5f}, fit, 1024, 512);
        CHECK(outside.x0 == 0.0f && outside.y0 == 0.0f && outside.x1 == 1024.0f && outside.y1 == 512.0f);
        CHECK(throws([] { letterbox(0, 10, 640, 640); }));
    }
    {
        // A box of 100 x 200 around (150, 200), shown with a quarter more, in a 288 x 384 input.
        const Crop crop = personCrop(PixelBox{100.0f, 100.0f, 200.0f, 300.0f, 1.0f}, 288, 384, 1.25f);
        CHECK(near(crop.width, 187.5f) && near(crop.height, 250.0f));
        CHECK(near(crop.left, 56.25f) && near(crop.top, 75.0f));
        const PixelPoint centre = toImage(PixelPoint{144.0f, 192.0f, 0.7f}, crop, 288, 384);
        CHECK(near(centre.x, 150.0f) && near(centre.y, 200.0f) && centre.score == 0.7f);
        const PixelPoint corner = toImage(PixelPoint{0.0f, 0.0f, 1.0f}, crop, 288, 384);
        CHECK(near(corner.x, 56.25f) && near(corner.y, 75.0f));
        // A wide box takes the input's shape by growing in height.
        const Crop wide = personCrop(PixelBox{0.0f, 0.0f, 300.0f, 100.0f, 1.0f}, 288, 384, 1.0f);
        CHECK(near(wide.width, 300.0f) && near(wide.height, 400.0f) && near(wide.top, -150.0f));
        CHECK(throws([] { personCrop(PixelBox{5.0f, 5.0f, 5.0f, 9.0f, 1.0f}, 288, 384, 1.25f); }));
    }

    // ── Person boxes from a YOLOX output ──
    {
        // An input of 64 x 64: grids of 8x8, 4x4 and 2x2 cells = 84 rows; two classes.
        constexpr std::size_t rows = 84, cols = 7;
        std::vector<float> out(rows * cols, 0.0f);
        const auto set = [&](std::size_t row, std::array<float, cols> v) {
            std::copy(v.begin(), v.end(), out.begin() + static_cast<std::ptrdiff_t>(row * cols));
        };
        // Cell (2, 3) of the first grid: centre (20, 28), 16 x 32, score 0.9 x 0.8.
        set(3 * 8 + 2, {0.5f, 0.5f, std::log(2.0f), std::log(4.0f), 0.9f, 0.8f, 0.1f});
        // The same object seen by the second grid, with a lower score.
        set(64 + 1 * 4 + 1, {0.25f, 0.75f, 0.0f, std::log(2.0f), 0.5f, 1.0f, 0.0f});
        // Another object, of the other class only.
        set(7 * 8 + 7, {0.5f, 0.5f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f});
        // A weak one elsewhere: a candidate, but under the final threshold.
        set(0, {0.5f, 0.5f, 0.0f, 0.0f, 0.5f, 0.4f, 0.0f});
        // A second person, in the last grid: centre (48, 48), 32 x 32, score 0.6.
        set(64 + 16 + 1 * 2 + 1, {0.5f, 0.5f, 0.0f, 0.0f, 1.0f, 0.6f, 0.0f});

        const std::vector<PixelBox> boxes = decodeYolox(out.data(), rows, cols, 64, 64, YoloxParams{});
        CHECK(boxes.size() == 2);
        if (boxes.size() == 2) {
            CHECK(near(boxes[0].score, 0.72f) && near(boxes[0].x0, 12.0f) && near(boxes[0].y0, 12.0f)
                  && near(boxes[0].x1, 28.0f) && near(boxes[0].y1, 44.0f));
            CHECK(near(boxes[1].score, 0.6f) && near(boxes[1].x0, 32.0f) && near(boxes[1].x1, 64.0f));
        }
        YoloxParams other;
        other.classIndex = 1;
        const auto others = decodeYolox(out.data(), rows, cols, 64, 64, other);
        CHECK(others.size() == 1 && near(others[0].x0, 56.0f) && near(others[0].x1, 64.0f));
        YoloxParams all;
        all.scoreMin = 0.15f;
        CHECK(decodeYolox(out.data(), rows, cols, 64, 64, all).size() == 3);   // the weak one too
        CHECK(throws([&] { decodeYolox(out.data(), rows - 1, cols, 64, 64, YoloxParams{}); }));
        CHECK(throws([&] { decodeYolox(out.data(), rows, 5, 64, 64, YoloxParams{}); }));   // no class
        other.classIndex = 2;
        CHECK(throws([&] { decodeYolox(out.data(), rows, cols, 64, 64, other); }));
        CHECK(throws([&] { decodeYolox(nullptr, rows, cols, 64, 64, YoloxParams{}); }));

        // Overlap removal keeps the best of a group and what does not overlap.
        const auto kept = nonMaxSuppression({{0, 0, 10, 10, 0.5f}, {1, 1, 11, 11, 0.9f},
                                             {50, 50, 60, 60, 0.2f}, {0, 0, 10, 10, 0.4f}}, 0.45f);
        CHECK(kept.size() == 2 && kept[0].score == 0.9f && kept[1].score == 0.2f);
        CHECK(nonMaxSuppression({}, 0.45f).empty());
    }

    // ── Joints from a SimCC output ──
    {
        // Two points, 8 bins along the width, 6 along the height, 2 bins per pixel.
        std::vector<float> xs(2 * 8, 0.0f), ys(2 * 6, 0.0f);
        xs[5] = 0.8f; ys[2] = 0.6f;            // point 0: bins 5 and 2
        xs[8 + 7] = 0.2f; ys[6 + 0] = 0.9f;    // point 1: bins 7 and 0
        const auto points = decodeSimcc(xs.data(), 8, ys.data(), 6, 2, 2.0f);
        CHECK(points.size() == 2);
        if (points.size() == 2) {
            CHECK(near(points[0].x, 2.5f) && near(points[0].y, 1.0f) && near(points[0].score, 0.6f));
            CHECK(near(points[1].x, 3.5f) && near(points[1].y, 0.0f) && near(points[1].score, 0.2f));
        }
        xs[5] = 7.0f; ys[2] = 3.0f;            // scores above 1 are kept in 0 to 1
        CHECK(decodeSimcc(xs.data(), 8, ys.data(), 6, 2, 2.0f)[0].score == 1.0f);
        CHECK(throws([&] { decodeSimcc(xs.data(), 8, ys.data(), 6, 2, 0.0f); }));
        CHECK(throws([&] { decodeSimcc(nullptr, 8, ys.data(), 6, 2, 2.0f); }));
    }

    // ── The model's 133 points as a person ──
    Person everyone;
    {
        std::vector<Keypoint> points(kCocoWholeBodyPoints);
        for (std::size_t i = 0; i < points.size(); ++i)
            points[i] = {static_cast<float>(i) / 200.0f, static_cast<float>(i) / 400.0f, 0.9f};
        const auto at = [](std::size_t i) { return static_cast<float>(i) / 200.0f; };
        const Person p = personFromCocoWholeBody(points);
        everyone = p;
        CHECK(near(p.body[Nose].x, at(0)) && near(p.body[RightShoulder].x, at(6)) && near(p.body[LeftShoulder].x, at(5)));
        CHECK(near(p.body[RightElbow].x, at(8)) && near(p.body[RightWrist].x, at(10)));
        CHECK(near(p.body[LeftElbow].x, at(7)) && near(p.body[LeftWrist].x, at(9)));
        CHECK(near(p.body[RightHip].x, at(12)) && near(p.body[RightKnee].x, at(14)) && near(p.body[RightAnkle].x, at(16)));
        CHECK(near(p.body[LeftHip].x, at(11)) && near(p.body[LeftKnee].x, at(13)) && near(p.body[LeftAnkle].x, at(15)));
        CHECK(near(p.body[RightEye].x, at(2)) && near(p.body[LeftEye].x, at(1)));
        CHECK(near(p.body[RightEar].x, at(4)) && near(p.body[LeftEar].x, at(3)));
        // The neck: the middle of the two shoulders.
        CHECK(near(p.body[Neck].x, 5.5f / 200.0f) && near(p.body[Neck].y, 5.5f / 400.0f) && near(p.body[Neck].score, 0.9f));
        CHECK(near(p.feet[0].x, at(17)) && near(p.feet[5].x, at(22)));
        CHECK(near(p.face[0].x, at(23)) && near(p.face[67].x, at(90)));
        CHECK(near(p.leftHand[0].x, at(91)) && near(p.leftHand[20].x, at(111)));
        CHECK(near(p.rightHand[0].x, at(112)) && near(p.rightHand[20].x, at(132)));

        points[5].score = 0.5f;                          // the neck is as sure as the less sure shoulder
        CHECK(near(personFromCocoWholeBody(points).body[Neck].score, 0.5f));
        points[6].score = 0.1f;                          // one shoulder not seen: no neck
        CHECK(personFromCocoWholeBody(points).body[Neck].score == 0.0f);
        points.pop_back();
        CHECK(throws([&] { personFromCocoWholeBody(points); }));
        CHECK(knownLayout("coco-wholebody-133") && !knownLayout("coco-17") && !knownLayout(""));
    }

    // ── What is drawn of a pose ──
    {
        CHECK(thicknessFor(499, 300) == 1.0f && thicknessFor(512, 512) == 2.0f);
        CHECK(thicknessFor(1024, 768) == 3.0f && thicknessFor(600, 2000) == 4.0f);

        Pose pose;
        pose.people.push_back(everyone);
        const PoseDrawing body = layoutPose(pose, 1024, 1024);
        CHECK(body.limbs.size() == 17 && body.joints.size() == 18);
        CHECK(body.handLines.empty() && body.handDots.empty() && body.faceDots.empty());
        if (body.limbs.size() == 17 && body.joints.size() == 18) {
            // Neck to right shoulder, in the darkened first colour, 12 pixels of half width at 1024.
            const Limb& first = body.limbs[0];
            CHECK(near(first.x0, everyone.body[Neck].x * 1024.0f) && near(first.x1, everyone.body[RightShoulder].x * 1024.0f));
            CHECK((first.color == Rgb{153, 0, 0}) && first.halfWidth == 12.0f);
            CHECK((body.limbs[16].color == Rgb{153, 0, 102}));
            CHECK((body.joints[0].color == Rgb{255, 0, 0}) && body.joints[0].radius == 12.0f);
            CHECK((body.joints[17].color == Rgb{255, 0, 85}));
            CHECK(near(body.joints[Nose].y, everyone.body[Nose].y * 1024.0f));
        }
        CHECK(layoutPose(pose, 400, 400).limbs[0].halfWidth == 4.0f);          // the original thickness
        DrawOptions thin;
        thin.thickness = 1.5f;
        CHECK(layoutPose(pose, 1024, 1024, thin).limbs[0].halfWidth == 6.0f);  // set by the caller

        // A wrist that is not seen takes its limb with it, and nothing else.
        pose.people[0].body[RightWrist].score = 0.1f;
        const PoseDrawing noWrist = layoutPose(pose, 512, 512);
        CHECK(noWrist.limbs.size() == 16 && noWrist.joints.size() == 17);
        // No neck: the five limbs that start from it go.
        pose.people[0].body[Neck].score = 0.0f;
        CHECK(layoutPose(pose, 512, 512).limbs.size() == 11);

        DrawOptions withHands;
        withHands.hands = true;
        const PoseDrawing hands = layoutPose(pose, 512, 512, withHands);
        CHECK(hands.handLines.size() == 40 && hands.handDots.size() == 42 && hands.faceDots.empty());
        if (hands.handLines.size() == 40) {
            CHECK((hands.handLines[0].color == Rgb{255, 0, 0}) && hands.handLines[0].width == 4.0f);
            CHECK((hands.handLines[10].color == Rgb{0, 255, 255}));       // half way round the colours
        }
        DrawOptions withFace;
        withFace.face = true;
        CHECK(layoutPose(pose, 512, 512, withFace).faceDots.size() == 68);

        pose.people.push_back(everyone);                                   // two people
        CHECK(layoutPose(pose, 512, 512).limbs.size() == 11 + 17);
        CHECK(layoutPose(Pose{}, 512, 512).limbs.empty());
        CHECK(throws([&] { layoutPose(pose, 0, 512); }));
    }

    // ── A pose as JSON ──
    {
        Pose pose;
        pose.personFound = false;
        everyone.box = {0.1f, 0.2f, 0.9f, 0.95f, 0.76f};
        pose.people.push_back(everyone);
        const nlohmann::json j = poseToJson(pose);
        CHECK(j.at("personFound") == false && j.at("people").size() == 1);
        CHECK(j.at("people")[0].at("body").size() == 18 && j.at("people")[0].at("leftHand").size() == 21);
        CHECK(j.at("people")[0].at("face").size() == 68 && j.at("people")[0].at("feet").size() == 6);
        const auto back = poseFromJson(j);
        CHECK(back.has_value());
        if (back) {
            CHECK(!back->personFound && back->people.size() == 1);
            CHECK(near(back->people[0].box.x1, 0.9f) && near(back->people[0].box.score, 0.76f));
            CHECK(near(back->people[0].body[Neck].x, everyone.body[Neck].x));
            CHECK(near(back->people[0].rightHand[20].y, everyone.rightHand[20].y));
            CHECK(poseToJson(*back) == j);                 // written the same again
        }
        CHECK(poseToJson(Pose{}).dump() == R"({"people":[],"personFound":true})");
        CHECK(!poseFromJson(nlohmann::json::parse("[]")));
        CHECK(!poseFromJson(nlohmann::json::parse(R"({"people": 3})")));
        nlohmann::json broken = j;
        broken["people"][0]["body"].erase(0);              // 17 points
        CHECK(!poseFromJson(broken));
        broken = j;
        broken["people"][0]["box"] = {0.1, 0.2};
        CHECK(!poseFromJson(broken));
    }

    // ── Depth: the size the model is given, and its output as 0 to 1 ──
    {
        CHECK((depthInputSize(512, 512, 518, 14, 1036) == InputSize{518, 518}));
        CHECK((depthInputSize(1024, 1024, 518, 14, 1036) == InputSize{518, 518}));
        CHECK((depthInputSize(1024, 768, 518, 14, 1036) == InputSize{686, 518}));     // 690.7 -> 49 x 14
        CHECK((depthInputSize(768, 1024, 518, 14, 1036) == InputSize{518, 686}));
        CHECK((depthInputSize(4000, 1000, 518, 14, 1036) == InputSize{1036, 266}));   // long side held at maxSide: 259 -> 19 x 14
        CHECK((depthInputSize(100, 5000, 518, 14, 1036) == InputSize{14, 1036}));     // 20.7 -> 1 x 14
        CHECK((depthInputSize(5000, 20, 518, 14, 1036) == InputSize{1036, 14}));      // never under one multiple
        CHECK((depthInputSize(640, 480, 384, 32, 768) == InputSize{512, 384}));
        CHECK((depthInputSize(300, 200, 100, 1, 1000) == InputSize{150, 100}));
        CHECK(throws([] { depthInputSize(0, 10, 518, 14, 1036); }));
        CHECK(throws([] { depthInputSize(10, 10, 518, 0, 1036); }));
        CHECK(throws([] { depthInputSize(10, 10, 518, 14, 500); }));

        std::vector<float> values{2.0f, 4.0f, 3.0f, 6.0f};
        normalizeNearness(values);
        CHECK(values[0] == 0.0f && near(values[1], 0.5f) && near(values[2], 0.25f) && values[3] == 1.0f);
        std::vector<float> flat{5.0f, 5.0f, 5.0f};
        normalizeNearness(flat);
        CHECK(flat[0] == 0.0f && flat[1] == 0.0f && flat[2] == 0.0f);
        std::vector<float> broken{1.0f, std::nanf(""), 3.0f, std::numeric_limits<float>::infinity()};
        normalizeNearness(broken);
        CHECK(broken[0] == 0.0f && broken[1] == 0.0f && broken[2] == 1.0f && broken[3] == 0.0f);
        std::vector<float> none;
        normalizeNearness(none);
        CHECK(none.empty());
    }

    // ── The detectors installed ──
    {
        const fs::path root = tmp / "detectors";
        fs::remove_all(root);
        const auto write = [](const fs::path& p, const std::string& body) {
            fs::create_directories(p.parent_path());
            std::ofstream f(p, std::ios::binary);
            f << body;
        };
        const auto reason = [&](const fs::path& dir) {
            try { describe(dir); } catch (const std::exception& e) { return std::string(e.what()); }
            return std::string("no error");
        };
        const std::string good = R"({"kind": "detector", "task": "pose", "name": "Test pose",
            "person": {"onnx": "p.onnx", "format": "yolox", "size": [640, 320], "channels": "bgr",
                       "mean": [0, 0, 0], "scale": [1, 1, 1], "scoreMin": 0.5},
            "keypoints": {"onnx": "k.onnx", "format": "simcc", "size": [192, 256], "channels": "rgb",
                          "mean": [1, 2, 3], "scale": [4, 5, 6], "layout": "coco-wholebody-133"},
            "license": "Apache-2.0"})";
        const auto make = [&](const std::string& id, const std::string& description, bool withModels = true) {
            write(root / id / "detector.json", description);
            if (withModels) { write(root / id / "p.onnx", "x"); write(root / id / "k.onnx", "x"); }
            return root / id;
        };
        const auto edited = [&](const std::string& from, const std::string& to) {
            std::string s = good;
            const auto at = s.find(from);
            CHECK(at != std::string::npos);
            if (at != std::string::npos) s.replace(at, from.size(), to);
            return s;
        };

        const DetectorInfo info = describe(make("b_good", good));
        const StageInfo& person    = poseModels(info).person;
        const StageInfo& keypoints = poseModels(info).keypoints;
        CHECK(info.id == "b_good" && info.name == "Test pose" && info.task == Task::Pose);
        CHECK(info.license == "Apache-2.0" && info.description.empty());
        CHECK(person.format == "yolox" && person.inputW == 640 && person.inputH == 320);
        CHECK(!person.rgb && person.scoreMin == 0.5f && person.nms == 0.45f && person.pad == 114);
        CHECK(fs::path(person.onnxFile) == root / "b_good" / "p.onnx");
        CHECK(keypoints.format == "simcc" && keypoints.inputW == 192 && keypoints.inputH == 256);
        CHECK(keypoints.rgb && keypoints.split == 2.0f && keypoints.boxPadding == 1.25f);
        CHECK((keypoints.mean == std::array<float, 3>{1.0f, 2.0f, 3.0f}));
        CHECK((keypoints.scale == std::array<float, 3>{4.0f, 5.0f, 6.0f}));
        CHECK(describe(root / "b_good" / "").id == "b_good");          // a separator at the end

        // Each of these says what is wrong, and names the folder.
        CHECK(reason(make("no_models", good, false)).find("no_models: person: the model file p.onnx is not there")
              != std::string::npos);
        CHECK(reason(make("other_format", edited(R"("format": "yolox")", R"("format": "yolov8")")))
              .find("format \"yolov8\" is not one this version reads") != std::string::npos);
        CHECK(reason(make("other_layout", edited("coco-wholebody-133", "coco-17")))
              .find("layout \"coco-17\"") != std::string::npos);
        CHECK(reason(make("other_task", edited(R"("task": "pose")", R"("task": "faces")")))
              .find("task \"faces\" is not one this version knows") != std::string::npos);
        CHECK(reason(make("not_detector", edited(R"("kind": "detector")", R"("kind": "controlnet")")))
              .find("\"kind\" is not \"detector\"") != std::string::npos);
        CHECK(reason(make("bad_size", edited("[640, 320]", "[640, 330]"))).find("not a multiple of 32") != std::string::npos);
        CHECK(reason(make("no_size", edited(R"("size": [192, 256], )", ""))).find("keypoints: \"size\" is missing")
              != std::string::npos);
        CHECK(reason(make("bad_channels", edited(R"("channels": "bgr")", R"("channels": "grb")")))
              .find("neither \"rgb\" nor \"bgr\"") != std::string::npos);
        CHECK(reason(make("zero_scale", edited("[4, 5, 6]", "[4, 0, 6]"))).find("not positive") != std::string::npos);
        CHECK(reason(make("bad_threshold", edited(R"("scoreMin": 0.5)", R"("scoreMin": 1.5)")))
              .find("\"scoreMin\" is out of range") != std::string::npos);
        CHECK(reason(make("path_out", edited(R"("onnx": "p.onnx")", R"("onnx": "../b_good/p.onnx")")))
              .find("file name inside the folder") != std::string::npos);
        CHECK(reason(make("no_keypoints", edited(R"("keypoints")", R"("joints")"))).find("\"keypoints\" is missing")
              != std::string::npos);
        CHECK(reason(make("not_json", "{ not json")).find("not a JSON object") != std::string::npos);
        CHECK(reason(root / "nowhere").find("no detector.json") != std::string::npos);

        // A depth detector: one model, no fixed size.
        const std::string depthGood = R"({"kind": "detector", "task": "depth", "name": "Test depth",
            "depth": {"onnx": "k.onnx", "format": "depth-map", "side": 518, "multiple": 14, "maxSide": 1036,
                      "channels": "rgb", "mean": [1, 2, 3], "scale": [4, 5, 6]}})";
        const auto depthEdited = [&](const std::string& from, const std::string& to) {
            std::string s = depthGood;
            const auto at = s.find(from);
            CHECK(at != std::string::npos);
            if (at != std::string::npos) s.replace(at, from.size(), to);
            return s;
        };
        {
            const DetectorInfo d = describe(make("c_depth", depthGood));
            CHECK(d.task == Task::Depth && d.name == "Test depth");
            const StageInfo& stage = depthModel(d).depth;
            CHECK(stage.format == "depth-map" && stage.side == 518 && stage.multiple == 14 && stage.maxSide == 1036);
            CHECK(stage.rgb && (stage.mean == std::array<float, 3>{1.0f, 2.0f, 3.0f}));
            CHECK(fs::path(stage.onnxFile) == root / "c_depth" / "k.onnx");
            CHECK(throws([&] { poseModels(d); }) && !throws([&] { poseModels(info); }) && throws([&] { depthModel(info); }));
            // maxSide left out: twice the side.
            CHECK(depthModel(describe(make("c_depth_defaults", depthEdited(R"("maxSide": 1036,)", "")))).depth.maxSide == 1036);
        }
        CHECK(reason(make("depth_no_side", depthEdited(R"("side": 518, )", ""))).find("depth: \"side\" is missing")
              != std::string::npos);
        CHECK(reason(make("depth_bad_side", depthEdited(R"("side": 518)", R"("side": 520)")))
              .find("\"side\" is not a multiple of \"multiple\"") != std::string::npos);
        CHECK(reason(make("depth_as_pose", depthEdited(R"("task": "depth")", R"("task": "pose")")))
              .find("\"person\" is missing") != std::string::npos);
        CHECK(std::string(taskName(Task::Pose)) == "pose" && std::string(taskName(Task::Depth)) == "depth");

        make("a_good", edited("Test pose", "First"));
        fs::create_directories(root / "not_a_detector");               // no detector.json: left out silently
        write(root / "a_file.txt", "x");
        const Catalog catalog = scan(root);
        CHECK(catalog.detectors.size() == 4 && catalog.rejected.size() == 16);
        if (catalog.detectors.size() == 4) {
            CHECK(catalog.detectors[0].id == "a_good" && catalog.detectors[1].id == "b_good");
            CHECK(catalog.detectors[2].id == "c_depth" && catalog.detectors[3].id == "c_depth_defaults");
            CHECK(select(catalog.detectors, Task::Pose, "b_good") == &catalog.detectors[1]);
            CHECK(select(catalog.detectors, Task::Pose, "") == &catalog.detectors[0]);
            CHECK(select(catalog.detectors, Task::Pose, "gone") == &catalog.detectors[0]);
            // By task: a depth detector is never the answer for a pose, and the other way.
            CHECK(select(catalog.detectors, Task::Depth, "") == &catalog.detectors[2]);
            CHECK(select(catalog.detectors, Task::Depth, "b_good") == &catalog.detectors[2]);
            CHECK(select(catalog.detectors, Task::Pose, "c_depth") == &catalog.detectors[0]);
        }
        if (!catalog.rejected.empty()) CHECK(catalog.rejected[0].id == "bad_channels");
        CHECK(select({}, Task::Pose, "x") == nullptr);
        const Catalog none = scan(root / "nowhere");
        CHECK(none.detectors.empty() && none.rejected.empty());

        // The description file the repository ships is a usable one.
        const fs::path shipped = fs::path(DETECTORS_SOURCE_DIR) / "dwpose" / "detector.json";
        std::ifstream f(shipped, std::ios::binary);
        const std::string body((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        CHECK(!body.empty());
        write(root / "dwpose" / "detector.json", body);
        write(root / "dwpose" / "yolox_l.onnx", "x");
        write(root / "dwpose" / "dw-ll_ucoco_384.onnx", "x");
        CHECK(reason(root / "dwpose") == "no error");
        if (reason(root / "dwpose") == "no error") {
            const DetectorInfo dw = describe(root / "dwpose");
            const PoseModels& m = poseModels(dw);
            CHECK(m.person.inputW == 640 && m.person.inputH == 640 && !m.person.rgb && m.person.classIndex == 0);
            CHECK(m.keypoints.inputW == 288 && m.keypoints.inputH == 384 && m.keypoints.rgb);
            CHECK(near(m.keypoints.mean[0], 123.675f) && near(m.keypoints.scale[2], 57.375f));
            CHECK(throws([&] { depthModel(dw); }));
            CHECK(!dw.license.empty() && !dw.source.empty());
        }
        const fs::path shippedDepth = fs::path(DETECTORS_SOURCE_DIR) / "depth_anything_v2_small" / "detector.json";
        std::ifstream fd(shippedDepth, std::ios::binary);
        const std::string depthBody((std::istreambuf_iterator<char>(fd)), std::istreambuf_iterator<char>());
        CHECK(!depthBody.empty());
        write(root / "depth_anything_v2_small" / "detector.json", depthBody);
        write(root / "depth_anything_v2_small" / "depth_anything_v2_vits.onnx", "x");
        CHECK(reason(root / "depth_anything_v2_small") == "no error");
        if (reason(root / "depth_anything_v2_small") == "no error") {
            const DetectorInfo da = describe(root / "depth_anything_v2_small");
            CHECK(da.task == Task::Depth && depthModel(da).depth.side == 518 && depthModel(da).depth.multiple == 14);
            CHECK(depthModel(da).depth.rgb && near(depthModel(da).depth.mean[0], 123.675f) && !da.license.empty());
        }
    }
}

static void testControlNetInfo(const fs::path& tmp) {
    const fs::path dir = tmp / "controlnet_info";
    const auto load  = [&] { return sd::loadControlNetInfo(dir.string()); };
    const auto fails = [&](const char* expected) {
        std::string msg;
        try { load(); } catch (const std::exception& e) { msg = e.what(); }
        return msg.find(expected) != std::string::npos;
    };
    CHECK(fails("folder not found"));
    fs::create_directories(dir);
    CHECK(fails("no controlnet.json"));
    const auto write = [&](const std::string& body) { std::ofstream(dir / "controlnet.json") << body; };

    // As scripts/export_controlnet.py writes it.
    write(R"({"kind": "controlnet", "type": "sd15",
              "components": {"controlnet": {"onnx": "controlnet.onnx"}},
              "down_block_residuals": 12})");
    {
        const sd::ControlNetInfo info = load();
        CHECK(info.type == ModelType::SD15 && info.onnxFile == "controlnet.onnx" && info.downResiduals == 12);
    }
    write(R"({"kind": "controlnet", "type": "sdxl",
              "components": {"controlnet": {"onnx": "cn.onnx"}}, "down_block_residuals": 9})");
    CHECK(load().type == ModelType::SDXL && load().downResiduals == 9);

    // Refused, with the file named.
    write("{ not json");
    CHECK(fails("controlnet.json"));
    write(R"({"type": "sd15", "components": {"controlnet": {"onnx": "controlnet.onnx"}}, "down_block_residuals": 12})");
    CHECK(fails("kind"));                       // a model.json renamed, say
    write(R"({"kind": "controlnet", "type": "sd3",
              "components": {"controlnet": {"onnx": "controlnet.onnx"}}, "down_block_residuals": 12})");
    CHECK(fails("unsupported type"));
    write(R"({"kind": "controlnet", "type": "sd15", "down_block_residuals": 12})");
    CHECK(fails("cannot be used"));             // no components
    write(R"({"kind": "controlnet", "type": "sd15",
              "components": {"controlnet": {"onnx": "../other/controlnet.onnx"}}, "down_block_residuals": 12})");
    CHECK(fails("not a file name"));
    write(R"({"kind": "controlnet", "type": "sd15",
              "components": {"controlnet": {"onnx": "controlnet.onnx"}}, "down_block_residuals": 0})");
    CHECK(fails("out of range"));
}

// Installed ControlNets (ControlNetCatalog.hpp).
static void testControlNetCatalog(const fs::path& tmp) {
    CHECK(controlnet::displayName("control_v11p_sd15_canny") == "canny");
    CHECK(controlnet::displayName("control_v11f1p_sd15_depth") == "depth");
    CHECK(controlnet::displayName("control_v11p_sd15_canny_fp16") == "canny");
    CHECK(controlnet::displayName("control_sd15_openpose") == "openpose");
    CHECK(controlnet::displayName("my edges") == "my edges");
    CHECK(controlnet::displayName("control_v11p_sd15_") == "control_v11p_sd15_");

    const fs::path dir = tmp / "controlnets";
    CHECK(controlnet::scan(dir).empty());                   // no such directory
    const auto add = [&](const std::string& name, const std::string& json) {
        fs::create_directories(dir / name);
        if (!json.empty()) std::ofstream(dir / name / "controlnet.json") << json;
    };
    const std::string sd15 = R"({"kind": "controlnet", "type": "sd15",
        "components": {"controlnet": {"onnx": "controlnet.onnx"}}, "down_block_residuals": 12})";
    const std::string sdxl = R"({"kind": "controlnet", "type": "sdxl",
        "components": {"controlnet": {"onnx": "controlnet.onnx"}}, "down_block_residuals": 9})";
    add("control_v11p_sd15_depth", sd15);
    add("control_v11p_sd15_canny", sd15);
    add("control_sdxl_canny", sdxl);
    add("empty_folder", "");
    add("broken", "{ not json");
    std::ofstream(dir / "a_file.txt") << "x";

    const auto all = controlnet::scan(dir);
    CHECK(all.size() == 3);
    if (all.size() == 3) {
        CHECK(all[0].id == "control_sdxl_canny" && all[0].type == ModelType::SDXL);
        CHECK(all[1].id == "control_v11p_sd15_canny" && all[1].name == "canny");
        CHECK(all[1].dir == (dir / "control_v11p_sd15_canny").string());
        CHECK(all[2].id == "control_v11p_sd15_depth" && all[2].type == ModelType::SD15);
    }
    CHECK(controlnet::forModel(all, ModelType::SD15).size() == 2);
    CHECK(controlnet::forModel(all, ModelType::SDXL).size() == 1);

    // An import in progress and what a replaced ControlNet left are not listed.
    add("control_v11p_sd15_pose.staging", sd15);
    add("control_v11p_sd15_canny.old", sd15);
    CHECK(controlnet::scan(dir).size() == 3);
}

static void testModelConfig(const fs::path& tmp) {
    const fs::path dir = tmp / "model_cfg";
    fs::create_directories(dir);
    const auto write = [&](const std::string& body) { std::ofstream(dir / "model.json") << body; };
    const auto load  = [&] { return sd::loadModelConfig(dir.string()); };

    // Absent: legacy SD 1.5 defaults.
    {
        const sd::ModelConfig c = load();
        CHECK(c.type == ModelType::SD15 && c.image_w == 512 && c.vae_scaling_factor == 0.18215f);
        CHECK(c.vaeEncoderAvailable && c.loraCompatible && !c.hiresCapable);
    }
    write(R"({"type": "sdxl"})");
    {
        const sd::ModelConfig c = load();
        CHECK(c.type == ModelType::SDXL && c.image_w == 1024 && c.image_h == 1024);
        CHECK(c.vae_scaling_factor == 0.13025f);
    }
    write(R"({"type": "sd15", "vae_scaling_factor": 0.2,
              "capabilities": {"vae_encoder_available": false, "lora_compatible": false,
                               "hires_capable": true}})");
    {
        const sd::ModelConfig c = load();
        CHECK(c.type == ModelType::SD15 && c.vae_scaling_factor == 0.2f);
        CHECK(!c.vaeEncoderAvailable && !c.loraCompatible && c.hiresCapable);
        CHECK(!c.unetChecked);   // no verification block: not known to work
    }

    // The UNet counts as checked only when the import recorded a passed forward
    // pass. The old unconditional "verified": true proves nothing, and a malformed
    // block reads as "not checked" instead of making the model unloadable.
    write(R"({"type": "sd15", "verification": {"text_encoder": "ok", "unet": "ok"}})");
    CHECK(load().unetChecked);
    for (const char* unchecked : {
             R"({"type": "sd15", "capabilities": {"verified": true}})",
             R"({"type": "sd15", "verification": {"text_encoder": "ok", "unet": "skipped"}})",
             R"({"type": "sd15", "verification": {"unet": "warn"}})",
             R"({"type": "sd15", "verification": {"unet": "not_run"}})",
             R"({"type": "sd15", "verification": {"text_encoder": "ok"}})",
             R"({"type": "sd15", "verification": {"unet": true}})",
             R"({"type": "sd15", "verification": "ok"})"}) {
        write(unchecked);
        CHECK(!load().unetChecked);
    }

    // Present but unusable: an error naming the file, never a silent SD 1.5 guess.
    for (const char* bad : {R"({"type": "sdxl", )", "", "[]", R"({"type": 5})",
                            R"({"type": "flux"})", R"({"type": "sdxl", "vae_scaling_factor": "x"})",
                            R"({"type": "sdxl", "capabilities": {"hires_capable": "yes"}})"}) {
        write(bad);
        std::string msg;
        try { load(); } catch (const std::exception& e) { msg = e.what(); }
        CHECK(msg.find("model.json") != std::string::npos);
    }
}

// ── ONNX external-data index ──────────────────────────────────────────────────
// Minimal protobuf writer: just enough to build a ModelProto with external
// initializers (see the field table in OnnxParser.cpp).
static void pbVarint(std::string& out, uint64_t v) {
    while (v >= 0x80) { out.push_back(static_cast<char>((v & 0x7F) | 0x80)); v >>= 7; }
    out.push_back(static_cast<char>(v));
}
static void pbInt(std::string& out, int field, uint64_t v) {
    pbVarint(out, static_cast<uint64_t>(field) << 3);
    pbVarint(out, v);
}
static void pbBytes(std::string& out, int field, const std::string& body) {
    pbVarint(out, (static_cast<uint64_t>(field) << 3) | 2u);
    pbVarint(out, body.size());
    out += body;
}
static std::string pbTensor(const std::string& name, std::vector<int64_t> dims, int dtype,
                            bool external, bool packedDims = false,
                            const std::string& offset = "0", const std::string& length = "64") {
    std::string t;
    if (packedDims) {
        std::string packed;
        for (int64_t d : dims) pbVarint(packed, static_cast<uint64_t>(d));
        pbBytes(t, 1, packed);
    } else {
        for (int64_t d : dims) pbInt(t, 1, static_cast<uint64_t>(d));
    }
    pbInt(t, 2, static_cast<uint64_t>(dtype));
    pbBytes(t, 8, name);
    if (external) {
        for (const auto& [k, v] : std::vector<std::pair<std::string, std::string>>{
                 {"location", "unet.onnx.data"}, {"offset", offset}, {"length", length}}) {
            std::string kv;
            pbBytes(kv, 1, k);
            pbBytes(kv, 2, v);
            pbBytes(t, 13, kv);
        }
        pbInt(t, 14, 1);
    } else {
        pbBytes(t, 9, std::string(8, '\0'));   // raw_data, inline
    }
    return t;
}

// The UNet's declared text length is freed in the graph bytes (OnnxTextLength.hpp).
static void testOnnxTextLength() {
    // ValueInfoProto: name, type { tensor_type { elem_type, shape { dim... } } }.
    // A dim is {fixed value} or {name}.
    struct Dim { int64_t value; const char* name; };
    const auto valueInfo = [](const std::string& name, const std::vector<Dim>& dims) {
        std::string shape;
        for (const auto& d : dims) {
            std::string dim;
            if (d.name) pbBytes(dim, 2, d.name); else pbInt(dim, 1, static_cast<uint64_t>(d.value));
            pbBytes(shape, 1, dim);
        }
        std::string tensor; pbInt(tensor, 1, 10); pbBytes(tensor, 2, shape);
        std::string type;   pbBytes(type, 1, tensor);
        std::string vi;     pbBytes(vi, 1, name); pbBytes(vi, 2, type);
        return vi;
    };
    const auto model = [&](const std::vector<Dim>& textDims, bool valueInfos) {
        std::string graph;
        pbBytes(graph, 1, "node bytes, kept as they are");
        pbBytes(graph, 2, "main_graph");
        pbBytes(graph, 5, pbTensor("unet.conv_in.weight", {320, 4, 3, 3}, 10, true));
        pbBytes(graph, 11, valueInfo("latent", {{0, "batch"}, {4, nullptr}, {0, "height"}, {0, "width"}}));
        pbBytes(graph, 11, valueInfo("timestep", {{0, "batch"}}));
        pbBytes(graph, 11, valueInfo("encoder_hidden_states", textDims));
        pbBytes(graph, 12, valueInfo("latent_out", {{0, "batch"}, {4, nullptr}, {0, "height"}, {0, "width"}}));
        if (valueInfos) pbBytes(graph, 13, valueInfo("/attn2/Reshape_output_0", {{8, nullptr}, {77, nullptr}, {40, nullptr}}));
        std::string m;
        pbInt(m, 1, 8);
        pbBytes(m, 2, "domain_tests");
        pbBytes(m, 7, graph);
        std::string opset; pbInt(opset, 2, 18);
        pbBytes(m, 8, opset);
        return std::vector<char>(m.begin(), m.end());
    };

    // 77 → free; the shapes recorded at export time are left out; the rest is
    // byte for byte the same.
    const auto freed = sd::freeTextLength(model({{0, "batch"}, {77, nullptr}, {768, nullptr}}, true));
    CHECK(freed.has_value());
    if (freed)
        CHECK(*freed == model({{0, "batch"}, {0, "text_len"}, {768, nullptr}}, false));

    // Nothing to do: already free, no such input, not an ONNX file.
    CHECK(!sd::freeTextLength(model({{0, "batch"}, {0, "sequence"}, {768, nullptr}}, true)));
    CHECK(!sd::freeTextLength(model({{0, "batch"}, {77, nullptr}, {768, nullptr}}, true), "no_such_input"));
    CHECK(!sd::freeTextLength(model({{0, "batch"}}, true)));           // no second dimension
    CHECK(!sd::freeTextLength({}));
    const std::string junk = "this is not a protobuf message at all \xff\xff\xff\xff\xff";
    CHECK(!sd::freeTextLength(std::vector<char>(junk.begin(), junk.end())));
    // A file cut short is refused, not half rewritten.
    auto cut = model({{0, "batch"}, {77, nullptr}, {768, nullptr}}, true);
    cut.resize(cut.size() - 7);
    CHECK(!sd::freeTextLength(cut));
}

// The inputs for a ControlNet's corrections are added to the UNet's graph bytes
// (OnnxControlInputs.hpp).
static void testOnnxControlInputs() {
    CHECK(sd::controlDownInputName(11) == "down_block_residual_11");

    const auto node = [](const std::string& op, const std::string& name,
                         const std::vector<std::string>& in, const std::string& out) {
        std::string n;
        for (const auto& i : in) pbBytes(n, 1, i);
        pbBytes(n, 2, out);
        pbBytes(n, 3, name);
        pbBytes(n, 4, op);
        return n;
    };
    const auto input = [](const std::string& name, int elem, const std::vector<std::string>& dims) {
        std::string shape;
        for (const auto& d : dims) { std::string dim; pbBytes(dim, 2, d); pbBytes(shape, 1, dim); }
        std::string tensor; pbInt(tensor, 1, static_cast<uint64_t>(elem)); pbBytes(tensor, 2, shape);
        std::string type;   pbBytes(type, 1, tensor);
        std::string vi;     pbBytes(vi, 1, name); pbBytes(vi, 2, type);
        return vi;
    };
    const auto zero = [](const std::string& name, int elem) {
        std::string t;
        for (int i = 0; i < 4; ++i) pbInt(t, 1, 1);
        pbInt(t, 2, static_cast<uint64_t>(elem));
        pbBytes(t, 8, name);
        pbBytes(t, 9, std::string(elem == 10 ? 2 : 4, '\0'));
        return t;
    };
    const auto controlInput = [&](const std::string& name, int elem) {
        return input(name, elem, {name + "_batch", name + "_channels", name + "_height", name + "_width"});
    };
    const auto wrap = [](const std::string& graph) {
        std::string m;
        pbInt(m, 1, 8);
        pbBytes(m, 7, graph);
        std::string opset; pbInt(opset, 2, 18);
        pbBytes(m, 8, opset);
        return std::vector<char>(m.begin(), m.end());
    };

    // A UNet reduced to its shape: two skip connections (s0, s1), a middle
    // block (m), two Concat nodes of the up blocks. s1 also feeds the middle
    // block: only the copy the up block reads is corrected.
    struct Options { int elem = 10; bool control = false; bool valueInfo = true;
                     bool threeInputs = false; bool otherNames = false; bool already = false; };
    const auto model = [&](const Options& o) {
        const std::string up = o.otherNames ? "/model/up." : "/unet/up_blocks.";
        std::string g;
        pbBytes(g, 1, node("Conv", "/unet/conv_in/Conv", {"latent", "w"}, "s0"));
        pbBytes(g, 1, node("Conv", "/unet/down_blocks.0/Conv", {"s0", "w"}, "s1"));
        pbBytes(g, 1, node("Mul", "/unet/mid_block/Mul", {"s1", "s1"}, "m"));
        if (o.control) {
            pbBytes(g, 1, node("Add", "/controlnet/down_block_residual_1/Add", {"s1", "down_block_residual_1"}, "s1/controlled"));
            pbBytes(g, 1, node("Add", "/controlnet/mid_block_residual/Add", {"m", "mid_block_residual"}, "m/controlled"));
        }
        std::vector<std::string> first = {o.control ? "m/controlled" : "m", o.control ? "s1/controlled" : "s1"};
        if (o.threeInputs) first.push_back("s0");
        pbBytes(g, 1, node("Concat", up + "0/Concat", first, "u0"));
        // Not a skip connection: a Concat inside a layer of the block.
        pbBytes(g, 1, node("Concat", "/unet/up_blocks.0/attentions.0/Concat", {"u0", "u0"}, "a0"));
        if (o.control)
            pbBytes(g, 1, node("Add", "/controlnet/down_block_residual_0/Add", {"s0", "down_block_residual_0"}, "s0/controlled"));
        pbBytes(g, 1, node("Concat", up + "0/Concat_1", {"a0", o.control ? "s0/controlled" : "s0"}, "latent_out"));
        pbBytes(g, 2, "main_graph");
        pbBytes(g, 5, pbTensor("w", {4, 4, 3, 3}, o.elem, true));
        pbBytes(g, 11, input("latent", o.elem, {"batch", "c", "height", "width"}));
        if (o.already) pbBytes(g, 11, controlInput("mid_block_residual", o.elem));
        pbBytes(g, 12, input("latent_out", o.elem, {"batch", "c", "height", "width"}));
        if (o.valueInfo) pbBytes(g, 13, input("s0", o.elem, {"batch", "c", "height", "width"}));
        if (o.control)
            for (const std::string name : {"down_block_residual_0", "down_block_residual_1", "mid_block_residual"}) {
                pbBytes(g, 11, controlInput(name, o.elem));
                pbBytes(g, 5, zero(name, o.elem));
            }
        return wrap(g);
    };

    // fp16 and fp32: the inputs take the type of the latent; the recorded
    // shapes are left out; the rest is byte for byte the same.
    for (int elem : {10, 1}) {
        const auto edited = sd::addControlInputs(model({.elem = elem}));
        CHECK(edited.has_value());
        if (edited)
            CHECK(*edited == model({.elem = elem, .control = true, .valueInfo = false}));
    }

    // Nothing to do, or not the structure this knows.
    CHECK(!sd::addControlInputs(model({.already = true})));
    CHECK(!sd::addControlInputs(model({.otherNames = true})));
    CHECK(!sd::addControlInputs(model({.threeInputs = true})));
    CHECK(!sd::addControlInputs(model({.elem = 7})));                  // int64 latent
    CHECK(!sd::addControlInputs({}));
    const std::string junk = "this is not a protobuf message at all \xff\xff\xff\xff\xff";
    CHECK(!sd::addControlInputs(std::vector<char>(junk.begin(), junk.end())));
    auto cut = model({});
    cut.resize(cut.size() - 7);
    CHECK(!sd::addControlInputs(cut));
}

static void testOnnxParser(const fs::path& tmp) {
    const fs::path onnx = tmp / "unet.onnx";

    std::string graph;
    pbBytes(graph, 2, "main_graph");                                             // name
    pbBytes(graph, 5, pbTensor("down_blocks.0.attn1.to_q.weight", {320, 320}, 10, true));
    pbBytes(graph, 5, pbTensor("inline.bias", {4}, 1, false));                   // not external
    pbBytes(graph, 6, pbTensor("/mid_block/proj/weight", {8, 4, 1, 1}, 1, true, /*packed=*/true));
    // Two small tensors with real values in the data file (see below).
    pbBytes(graph, 5, pbTensor("conv.half.weight", {2, 1, 1, 2}, 10, true, false, "4", "8"));
    pbBytes(graph, 5, pbTensor("conv.float.weight", {3}, 1, true, false, "12", "12"));
    std::string model;
    pbInt(model, 1, 8);                    // ir_version
    pbBytes(model, 2, "domain_tests");     // producer_name
    pbBytes(model, 7, graph);

    const auto writeBytes = [&](const std::string& bytes) {
        std::ofstream f(onnx, std::ios::binary | std::ios::trunc);
        f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    };

    writeBytes(model);
    {
        const sd::OnnxModelBundle bundle = sd::resolveBundle(onnx);
        CHECK(!bundle.hasExternalData());
        const sd::OnnxExternalIndex idx = sd::parseExternalIndex(bundle);
        CHECK(idx.size() == 4);
        const auto q = idx.find("down_blocks_0_attn1_to_q_weight");
        CHECK(q != idx.end());
        if (q != idx.end()) {
            CHECK(q->second.onnxName == "down_blocks.0.attn1.to_q.weight");
            CHECK(q->second.shape == (std::vector<int64_t>{320, 320}) && q->second.dtype == 10);
        }
        const auto m = idx.find("_mid_block_proj_weight");
        CHECK(m != idx.end());
        if (m != idx.end())
            CHECK(m->second.shape == (std::vector<int64_t>{8, 4, 1, 1}) && m->second.dtype == 1);

        // The byte range of each tensor is kept, and its values can be read
        // back from the data file as float32 (float16 is upcast).
        const auto half = idx.find("conv_half_weight");
        const auto flt  = idx.find("conv_float_weight");
        CHECK(half != idx.end() && flt != idx.end());
        if (half != idx.end() && flt != idx.end()) {
            CHECK(half->second.location == "unet.onnx.data"
                  && half->second.offset == 4 && half->second.length == 8);
            const fs::path dataFile = tmp / "unet.onnx.data";
            {
                std::ofstream d(dataFile, std::ios::binary | std::ios::trunc);
                const uint16_t halves[4] = {0x3C00, 0xC000, 0x3800, 0x0000};   // 1, -2, 0.5, 0
                const float    floats[3] = {1.5f, -0.25f, 8.0f};
                d.write("pad!", 4);
                d.write(reinterpret_cast<const char*>(halves), sizeof halves);
                d.write(reinterpret_cast<const char*>(floats), sizeof floats);
            }
            std::vector<float> v;
            CHECK(sd::readExternalTensor(tmp, half->second, v)
                  && v == (std::vector<float>{1.0f, -2.0f, 0.5f, 0.0f}));
            CHECK(sd::readExternalTensor(tmp, flt->second, v)
                  && v == (std::vector<float>{1.5f, -0.25f, 8.0f}));

            // Refused, and the output left alone: a range past the end of the
            // file, a length that is not the shape's, a path out of the folder,
            // a missing file, an integer tensor.
            const std::vector<float> kept = v;
            sd::ExternalTensorMeta bad = flt->second;
            bad.offset = 16;
            CHECK(!sd::readExternalTensor(tmp, bad, v) && v == kept);
            bad = flt->second; bad.length = 8;
            CHECK(!sd::readExternalTensor(tmp, bad, v) && v == kept);
            bad = flt->second; bad.offset = -1;
            CHECK(!sd::readExternalTensor(tmp, bad, v) && v == kept);
            bad = flt->second; bad.location = "../unet.onnx.data";
            CHECK(!sd::readExternalTensor(tmp / "sub", bad, v) && v == kept);
            bad = flt->second; bad.location = "missing.data";
            CHECK(!sd::readExternalTensor(tmp, bad, v) && v == kept);
            bad = flt->second; bad.dtype = 7;
            CHECK(!sd::readExternalTensor(tmp, bad, v) && v == kept);
            fs::remove(dataFile);
        }
    }

    // Every strict prefix of the file is a truncated model: a clean exception,
    // never an out-of-bounds read (run under ASan to make that check sharp).
    sd::OnnxModelBundle bundle;
    bundle.onnxPath = onnx;
    size_t notThrown = 0;
    for (size_t n = 0; n < model.size(); ++n) {
        writeBytes(model.substr(0, n));
        if (!throws([&] { sd::parseExternalIndex(bundle); })) ++notThrown;
    }
    CHECK(notThrown == 0);

    // Corrupt length prefixes and garbage.
    for (const std::string& bytes : {std::string("\x3A\xFF\xFF\xFF\xFF\x0F", 6),   // graph len ≫ file
                                     std::string(64, '\xFF'),                       // endless varint
                                     std::string("not an onnx file at all")}) {
        writeBytes(bytes);
        CHECK(throws([&] { sd::parseExternalIndex(bundle); }));
    }

    CHECK(throws([&] { sd::resolveBundle(tmp / "missing.onnx"); }));
    { std::ofstream(onnx.string() + ".data") << "x"; }
    CHECK(sd::resolveBundle(onnx).hasExternalData());
}

// ── LoRA weight change (linear, convolution, three-part convolution) ──────────
static void testLoraMath() {
    const auto near = [](const std::vector<float>& a, const std::vector<float>& b) {
        if (a.size() != b.size()) return false;
        for (size_t i = 0; i < a.size(); ++i)
            if (std::abs(a[i] - b[i]) > 1e-5f) return false;
        return true;
    };

    // Linear: delta = scale * up @ down.
    {
        const sd::SafeTensor down{{2, 3}, {1, 2, 3, 4, 5, 6}};
        const sd::SafeTensor up{{2, 2}, {1, 0, 2, -1}};
        sd::LoraLayer layer;
        layer.down = &down;
        layer.up   = &up;
        const sd::LoraDeltaDims d = sd::loraDeltaDims(layer);
        CHECK(d.ok && d.rank == 2 && d.outFeat == 2 && d.inFeat == 3);
        CHECK(near(sd::computeLoraDelta(layer, 0.5f), {0.5f, 1, 1.5f, -1, -0.5f, 0}));
    }

    // Plain 3x3 convolution: the kernel is in down, [rank, in, kH, kW]; the
    // result is laid out as [out, in, kH, kW].
    {
        std::vector<float> dv(1 * 2 * 3 * 3);
        for (size_t i = 0; i < dv.size(); ++i) dv[i] = static_cast<float>(i);
        const sd::SafeTensor down{{1, 2, 3, 3}, dv};
        const sd::SafeTensor up{{2, 1, 1, 1}, {1, -2}};
        sd::LoraLayer layer;
        layer.down = &down;
        layer.up   = &up;
        const sd::LoraDeltaDims d = sd::loraDeltaDims(layer);
        CHECK(d.ok && d.rank == 1 && d.outFeat == 2 && d.inFeat == 18);
        const std::vector<float> delta = sd::computeLoraDelta(layer, 1.0f);
        CHECK(delta.size() == 36 && delta[5] == 5.0f && delta[18 + 5] == -10.0f);
    }

    // Three-part convolution, against the sum written out:
    //   delta[o,i,k] = scale * sum_a sum_b up[o,a] * mid[a,b,k] * down[b,i]
    // with different sizes on every axis, so a swapped index shows.
    {
        const int64_t out = 3, ra = 2, rb = 4, in = 5, kh = 3, kw = 2, k = kh * kw;
        const auto fill = [](size_t n, float seed) {
            std::vector<float> v(n);
            for (size_t i = 0; i < n; ++i)
                v[i] = std::sin(seed + 0.7f * static_cast<float>(i));
            return v;
        };
        const sd::SafeTensor down{{rb, in, 1, 1}, fill(static_cast<size_t>(rb * in), 1.0f)};
        const sd::SafeTensor mid{{ra, rb, kh, kw}, fill(static_cast<size_t>(ra * rb * k), 2.0f)};
        const sd::SafeTensor up{{out, ra, 1, 1}, fill(static_cast<size_t>(out * ra), 3.0f)};
        sd::LoraLayer layer;
        layer.down = &down;
        layer.mid  = &mid;
        layer.up   = &up;
        const sd::LoraDeltaDims d = sd::loraDeltaDims(layer);
        CHECK(d.ok && d.rank == rb && d.outFeat == out && d.inFeat == in * k);

        std::vector<float> expected(static_cast<size_t>(out * in * k), 0.0f);
        for (int64_t o = 0; o < out; ++o)
            for (int64_t i = 0; i < in; ++i)
                for (int64_t kk = 0; kk < k; ++kk) {
                    float sum = 0.0f;
                    for (int64_t a = 0; a < ra; ++a)
                        for (int64_t b = 0; b < rb; ++b)
                            sum += up.data[static_cast<size_t>(o * ra + a)]
                                 * mid.data[static_cast<size_t>((a * rb + b) * k + kk)]
                                 * down.data[static_cast<size_t>(b * in + i)];
                    expected[static_cast<size_t>((o * in + i) * k + kk)] = 0.25f * sum;
                }
        CHECK(near(sd::computeLoraDelta(layer, 0.25f), expected));

        // Shapes that do not fit are refused before any maths.
        sd::SafeTensor badMid = mid;
        badMid.shape = {ra, rb + 1, kh, kw};
        layer.mid = &badMid;
        CHECK(!sd::loraDeltaDims(layer).ok);
        badMid.shape = {ra, rb, kh};
        CHECK(!sd::loraDeltaDims(layer).ok);
        sd::SafeTensor shortMid = mid;
        shortMid.data.pop_back();
        layer.mid = &shortMid;
        CHECK(!sd::loraDeltaDims(layer).ok);
        layer.mid = &mid;
        sd::SafeTensor shortUp = up;
        shortUp.data.pop_back();
        layer.up = &shortUp;
        CHECK(!sd::loraDeltaDims(layer).ok);
    }

    // Untrusted shapes: empty, zero, or data that does not match.
    {
        const sd::SafeTensor empty{{}, {}};
        const sd::SafeTensor up{{2, 2}, {1, 0, 2, -1}};
        const sd::SafeTensor zero{{2, 0}, {}};
        const sd::SafeTensor wrong{{2, 3}, {1, 2, 3}};
        sd::LoraLayer layer;
        CHECK(!sd::loraDeltaDims(layer).ok);
        layer.up = &up;
        for (const sd::SafeTensor* down : {&empty, &zero, &wrong}) {
            layer.down = down;
            CHECK(!sd::loraDeltaDims(layer).ok);
        }
    }
}

// ── LoRA key matching ─────────────────────────────────────────────────────────
static void testLoraMatching() {
    // kohya keys → (down, up, alpha) triplets with the prefix stripped.
    sd::SafetensorsMap lora;
    lora["lora_unet_down_blocks_0_attn1_to_q.lora_down.weight"] = {{4, 320}, std::vector<float>(4 * 320)};
    lora["lora_unet_down_blocks_0_attn1_to_q.lora_up.weight"]   = {{320, 4}, std::vector<float>(320 * 4)};
    lora["lora_unet_down_blocks_0_attn1_to_q.alpha"]            = {{}, {2.0f}};
    lora["lora_te_text_model_encoder_layers_0_mlp_fc1.lora_down.weight"]  = {{4, 8}, std::vector<float>(32)};
    lora["lora_te2_text_model_encoder_layers_0_mlp_fc1.lora_up.weight"]   = {{8, 4}, std::vector<float>(32)};
    lora["lora_unet_orphan.alpha"]      = {{}, {}};          // empty alpha tensor: ignored value
    lora["some_other_format.weight"]    = {{1}, {1.0f}};     // unknown prefix: skipped
    // SDXL kohya naming of the first text encoder, and a UNet layer in the
    // original (LDM) block naming.
    lora["lora_te1_text_model_encoder_layers_3_mlp_fc2.lora_down.weight"] = {{4, 8}, std::vector<float>(32)};
    lora["lora_unet_input_blocks_4_1_transformer_blocks_0_attn1_to_q.lora_up.weight"] = {{8, 4}, std::vector<float>(32)};
    const sd::ParsedLora parsed = sd::parseLoraLayers(lora);
    CHECK(parsed.unet.count("some_other_format.weight") == 0);
    const auto q = parsed.unet.find("down_blocks_0_attn1_to_q");
    CHECK(q != parsed.unet.end());
    if (q != parsed.unet.end())
        CHECK(q->second.down && q->second.up && q->second.alpha == 2.0f
              && q->second.down->shape == (std::vector<int64_t>{4, 320}));
    // te and te2 strip to the same base name, so each component keeps its own
    // layers: a text encoder is never offered the other encoder's keys (nor the
    // UNet's), and those keys are not counted as misses for it.
    const std::string fc1 = "text_model_encoder_layers_0_mlp_fc1";
    CHECK(parsed.textEncoder.count(fc1) == 1 && parsed.textEncoder2.count(fc1) == 1);
    if (parsed.textEncoder.count(fc1) && parsed.textEncoder2.count(fc1)) {
        CHECK(parsed.textEncoder.at(fc1).down && !parsed.textEncoder.at(fc1).up);
        CHECK(parsed.textEncoder2.at(fc1).up && !parsed.textEncoder2.at(fc1).down);
    }
    CHECK(parsed.unet.count(fc1) == 0);
    // lora_te1_ is the first text encoder (it used to be dropped).
    CHECK(parsed.textEncoder.count("text_model_encoder_layers_3_mlp_fc2") == 1);
    CHECK(parsed.textEncoder.size() == 2 && parsed.textEncoder2.size() == 1);
    CHECK(&parsed.layersFor(sd::LoraComponent::TextEncoder)  == &parsed.textEncoder);
    CHECK(&parsed.layersFor(sd::LoraComponent::TextEncoder2) == &parsed.textEncoder2);
    CHECK(&parsed.layersFor(sd::LoraComponent::Unet)         == &parsed.unet);
    // The LDM-named UNet layer is stored under its diffusers name.
    CHECK(parsed.unet.count("down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_q") == 1);
    CHECK(parsed.unet.count("orphan") == 0);          // an empty alpha creates no layer

    // LDM / SGM block names -> diffusers block names (attention blocks only).
    const auto ldm = [](const char* s) { return sd::ldmUnetKeyToDiffusers(s); };
    CHECK(ldm("input_blocks_1_1_proj_in") == "down_blocks_0_attentions_0_proj_in");
    CHECK(ldm("input_blocks_2_1_transformer_blocks_0_attn2_to_k")
          == "down_blocks_0_attentions_1_transformer_blocks_0_attn2_to_k");
    CHECK(ldm("input_blocks_5_1_transformer_blocks_1_ff_net_0_proj")
          == "down_blocks_1_attentions_1_transformer_blocks_1_ff_net_0_proj");
    CHECK(ldm("input_blocks_8_1_transformer_blocks_9_attn1_to_out_0")
          == "down_blocks_2_attentions_1_transformer_blocks_9_attn1_to_out_0");
    CHECK(ldm("middle_block_1_transformer_blocks_0_ff_net_2")
          == "mid_block_attentions_0_transformer_blocks_0_ff_net_2");
    CHECK(ldm("output_blocks_0_1_proj_out") == "up_blocks_0_attentions_0_proj_out");
    CHECK(ldm("output_blocks_5_1_transformer_blocks_1_attn1_to_v")
          == "up_blocks_1_attentions_2_transformer_blocks_1_attn1_to_v");
    CHECK(ldm("output_blocks_11_1_transformer_blocks_0_attn1_to_q")
          == "up_blocks_3_attentions_2_transformer_blocks_0_attn1_to_q");
    // The layers a LoCon adds: resnet convolutions and projections, samplers.
    CHECK(ldm("input_blocks_1_0_in_layers_2")   == "down_blocks_0_resnets_0_conv1");
    CHECK(ldm("input_blocks_4_0_in_layers_2")   == "down_blocks_1_resnets_0_conv1");
    CHECK(ldm("input_blocks_5_0_out_layers_3")  == "down_blocks_1_resnets_1_conv2");
    CHECK(ldm("input_blocks_4_0_skip_connection") == "down_blocks_1_resnets_0_conv_shortcut");
    CHECK(ldm("input_blocks_11_0_emb_layers_1") == "down_blocks_3_resnets_1_time_emb_proj");
    CHECK(ldm("input_blocks_3_0_op")            == "down_blocks_0_downsamplers_0_conv");
    CHECK(ldm("input_blocks_9_0_op")            == "down_blocks_2_downsamplers_0_conv");
    CHECK(ldm("middle_block_0_in_layers_2")     == "mid_block_resnets_0_conv1");
    CHECK(ldm("middle_block_2_out_layers_3")    == "mid_block_resnets_1_conv2");
    CHECK(ldm("output_blocks_0_0_in_layers_2")  == "up_blocks_0_resnets_0_conv1");
    CHECK(ldm("output_blocks_7_0_skip_connection") == "up_blocks_2_resnets_1_conv_shortcut");
    CHECK(ldm("output_blocks_2_1_conv")         == "up_blocks_0_upsamplers_0_conv");   // no attention
    CHECK(ldm("output_blocks_5_2_conv")         == "up_blocks_1_upsamplers_0_conv");
    CHECK(ldm("input_blocks_0_0")               == "conv_in");
    CHECK(ldm("out_2")                          == "conv_out");
    // Left alone: diffusers names, layers a LoRA does not target (norms), a
    // sampler name in a slot that has none, and anything malformed.
    for (const char* same : {"down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_q",
                             "input_blocks_4_0_in_layers_0", "input_blocks_4_0_op",
                             "input_blocks_3_0_in_layers_2",
                             "input_blocks_3_1_proj_in", "input_blocks_0_1_proj_in",
                             "output_blocks_1_2_conv", "output_blocks_2_3_conv",
                             "middle_block_1_in_layers_2", "middle_block_1_norm",
                             "middle_block_3_in_layers_2",
                             "input_blocks_x_1_proj_in", "input_blocks_4_1", "input_blocks_", ""})
        CHECK(ldm(same) == same);

    // LoCon layers: the three-part convolution keeps its mid tensor, and the
    // adapter types that are not applied are counted by name, per component.
    {
        sd::SafetensorsMap locon;
        const std::string conv = "lora_unet_down_blocks_0_resnets_0_conv1";
        locon[conv + ".lora_down.weight"] = {{2, 3, 1, 1}, std::vector<float>(6)};
        locon[conv + ".lora_mid.weight"]  = {{2, 2, 3, 3}, std::vector<float>(36)};
        locon[conv + ".lora_up.weight"]   = {{4, 2, 1, 1}, std::vector<float>(8)};
        locon["lora_unet_input_blocks_3_0_op.lora_down.weight"] = {{2, 3, 3, 3}, std::vector<float>(54)};
        locon["lora_unet_a.hada_w1_a"] = {{1}, {0.f}};
        locon["lora_unet_a.hada_w1_b"] = {{1}, {0.f}};
        locon["lora_unet_b.hada_w1_a"] = {{1}, {0.f}};
        locon["lora_te_c.lokr_w1"]     = {{1}, {0.f}};
        locon["lora_te_d.lokr_w1_a"]   = {{1}, {0.f}};
        locon["lora_te_d.lokr_w2_a"]   = {{1}, {0.f}};
        const sd::ParsedLora p = sd::parseLoraLayers(locon);
        const auto c = p.unet.find("down_blocks_0_resnets_0_conv1");
        CHECK(c != p.unet.end() && c->second.down && c->second.mid && c->second.up);
        CHECK(p.unet.count("down_blocks_0_downsamplers_0_conv") == 1);
        CHECK(p.unet.size() == 2 && p.textEncoder.empty());
        CHECK(p.unsupportedFor(sd::LoraComponent::Unet) == (sd::ParsedLora::Unsupported{{"LoHa", 2}}));
        CHECK(p.unsupportedFor(sd::LoraComponent::TextEncoder) == (sd::ParsedLora::Unsupported{{"LoKr", 2}}));
        CHECK(p.unsupportedFor(sd::LoraComponent::TextEncoder2).empty());
    }

    // ONNX initializer names (already normalised: '.' and '/' → '_').
    sd::OnnxExternalIndex index;
    const auto add = [&](const std::string& norm, int64_t dim) {
        index[norm] = sd::ExternalTensorMeta{norm, {dim, dim}, 10, {}, 0, 0};
    };
    add("unet_down_blocks_0_attentions_0_transformer_blocks_0_attn1_to_q_weight", 1);
    add("unet_down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_q_weight", 2);
    add("unet_mid_block_attentions_0_proj_in_weight", 3);
    add("unet_mid_block_attentions_0_proj_in_bias", 4);
    add("unet_time_embedding_linear_1_bias", 5);
    add("a_shared_tail_weight", 6);
    add("b_shared_tail_weight", 7);
    add("weight", 8);
    const sd::OnnxExternalSuffixIndex suffix = sd::buildExternalSuffixIndex(index);

    const auto dimOf = [&](const std::string& base) -> int64_t {
        const sd::ExternalTensorMeta* m = sd::matchExternalLoraKey(suffix, base);
        return m ? m->shape[0] : 0;
    };
    // Full kohya-style name → the one tensor whose name ends with it.
    CHECK(dimOf("down_blocks_0_attentions_0_transformer_blocks_0_attn1_to_q") == 1);
    CHECK(dimOf("down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_q") == 2);
    // "_weight" is preferred over "_bias" when both exist…
    CHECK(dimOf("mid_block_attentions_0_proj_in") == 3);
    // …and "_bias" is the fallback when there is no weight.
    CHECK(dimOf("time_embedding_linear_1") == 5);
    // No such layer.
    CHECK(dimOf("up_blocks_3_attentions_2_proj_out") == 0);
    CHECK(dimOf("") == 0);
    // A suffix shared by several tensors still resolves to one of them, never null.
    const int64_t tie = dimOf("shared_tail");
    CHECK(tie == 6 || tie == 7);
    const int64_t amb = dimOf("transformer_blocks_0_attn1_to_q");
    CHECK(amb == 1 || amb == 2);
    // Suffixes must start on a '_' boundary: "ocks_0_…" is not a key.
    CHECK(suffix.count("ocks_0_attentions_0_transformer_blocks_0_attn1_to_q_weight") == 0);
    // Single-segment suffixes ("weight") are not indexed — too many false matches.
    CHECK(suffix.count("weight") == 0);
}

int main(int argc, char** argv) {
    const fs::path modelsDir = argc > 1 ? fs::path(argv[1]) : fs::path("models");
    const fs::path tmp = fs::temp_directory_path() / ("imggen_domain_tests_" + std::to_string(::time(nullptr)));
    fs::create_directories(tmp);

    try {
        testTokenizer(modelsDir);
        testPrompt();
        testPromptBlocks(modelsDir);
        testPromptChunks(modelsDir);
        testNoise();
        testScheduler();
        testSafetensors(tmp);
        testImportPlan(tmp);
        testImporterEndState(tmp);
        testWindowsQuoting();
#ifndef _WIN32
        testPythonEnvReady(tmp);
        testSubprocessCancel();
        testRunToCompletion(tmp);
        testImporterCancel(tmp);
#endif
        testRegistry(tmp);
        testRegistryOrder(tmp);
        testSafetensorsInspect(tmp);
        testLoraCatalog(tmp);
        testGallery(tmp);
        testImageMetadata(tmp);
        testThumbnailQueue();
        testDialogTask();
        testZenityCommand();
        testEnhancementApply();
        testLlmAnswer();
        testTextEditBuffer();
        testAppConfig(tmp);
        testUpscalePlan(tmp);
        testGpuMemory();
        testPresets(tmp);
        testControlImageSpec(tmp);
        testDetection(tmp);
        testDetailPlan();
        testOnnxTextLength();
        testOnnxControlInputs();
        testModelConfig(tmp);
        testControlNetInfo(tmp);
        testControlNetCatalog(tmp);
        testOnnxParser(tmp);
        testLoraMath();
        testLoraMatching();
        testInpaintMask();
        testMaskFill();
        testMaskCanvas();
        testRunStepCount();
        testImageSize();
        testLatentPreview();
        testSamplers();
        testTextReuse();
        testWeightLabel();
        testHeadlessArgs();
    } catch (const std::exception& e) {
        ++g_failed;
        std::cerr << "FAIL uncaught exception: " << e.what() << "\n";
    }

    std::error_code ec;
    fs::remove_all(tmp, ec);

    std::cout << (g_failed ? "FAILED" : "OK") << ": " << (g_checks - g_failed) << "/" << g_checks
              << " checks passed\n";
    return g_failed ? 1 : 0;
}
