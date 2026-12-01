// Headless regression tests for domain logic — no SFML window, no ONNX model.
// Run with:  ctest --test-dir build   (or ./build/domain_tests <models dir>)
#include "config/JsonFileIO.hpp"
#include "import/ImportedModelRegistry.hpp"
#include "managers/Logger.hpp"
#include "portraits/ClipTokenizer.hpp"
#include "portraits/sd/SdSafetensors.hpp"
#include "portraits/sd/SdScheduler.hpp"
#include "prompt/PromptCompiler.hpp"
#include "prompt/PromptMerge.hpp"
#include "prompt/PromptParser.hpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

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
    CHECK(PromptCompiler::compileNegative(p) == "blurry, (ugly:1.50)");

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

    // Unbalanced parentheses do not crash and keep the text.
    auto u = PromptParser::parse("(foo:1.2, bar)), ((");
    CHECK(u.subject.has_value());

    // A long weighted token is not truncated and keeps its closing paren.
    Prompt big;
    big.subject = Token{std::string(900, 'x'), 1.5f};
    const std::string compiled = PromptCompiler::compile(big, ModelType::SD15);
    CHECK(compiled.size() == 900 + std::string("(:1.50)").size());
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

// ── Imported-model registry ───────────────────────────────────────────────────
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
    }

    // Garbage / truncated registry: empty list, no throw.
    { std::ofstream(regPath) << R"({"models": [ {"id": "x", )"; }
    CHECK(!throws([&] { ImportedModelRegistry reg(regPath); CHECK(reg.list().empty()); }));
    { std::ofstream(regPath) << R"([1, 2, 3])"; }
    CHECK(!throws([&] { ImportedModelRegistry reg(regPath); CHECK(reg.list().empty()); }));
}

int main(int argc, char** argv) {
    const fs::path modelsDir = argc > 1 ? fs::path(argv[1]) : fs::path("models");
    const fs::path tmp = fs::temp_directory_path() / ("imggen_domain_tests_" + std::to_string(::time(nullptr)));
    fs::create_directories(tmp);

    try {
        testTokenizer(modelsDir);
        testPrompt();
        testScheduler();
        testSafetensors(tmp);
        testRegistry(tmp);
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
