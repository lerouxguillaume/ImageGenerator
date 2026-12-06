#include "TestSupport.hpp"

#include "headless/HeadlessArgs.hpp"
#include "sd/RecordParams.hpp"

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

// The command line of the headless modes: a flag with two names, the seed
// counted from an image's, the settings taken from an image's data.
void testHeadlessArgs() {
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
        sd::applyRecord(r, p);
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
        sd::applyRecord(r, p);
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
        sd::applyRecord(r, p);
        CHECK(p.hires.mode == UpscaleMode::Upscaler);
        CHECK(std::holds_alternative<controlnet::AsGiven>(p.control.image));
    }
    r.control.image = controlnet::CannyEdges{0, 0};   // edges, made before the thresholds were recorded
    {
        GenerationParams p;
        sd::applyRecord(r, p);
        CHECK((p.control.image == controlnet::ImageSpec{controlnet::CannyEdges{100, 200}}));   // the defaults
    }
}
