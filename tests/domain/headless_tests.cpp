#include "TestSupport.hpp"

#include "headless/HeadlessArgs.hpp"
#include "sd/RecordParams.hpp"
#include "sheet/SheetLayout.hpp"

#include <filesystem>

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
        // A flag followed by several values (--headless-sheet --in a b c): all
        // of them up to the next flag, and those of a second --in after them.
        auto w = args({"app", "--headless-sheet", "--in", "a.png", "b.png", "--cell", "256", "--input", "c.png",
                       "--out", "s.png"});
        auto v = argvOf(w);
        const int n = static_cast<int>(v.size());
        CHECK(argValues(n, v.data(), {"--in", "--input"}) == std::vector<std::string>({"a.png", "b.png", "c.png"}));
        CHECK(argValues(n, v.data(), {"--out"}) == std::vector<std::string>({"s.png"}));
        CHECK(argValues(n, v.data(), {"--mask"}).empty());
        CHECK(argValues(n, v.data(), {"--headless-sheet"}).empty());
    }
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

    {
        // --headless-python-env takes one of the two states.
        CHECK(pythonEnvStateOf("light") == pyenv::State::Light && pythonEnvStateOf("cuda") == pyenv::State::Cuda);
        CHECK(throws([] { pythonEnvStateOf("gpu"); }));
        auto line = args({"image_generator", "--headless-python-env", "cuda"});
        auto v    = argvOf(line);
        CHECK(!throws([&] { requireKnownFlags(static_cast<int>(v.size()), v.data()); }));
        auto bare = args({"image_generator", "--headless-python-env"});
        auto b    = argvOf(bare);
        CHECK(throws([&] { argValue(static_cast<int>(b.size()), b.data(), "--headless-python-env"); }));
    }

    {
        // A flag no mode knows is refused and named; before, `--cfg 1` ran at
        // the default guidance (QA pass 23). Values are not looked at.
        auto ok = args({"image_generator", "--headless-generate", "--prompt", "a cat", "--guidance", "1",
                        "--seed", "-1", "--in", "a.png", "b.png"});
        auto v  = argvOf(ok);
        CHECK(!throws([&] { requireKnownFlags(static_cast<int>(v.size()), v.data()); }));
        CHECK(asksHeadless(static_cast<int>(v.size()), v.data()));

        auto bad = args({"image_generator", "--headless-generate", "--prompt", "a cat", "--cfg", "1"});
        auto w   = argvOf(bad);
        std::string what;
        try { requireKnownFlags(static_cast<int>(w.size()), w.data()); }
        catch (const std::invalid_argument& e) { what = e.what(); }
        CHECK(what == "unknown flag --cfg");

        // The flags of a training are known; the early stop it had for a day is not.
        auto train = args({"image_generator", "--headless-train", "--dataset", "d", "--model", "m", "--name", "n",
                           "--trigger", "t", "--preset", "outfit", "--lora-dir", "l", "--length", "10",
                           "--checkpoint", "c.safetensors", "--config", "other.json", "--replace", "--check-only"});
        auto tv    = argvOf(train);
        CHECK(!throws([&] { requireKnownFlags(static_cast<int>(tv.size()), tv.data()); }));
        // The list of the trainings and the removal of one.
        auto list = args({"image_generator", "--headless-train-list", "--dataset", "d", "--lora-dir", "l", "--config", "c.json"});
        auto lv   = argvOf(list);
        CHECK(!throws([&] { requireKnownFlags(static_cast<int>(lv.size()), lv.data()); }));
        auto del = args({"image_generator", "--headless-train-delete", "kael_2", "--keep-lora", "--lora-dir", "l"});
        auto dv  = argvOf(del);
        CHECK(!throws([&] { requireKnownFlags(static_cast<int>(dv.size()), dv.data()); }));
        auto two = args({"image_generator", "--headless-train-delete", "kael", "kael_2"});
        auto wv  = argvOf(two);
        CHECK(throws([&] { requireKnownFlags(static_cast<int>(wv.size()), wv.data()); }));
        auto cut = args({"image_generator", "--headless-train", "--max-steps", "10"});
        auto cv  = argvOf(cut);
        CHECK(throws([&] { requireKnownFlags(static_cast<int>(cv.size()), cv.data()); }));

        // A mode that does not exist, and a flag that is the start of another.
        auto mode = args({"image_generator", "--headless-generat"});
        auto m    = argvOf(mode);
        CHECK(asksHeadless(static_cast<int>(m.size()), m.data()));
        CHECK(throws([&] { requireKnownFlags(static_cast<int>(m.size()), m.data()); }));
        auto part = args({"image_generator", "--headless-generate", "--hires-mod", "latent"});
        auto q    = argvOf(part);
        CHECK(throws([&] { requireKnownFlags(static_cast<int>(q.size()), q.data()); }));

        // A word that is the value of no flag is refused and named; before, a
        // prompt without its quotes ran with its first word (QA pass 25).
        const auto refusal = [&](std::initializer_list<const char*> line) {
            auto words = args(std::vector<std::string>(line.begin(), line.end()));
            auto ptrs  = argvOf(words);
            try { requireKnownFlags(static_cast<int>(ptrs.size()), ptrs.data()); }
            catch (const std::invalid_argument& e) { return std::string(e.what()); }
            return std::string();
        };
        CHECK(refusal({"image_generator", "--headless-generate", "--prompt", "a", "stone", "house", "--seed", "1"})
              == "unexpected word \"stone\" after --prompt a: a value with spaces needs quotes");
        CHECK(refusal({"image_generator", "--headless-generate", "--hires", "latent"})
              == "unexpected word \"latent\" after --hires, which takes no value");
        CHECK(refusal({"image_generator", "cat.png", "--headless-info"})
              == "unexpected word \"cat.png\": it follows no flag");
        CHECK(refusal({"image_generator", "--headless-generate", "--region", "0,0,1,1:a", "0,0,1,1:b"}) != "");
        // What stays allowed: several files after --in, the file after
        // --headless-info or none, an empty value, a negative number, and a
        // flag without its value (argValue refuses that one when it is read).
        CHECK(refusal({"image_generator", "--headless-sheet", "--in", "a.png", "b.png", "c.png", "--out", "s.png"}) == "");
        CHECK(refusal({"image_generator", "--headless-info", "a.png", "--chain"}) == "");
        CHECK(refusal({"image_generator", "--headless-info", "--in", "a.png"}) == "");
        CHECK(refusal({"image_generator", "--headless-info", "a.png", "b.png"}) != "");
        CHECK(refusal({"image_generator", "--headless-generate", "--neg", "", "--seed", "-1"}) == "");
        CHECK(refusal({"image_generator", "--headless-generate", "--prompt", "--seed", "5"}) == "");

        // The window's own start is no headless run.
        auto gui = args({"image_generator", "--debug-frames"});
        auto g   = argvOf(gui);
        CHECK(!asksHeadless(static_cast<int>(g.size()), g.data()));
    }

    // A line of a --headless-sequence file.
    using Words = std::vector<std::string>;
    CHECK(splitLine("").empty());
    CHECK(splitLine("   \t ").empty());
    CHECK(splitLine("# a comment --seed 1").empty());
    CHECK(splitLine("  # indented comment").empty());
    CHECK(splitLine("--seed 1  --steps\t25\r") == Words({"--seed", "1", "--steps", "25"}));
    CHECK(splitLine("--prompt \"a cat, on a mat\" --neg 'blurry, low'")
          == Words({"--prompt", "a cat, on a mat", "--neg", "blurry, low"}));
    CHECK(splitLine("--neg \"\" --seed 2") == Words({"--neg", "", "--seed", "2"}));
    CHECK(splitLine("--prompt \"say \\\"hi\\\"\"") == Words({"--prompt", "say \"hi\""}));
    CHECK(splitLine("--prompt 'it\\s'") == Words({"--prompt", "it\\s"}));   // nothing escapes in single quotes
    CHECK(splitLine("--out a\\ b.png") == Words({"--out", "a b.png"}));
    // A backslash anywhere else stays: the paths of Windows.
    CHECK(splitLine(R"(--out C:\Users\me\out.png --model \\server\share\m)")
          == Words({"--out", R"(C:\Users\me\out.png)", "--model", R"(\\server\share\m)"}));
    CHECK(splitLine(R"(--out "C:\My Images\a.png" --lora 'D:\l o\x.safetensors')")
          == Words({"--out", R"(C:\My Images\a.png)", "--lora", R"(D:\l o\x.safetensors)"}));
    CHECK(splitLine(R"(--prompt it\'s --out C:\a\ b.png)") == Words({"--prompt", "it's", "--out", R"(C:\a b.png)"}));
    CHECK(splitLine("--model models/x\"y z\"w") == Words({"--model", "models/xy zw"}));
    CHECK(splitLine("--seed 1 # not a comment here") == Words({"--seed", "1", "#", "not", "a", "comment", "here"}));
    CHECK(throws([] { splitLine("--prompt \"open"); }));
    // The byte order mark a Windows tool puts at the start of a file (QA pass
    // 20, B1): not a part of the first word.
    CHECK(splitLine("\xEF\xBB\xBF--model m --seed 1") == Words({"--model", "m", "--seed", "1"}));
    CHECK(splitLine("\xEF\xBB\xBF# a comment").empty());
    CHECK(splitLine("\xEF\xBB\xBF").empty());
    CHECK(throws([] { splitLine("--prompt 'open"); }));

    // The regions of a command line: a bad one is said with the flag's name.
    {
        const auto message = [](const std::vector<region::Region>& regions) -> std::string {
            try { checkRegions(regions, 0.0f); } catch (const std::invalid_argument& e) { return e.what(); }
            return {};
        };
        const region::Region ok{0.0f, 0.0f, 0.5f, 1.0f, "a"};
        CHECK(message({ok}).empty() && message({}).empty());
        CHECK(message({ok, ok, ok, ok, ok}) == "--region: 5 regions given, 4 at most");
        const std::string inverted = message({region::Region{0.6f, 0.0f, 0.4f, 1.0f, "a"}});
        CHECK(inverted.starts_with("--region: region left 0.6 to 0.4"));
        CHECK(inverted.ends_with("of the image (left before right, top before bottom)"));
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

// Contact sheet: the grid, where each image goes, the names.
void testSheetLayout() {
    using namespace sheet;
    // As square as it can be, wider than tall when it cannot.
    const int expected[][3] = {{1, 1, 1}, {2, 2, 1}, {3, 2, 2}, {4, 2, 2}, {5, 3, 2}, {6, 3, 2},
                               {7, 3, 3}, {9, 3, 3}, {10, 4, 3}, {16, 4, 4}, {17, 5, 4}};
    for (const auto& e : expected) {
        const Layout l = layout(e[0], 512);
        CHECK(l.columns == e[1] && l.rows == e[2]);
    }
    const Layout l = layout(5, 512);
    CHECK(l.cell == 512 && l.gap == 16 && l.labelHeight == 32);
    CHECK(l.width == 16 + 3 * (512 + 16) && l.height == 16 + 2 * (512 + 32 + 16));
    // Row by row; the label is the strip under the image; nothing leaves the sheet.
    CHECK(imageBox(l, 0) == (Rect{16, 16, 512, 512}));
    CHECK(imageBox(l, 2) == (Rect{16 + 2 * 528, 16, 512, 512}));
    CHECK(imageBox(l, 3) == (Rect{16, 16 + 560, 512, 512}));
    CHECK(labelBox(l, 3) == (Rect{16, 16 + 560 + 512, 512, 32}));
    const Rect last = labelBox(l, 4);
    CHECK(last.x + last.w <= l.width && last.y + last.h <= l.height);
    // The cell's size is kept within its limits; a count under 1 is 1.
    CHECK(layout(4, 8).cell == kMinCell && layout(4, 100000).cell == kMaxCell);
    CHECK(layout(0, 512).columns == 1 && layout(-3, 512).rows == 1);
    CHECK(layout(4, 64).labelHeight == 18 && layout(4, 64).gap == 4);

    // An image in its square: whole, its ratio kept, centred, enlarged too.
    const Rect box{100, 200, 512, 512};
    CHECK(fit(box, 512, 512) == box);
    CHECK(fit(box, 1024, 512) == (Rect{100, 200 + 128, 512, 256}));
    CHECK(fit(box, 512, 1024) == (Rect{100 + 128, 200, 256, 512}));
    CHECK(fit(box, 64, 64) == box);
    CHECK(fit(box, 832, 1216).h == 512 && fit(box, 832, 1216).w == 350);
    CHECK(fit(box, 0, 512) == Rect{} && fit(box, 512, -1) == Rect{});
    CHECK(fit(box, 100000, 1).h == 1);

    CHECK(label("img_17_2.png", 42) == "img_17_2  seed 42");
    CHECK(label("photo.JPG", std::nullopt) == "photo");
    CHECK(batchSheetPath("out/img_17.png") == (std::filesystem::path("out") / "img_17_sheet.png").string());
    CHECK(batchSheetPath("golden.png") == "golden_sheet.png");
    CHECK(sheetFileName(123) == "sheet_123.png");
}
