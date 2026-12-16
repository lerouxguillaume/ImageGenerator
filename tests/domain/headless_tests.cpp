#include "TestSupport.hpp"

#include "headless/CommandLine.hpp"
#include "headless/CommandSettings.hpp"
#include "headless/GenerateFlags.hpp"
#include "job/GenerationJobBuilder.hpp"
#include "job/ScreenRequest.hpp"
#include "platform/ExecutablePath.hpp"
#include "region/RegionBoxes.hpp"
#include "region/RegionPlan.hpp"
#include "prompt/PromptBoosters.hpp"
#include "prompt/PromptCompiler.hpp"
#include "prompt/PromptForRun.hpp"
#include "prompt/PromptParser.hpp"
#include "headless/HeadlessArgs.hpp"
#include "headless/ListOutput.hpp"
#include "presets/PresetManager.hpp"
#include "sd/core/RecordParams.hpp"
#include "sheet/SheetLayout.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>

#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

// The commands and the flags of each (headless/CommandLine.hpp): what a
// command line is refused for, and the help.
static void testCommandLine() {
    using namespace headless;
    // What is wrong with a command line, "" when nothing is: the command is
    // found, then its own arguments are checked, as maybeRunHeadless does.
    const auto refusal = [](std::initializer_list<const char*> line) {
        std::vector<std::string> words(line.begin(), line.end());
        std::vector<char*> argv;
        for (auto& w : words) argv.push_back(w.data());
        try {
            const Asked asked = findCommand(static_cast<int>(argv.size()), argv.data());
            std::vector<char*> own{argv[0]};
            own.insert(own.end(), argv.begin() + asked.first, argv.end());
            requireKnownFlags(*asked.command, static_cast<int>(own.size()), own.data());
        } catch (const headless::BadCommandLine& e) { return std::string(e.what()); }
        return std::string();
    };
    const auto commandOf = [](std::initializer_list<const char*> line) {
        std::vector<std::string> words(line.begin(), line.end());
        std::vector<char*> argv;
        for (auto& w : words) argv.push_back(w.data());
        return std::string(findCommand(static_cast<int>(argv.size()), argv.data()).command->name);
    };

    // The command is the first word, or the first two.
    CHECK(commandOf({"image_generator", "generate", "--prompt", "a cat"}) == "generate");
    CHECK(commandOf({"image_generator", "train", "list"}) == "train list");
    CHECK(commandOf({"image_generator", "train", "delete", "kael"}) == "train delete");
    CHECK(commandOf({"image_generator", "info", "a.png"}) == "info");
    // The name on a command's log lines: the one the window's same task has.
    CHECK(logTagOf("import") == "import");
    CHECK(logTagOf("train start") == "train");
    CHECK(logTagOf("enhance") == "llm");
    CHECK(logTagOf("generate") == "" && logTagOf("train list") == "" && logTagOf("sequence") == "");
    CHECK(refusal({"image_generator", "generat"}) == "unknown command generat");
    CHECK(refusal({"image_generator", "train"}) == "train is followed by one of: start, list, delete");
    CHECK(refusal({"image_generator", "train", "--dataset", "d"}) == "train is followed by one of: start, list, delete");
    // The commands were --headless-... flags: one of those says what changed.
    CHECK(refusal({"image_generator", "--headless-generate", "--prompt", "a"}).starts_with(
        "--headless-generate: a command is a word now"));
    CHECK(refusal({"image_generator", "--prompt", "a cat"}) == "unknown command --prompt");

    // A flag the command does not have is refused and named; before, `--cfg 1`
    // ran at the default guidance (QA pass 23). Values are not looked at.
    CHECK(refusal({"image_generator", "generate", "--prompt", "a cat", "--guidance", "1", "--seed", "-1"}) == "");
    CHECK(refusal({"image_generator", "generate", "--prompt", "a cat", "--cfg", "1"})
          == "unknown flag --cfg for generate");
    CHECK(refusal({"image_generator", "generate", "--hires-mod", "latent"}) != "");
    // A flag of another command is refused too: before the tables were per
    // command it was passed over without a word.
    CHECK(refusal({"image_generator", "generate", "--prompt", "a", "--hands"}) == "unknown flag --hands for generate");
    CHECK(refusal({"image_generator", "generate", "--in", "a.png"}) == "unknown flag --in for generate");
    CHECK(refusal({"image_generator", "upscale", "--in", "a.png", "--out", "b.png", "--seed", "1"})
          == "unknown flag --seed for upscale");
    CHECK(refusal({"image_generator", "detail", "--in", "a.png", "--out", "b.png", "--hands", "--seed", "1",
                   "--model", "m", "--max-regions", "2"}) == "");
    CHECK(refusal({"image_generator", "detail", "--in", "a.png", "--out", "b.png", "--width", "512"}) != "");
    CHECK(refusal({"image_generator", "sharpen", "--in", "a.png", "--out", "b.png", "--scale", "1.25", "--no-upscaler",
                   "--loras-dir", "l", "--no-config"}) == "");
    CHECK(refusal({"image_generator", "sharpen", "--in", "a.png", "--out", "b.png", "--seed", "1"}) != "");
    CHECK(refusal({"image_generator", "gpu-info"}) == "");
    CHECK(refusal({"image_generator", "gpu-info", "--json", "x"}) != "");
    // The names of before 2026-12-10 are gone, not kept as second names.
    CHECK(refusal({"image_generator", "upscale", "--input", "a.png", "--output", "b.png"}) != "");
    CHECK(refusal({"image_generator", "canny", "--in", "a.png", "--out", "b.png", "--low", "50"}) != "");
    CHECK(refusal({"image_generator", "canny", "--in", "a.png", "--out", "b.png", "--canny-low", "50"}) == "");
    CHECK(refusal({"image_generator", "generate", "--control-canny", "--canny-low", "50", "--canny-high", "150"}) == "");
    CHECK(refusal({"image_generator", "generate", "--model-dir", "models/x", "--debug-cancel-after-steps", "15",
                   "--debug-save-latent", "l.npy", "--then-upscale", "x4"}) == "");
    CHECK(refusal({"image_generator", "generate", "--cancel-after-steps", "15"}) != "");

    // A thing of a list by its name or by a path, the folder of a list with a
    // plural flag; the settings on the commands that read them and no other.
    CHECK(refusal({"image_generator", "generate", "--lora", "kael", "--loras-dir", "l", "--controlnet", "canny",
                   "--controlnets-dir", "c", "--detectors-dir", "d", "--upscalers-dir", "u", "--no-boosters",
                   "--config", "c.json"}) == "");
    CHECK(refusal({"image_generator", "generate", "--lora-file", "k.safetensors", "--controlnet-dir", "c/x",
                   "--no-config"}) == "");
    // list WHAT: its folders, its file, and no flag of a run.
    CHECK(commandOf({"image_generator", "list", "models"}) == "list");
    CHECK(refusal({"image_generator", "list", "loras", "--loras-dir", "l", "--json", "l.json", "--no-config"}) == "");
    CHECK(refusal({"image_generator", "list", "presets", "--presets", "p.json", "--config", "c.json"}) == "");
    CHECK(refusal({"image_generator", "list", "models", "--prompt", "x"}) != "");
    // delete: several images, or --undo; the output folder of the settings or its flag.
    CHECK(commandOf({"image_generator", "delete", "--in", "a.png"}) == "delete");
    CHECK(refusal({"image_generator", "delete", "--in", "a.png", "b.png", "--output-dir", "out", "--no-config"}) == "");
    CHECK(refusal({"image_generator", "delete", "--undo", "--config", "c.json"}) == "");
    CHECK(refusal({"image_generator", "delete", "a.png"}) != "");
    CHECK(refusal({"image_generator", "delete", "--in", "a.png", "--empty-trash"}) != "");
    for (const char* old : {"--lora-dir", "--detector-dir", "--upscaler-dir"})
        CHECK(refusal({"image_generator", "generate", old, "x"}) != "");
    CHECK(refusal({"image_generator", "upscale", "--upscalers-dir", "u", "--no-config"}) == "");
    CHECK(refusal({"image_generator", "detect", "--detectors-dir", "d", "--config", "c.json"}) == "");
    CHECK(refusal({"image_generator", "detail", "--lora", "kael", "--no-boosters", "--no-config"}) == "");
    CHECK(refusal({"image_generator", "sequence", "runs.txt", "--no-config"}) == "");
    for (const char* none : {"recolour", "sheet", "canny", "gpu-info"})
        CHECK(refusal({"image_generator", none, "--no-config"}) != "");

    // The flags of a training; the early stop it had for a day is not one.
    CHECK(refusal({"image_generator", "train", "start", "--dataset", "d", "--model", "m", "--name", "n",
                   "--trigger", "t", "--preset", "outfit", "--loras-dir", "l", "--length", "10", "--checkpoint",
                   "c.safetensors", "--config", "other.json", "--replace", "--check-only"}) == "");
    CHECK(refusal({"image_generator", "train", "start", "--max-steps", "10"}) != "");
    CHECK(refusal({"image_generator", "train", "list", "--dataset", "d", "--loras-dir", "l", "--config", "c.json"}) == "");
    CHECK(refusal({"image_generator", "train", "list", "--lora-dir", "l"}) != "");
    CHECK(refusal({"image_generator", "train", "list", "--name", "n"}) != "");
    CHECK(refusal({"image_generator", "train", "delete", "kael_2", "--keep-lora", "--loras-dir", "l", "--no-config"}) == "");
    CHECK(refusal({"image_generator", "train", "delete", "kael", "kael_2"}) != "");
    CHECK(refusal({"image_generator", "train", "delete", "--keep-lora"}) == "train delete needs NAME after it");
    CHECK(refusal({"image_generator", "train", "delete"}) == "train delete needs NAME after it");

    // The word that follows a command that has one.
    CHECK(refusal({"image_generator", "info", "a.png", "--chain"}) == "");
    CHECK(refusal({"image_generator", "info"}) == "info needs FILE after it");
    CHECK(refusal({"image_generator", "info", "a.png", "b.png"}) != "");
    CHECK(refusal({"image_generator", "info", "--in", "a.png"}) != "");
    CHECK(refusal({"image_generator", "python-env", "cuda"}) == "");
    CHECK(refusal({"image_generator", "python-env"}) == "python-env needs STATE after it");
    // import: the file, and where a ControlNet goes; nothing of generate.
    CHECK(refusal({"image_generator", "import", "m.safetensors", "--controlnets-dir", "cn", "--no-config"}) == "");
    CHECK(refusal({"image_generator", "import"}) == "import needs FILE after it");
    CHECK(refusal({"image_generator", "import", "m.safetensors", "--arch", "sdxl"}) != "");
    CHECK(refusal({"image_generator", "import", "m.safetensors", "--model", "x"}) != "");
    CHECK(refusal({"image_generator", "sequence", "runs.txt", "--repeat", "2", "--out-dir", "o"}) == "");
    // The window as a command: its two flags, and no other command's.
    CHECK(refusal({"image_generator", "window"}) == "");
    CHECK(refusal({"image_generator", "window", "--debug-shot", "w.png", "--debug-exit-after", "4000"}) == "");
    CHECK(refusal({"image_generator", "window", "--debug-seed", "42", "--debug-press", "create.generate@3000",
                   "--debug-type", "create.prompt=a cat@500", "--debug-type", "create.negative=blurry@900"}) == "");
    CHECK(refusal({"image_generator", "window", "--debug-components", "--debug-press", "components.primary@500"}) == "");
    CHECK(refusal({"image_generator", "window", "--prompt", "a cat"}) != "");
    {
        std::vector<std::string> words = {"image_generator", "info", "a.png", "--chain"};
        std::vector<char*> own = {words[0].data(), words[2].data(), words[3].data()};
        CHECK(std::string(operandOf(static_cast<int>(own.size()), own.data())) == "a.png");
    }

    // A word that is the value of no flag is refused and named; before, a
    // prompt without its quotes ran with its first word (QA pass 25).
    CHECK(refusal({"image_generator", "generate", "--prompt", "a", "stone", "house", "--seed", "1"})
          == "unexpected word \"stone\" after --prompt a: a value with spaces needs quotes");
    CHECK(refusal({"image_generator", "generate", "--hires", "latent"})
          == "unexpected word \"latent\" after --hires, which takes no value");
    CHECK(refusal({"image_generator", "upscale", "cat.png", "--out", "b.png"})
          == "unexpected word \"cat.png\": it follows no flag");
    CHECK(refusal({"image_generator", "generate", "--region", "0,0,1,1:a", "0,0,1,1:b"}) != "");
    // What stays allowed: several files after --in of a sheet, an empty
    // value, a negative number, and a flag without its value (argValue
    // refuses that one when it is read).
    CHECK(refusal({"image_generator", "sheet", "--in", "a.png", "b.png", "c.png", "--out", "s.png"}) == "");
    CHECK(refusal({"image_generator", "upscale", "--in", "a.png", "b.png", "--out", "s.png"}) != "");
    CHECK(refusal({"image_generator", "generate", "--neg", "", "--seed", "-1"}) == "");
    CHECK(refusal({"image_generator", "generate", "--prompt", "--seed", "5"}) == "");

    // A line of a sequence: the flags of generate, without those that make
    // sense for a run of its own only.
    {
        const auto lineRefusal = [](std::vector<std::string> words) {
            std::vector<char*> argv;
            for (auto& w : words) argv.push_back(w.data());
            try { requireKnownFlags(kSequenceLine, static_cast<int>(argv.size()), argv.data()); }
            catch (const headless::BadCommandLine& e) { return std::string(e.what()); }
            return std::string();
        };
        CHECK(lineRefusal({"image_generator", "--model-dir", "m", "--prompt", "a", "--out", "o.png", "--hires"}) == "");
        CHECK(lineRefusal({"image_generator", "--prompt", "a", "--then-upscale", "x4"})
              == "unknown flag --then-upscale for a line of a sequence");
        CHECK(lineRefusal({"image_generator", "--prompt", "a", "--debug-cancel-after-steps", "3"}) != "");
        CHECK(lineRefusal({"image_generator", "--prompt", "a", "--repeat", "3"}) != "");
        CHECK(lineRefusal({"image_generator", "--prompt", "a", "--no-config"}) != "");
    }

    // The tables themselves: no flag twice in a command, every flag with its
    // help, a value named for every flag that takes one and for no other,
    // a test-only flag named --debug-... and no other.
    for (const Command& c : kCommands) {
        std::vector<std::string_view> seen;
        CHECK(!c.summary.empty());
        for (const auto& group : c.groups)
            for (const Flag& f : group) {
                CHECK(std::find(seen.begin(), seen.end(), f.name) == seen.end());
                seen.push_back(f.name);
                CHECK(f.name.starts_with("--") && !f.help.empty());
                CHECK(f.value.empty() == (f.values == FlagValues::None));
                CHECK(f.debug == f.name.starts_with("--debug-"));
            }
    }

    // A path of the command line that is not absolute is counted from the
    // folder the command was typed in; a name, a number or a text is left as
    // it is, and so is a path that is absolute or empty.
    {
        const auto resolved = [](const Command& c, std::vector<std::string> words) {
            std::vector<char*> argv;
            for (auto& w : words) argv.push_back(w.data());
            return withAbsolutePaths(c, static_cast<int>(argv.size()), argv.data(), "/work/here");
        };
        const auto commandNamed = [](std::string_view name) -> const Command& {
            return *std::find_if(std::begin(kCommands), std::end(kCommands),
                                 [&](const Command& c) { return c.name == name; });
        };
        using Words = std::vector<std::string>;
        CHECK(resolved(commandNamed("generate"),
                       {"app", "--prompt", "out.png", "--out", "out.png", "--init", "../a.png", "--model", "m",
                        "--model-dir", "/abs/m", "--lora", "kael", "--lora-file", "l/k.safetensors", "--seed", "1",
                        "--hires", "--neg", ""})
              == Words({"app", "--prompt", "out.png", "--out", "/work/here/out.png", "--init", "/work/a.png",
                        "--model", "m", "--model-dir", "/abs/m", "--lora", "kael", "--lora-file",
                        "/work/here/l/k.safetensors", "--seed", "1", "--hires", "--neg", ""}));
        CHECK(resolved(commandNamed("sheet"), {"app", "--in", "a.png", "/x/b.png", "c.png", "--out", "s.png"})
              == Words({"app", "--in", "/work/here/a.png", "/x/b.png", "/work/here/c.png", "--out", "/work/here/s.png"}));
        // The word after the command: a file for info and sequence, a name for train delete.
        CHECK(resolved(commandNamed("info"), {"app", "a.png", "--chain"}) == Words({"app", "/work/here/a.png", "--chain"}));
        CHECK(resolved(commandNamed("train delete"), {"app", "kael", "--loras-dir", "l", "--config", "c.json"})
              == Words({"app", "kael", "--loras-dir", "/work/here/l", "--config", "/work/here/c.json"}));
        CHECK(resolved(commandNamed("python-env"), {"app", "cuda"}) == Words({"app", "cuda"}));
        CHECK(resolved(commandNamed("import"), {"app", "m.safetensors", "--controlnets-dir", "cn"})
              == Words({"app", "/work/here/m.safetensors", "--controlnets-dir", "/work/here/cn"}));
        CHECK(resolved(kSequenceLine, {"app", "--out", "o.png", "--control-image", "e.png", "--controlnet", "canny"})
              == Words({"app", "--out", "/work/here/o.png", "--control-image", "/work/here/e.png", "--controlnet", "canny"}));
        // The tables name a value that is a path FILE, DIR, FILE... or PREFIX,
        // and nothing else that way: a flag whose name says file or folder is one.
        CHECK(isPathValue("FILE") && isPathValue("DIR") && isPathValue("FILE...") && isPathValue("PREFIX"));
        CHECK(!isPathValue("NAME") && !isPathValue("ID") && !isPathValue("N") && !isPathValue("TEXT") && !isPathValue(""));
        for (const Command& c : kCommands)
            for (const auto& group : c.groups)
                for (const Flag& f : group) {
                    const bool namedAsPath = f.name.ends_with("-dir") || f.name.ends_with("-file")
                                          || f.name == "--in" || f.name == "--out" || f.name == "--config";
                    if (namedAsPath) CHECK(isPathValue(f.value));
                }
    }

    // A number that is not one is refused and the flag named; before, `--steps
    // abc` ran with 0 steps. So is a hires mode that does not exist (it was
    // read as pixel).
    CHECK(intOf("--steps", "12") == 12 && intOf("--seed", "-3") == -3 && intOf("--steps", "1", 1) == 1);
    for (const char* bad : {"abc", "", "12px", "1.5", " 3", "99999999999"})
        CHECK(throws([bad] { intOf("--steps", bad); }));
    CHECK(throws([] { intOf("--steps", "0", 1); }));
    {
        std::string what;
        try { intOf("--steps", "abc", 1); } catch (const headless::BadCommandLine& e) { what = e.what(); }
        CHECK(what == "--steps: a whole number from 1, not abc");
        try { floatOf("--guidance", "high"); } catch (const headless::BadCommandLine& e) { what = e.what(); }
        CHECK(what == "--guidance: a number, not high");
    }
    CHECK(floatOf("--guidance", "7.5") == 7.5f && floatOf("--strength", "1") == 1.0f && floatOf("--x", "-0.25") == -0.25f);
    for (const char* bad : {"", "abc", "0.5x", " 1", "nan", "inf", "1,5"})
        CHECK(throws([bad] { floatOf("--guidance", bad); }));
    CHECK(hiresModeOf("pixel") == UpscaleMode::Pixel && hiresModeOf("latent") == UpscaleMode::Latent
          && hiresModeOf("upscaler") == UpscaleMode::Upscaler);
    CHECK(throws([] { hiresModeOf("Latent"); }) && throws([] { hiresModeOf(""); }));

    // The help: asked with `help`, --help or -h; of all the commands, of one,
    // or of those that start with a word. A --debug-... flag is left out.
    const auto help = [](std::initializer_list<const char*> line) {
        std::vector<std::string> words(line.begin(), line.end());
        std::vector<char*> argv;
        for (auto& w : words) argv.push_back(w.data());
        return helpAsked(static_cast<int>(argv.size()), argv.data());
    };
    CHECK(!help({"image_generator"}));
    CHECK(!help({"image_generator", "generate", "--prompt", "a"}));
    const std::string all = help({"image_generator", "help"}).value_or("");
    CHECK(all == overview() && help({"image_generator", "--help"}) == all && help({"image_generator", "-h"}) == all);
    for (const Command& c : kCommands) CHECK(all.find("  " + std::string(c.name)) != std::string::npos);
    CHECK(all.find("For testing:\n  sequence FILE") != std::string::npos);
    const std::string gen = help({"image_generator", "help", "generate"}).value_or("");
    CHECK(gen.starts_with("image_generator generate [flags]\n"));
    CHECK(gen.find("  --seed N ") != std::string::npos && gen.find("  --hires ") != std::string::npos);
    CHECK(gen.find("--debug-") == std::string::npos);
    CHECK(help({"image_generator", "generate", "--help"}) == gen);
    {
        const std::string imp = help({"image_generator", "help", "import"}).value_or("");
        CHECK(imp.find("import FILE") != std::string::npos && imp.find("--controlnets-dir DIR") != std::string::npos);
        CHECK(all.find("import FILE") != std::string::npos);
    }
    CHECK(help({"image_generator", "generate", "--prompt", "a cat", "-h"}) == gen);
    const std::string del = help({"image_generator", "help", "train", "delete"}).value_or("");
    CHECK(del.starts_with("image_generator train delete NAME [flags]\n") && del.find("--keep-lora") != std::string::npos);
    CHECK(help({"image_generator", "train", "delete", "--help"}) == del);
    const std::string train = help({"image_generator", "help", "train"}).value_or("");
    CHECK(train.find("train start") != std::string::npos && train.find(del) != std::string::npos);
    CHECK(help({"image_generator", "train", "--help"}) == train);
    CHECK(help({"image_generator", "info", "a.png", "--help"}) == help({"image_generator", "help", "info"}));
    CHECK(help({"image_generator", "help", "gpu-info"}).value_or("").starts_with("image_generator gpu-info\n"));
    CHECK(throws([&] { help({"image_generator", "help", "generat"}); }));
    CHECK(throws([&] { help({"image_generator", "help", "train", "remove"}); }));
}

// What a command takes from the settings and how it names a thing of a list
// (headless/CommandSettings.hpp).
static void testCommandSettings() {
    using namespace headless;
    namespace fs = std::filesystem;
    const auto run = [](std::vector<std::string> words, auto&& f) {
        std::vector<char*> argv;
        for (auto& w : words) argv.push_back(w.data());
        return f(static_cast<int>(argv.size()), argv.data());
    };
    const auto refused = [&](std::vector<std::string> words) {
        try { run(std::move(words), [](int n, char** v) { return readSettings(n, v); }); }
        catch (const headless::BadCommandLine& e) { return std::string(e.what()); }
        return std::string();
    };
    const fs::path dir = fs::temp_directory_path() / "ig_command_settings_test";
    fs::remove_all(dir);
    fs::create_directories(dir / "loras");
    fs::create_directories(dir / "controlnets");
    const auto put = [](const fs::path& file, const std::string& text) { std::ofstream(file, std::ios::binary) << text; };

    // --no-config: the built-in values, no file. --config: that file, which
    // has to be there and to be a JSON object. Both: refused.
    {
        const Settings none = run({"app", "--no-config"}, [](int n, char** v) { return readSettings(n, v); });
        CHECK(none.file.empty() && !none.read && none.config.upscalerDir == AppConfig{}.upscalerDir);
        CHECK(settingsLine(none) == "Settings: none (--no-config), the built-in values");

        put(dir / "c.json", R"({"loraBaseDir": "my_loras", "defaultNumSteps": 31, "defaultGuidanceScale": 5.5,
                               "upscalerId": "x2", "modelConfigs": {"m1": {"numSteps": 12,
                               "qualityBoosters": ["masterpiece", "best quality"]}}})");
        const Settings named = run({"app", "--config", (dir / "c.json").string()},
                                   [](int n, char** v) { return readSettings(n, v); });
        CHECK(named.read && named.config.loraBaseDir == "my_loras" && named.config.upscalerId == "x2");
        CHECK(settingsLine(named) == "Settings: " + (dir / "c.json").string());
        // The steps and the CFG scale a model starts from: its own, else the global ones.
        CHECK(named.config.stepsFor("m1") == 12 && named.config.stepsFor("other") == 31);
        CHECK(named.config.guidanceFor("m1") == 5.5f && named.config.guidanceFor("other") == 5.5f);
        CHECK(named.config.modelDefaults("other") == nullptr);
        CHECK(AppConfig{}.stepsFor("m1") == AppConfig{}.defaultNumSteps);

        // The folder of a list: the flag, else the settings'; absolute either way.
        const fs::path fromSettings = run({"app"}, [&](int n, char** v) {
            return folderOf(n, v, "--loras-dir", named.config.loraBaseDir); });
        CHECK(fromSettings.is_absolute() && fromSettings.filename() == "my_loras");
        const fs::path fromFlag = run({"app", "--loras-dir", (dir / "loras").string()}, [&](int n, char** v) {
            return folderOf(n, v, "--loras-dir", named.config.loraBaseDir); });
        CHECK(fromFlag == dir / "loras");

        CHECK(refused({"app", "--config", (dir / "c.json").string(), "--no-config"}) != "");
        CHECK(refused({"app", "--config", (dir / "missing.json").string()}).starts_with("--config: no such file"));
        put(dir / "bad.json", "[1, 2]");
        CHECK(refused({"app", "--config", (dir / "bad.json").string()}).starts_with("the settings cannot be read"));
        CHECK(refused({"app", "--config", (dir / "c.json").string(), "--config", "x"}) != "");
    }

    // One thing, two flags: at most one of them.
    CHECK(throws([&] { run({"app", "--lora", "a", "--lora-file", "b"},
                           [](int n, char** v) { requireOneOf(n, v, "--lora", "--lora-file"); return 0; }); }));
    CHECK(throws([&] { run({"app", "--lora", "a", "--lora", "b"},
                           [](int n, char** v) { requireOneOf(n, v, "--lora", "--lora-file"); return 0; }); }));
    CHECK(!throws([&] { run({"app", "--lora-file", "b"},
                            [](int n, char** v) { requireOneOf(n, v, "--lora", "--lora-file"); return 0; }); }));

    // A LoRA by its name: a file of the folder, with or without its extension;
    // a wrong name is refused with the names there are.
    // Stand-ins with a header that reads: a file that is no safetensors is not a LoRA of the folder.
    writeSafetensors(dir / "loras" / "kael.safetensors", R"({"some.tensor":{"dtype":"F16","shape":[1],"data_offsets":[0,2]}})", "xx");
    writeSafetensors(dir / "loras" / "mira.safetensors", R"({"some.tensor":{"dtype":"F16","shape":[1],"data_offsets":[0,2]}})", "xx");
    CHECK(fs::path(loraNamed(dir / "loras", "kael")).filename() == "kael.safetensors");
    CHECK(fs::path(loraNamed(dir / "loras", "mira.safetensors")).filename() == "mira.safetensors");
    {
        std::string what;
        try { loraNamed(dir / "loras", "loras/kael.safetensors"); }
        catch (const headless::BadCommandLine& e) { what = e.what(); }
        CHECK(what.find("(there: kael, mira)") != std::string::npos && what.find("--lora-file") != std::string::npos);
        CHECK(throws([&] { loraNamed(dir / "none", "kael"); }));
    }
    // A ControlNet by its name: nothing in an empty folder, and the refusal says so.
    {
        std::string what;
        try { controlnetNamed(dir / "controlnets", "canny"); }
        catch (const headless::BadCommandLine& e) { what = e.what(); }
        CHECK(what.find("(there: none)") != std::string::npos && what.find("--controlnet-dir") != std::string::npos);
    }

    // The boosters a prompt does not have yet, in their order.
    using List = std::vector<std::string>;
    CHECK(boostersToAdd(PromptParser::parse("a cat, best quality"), {"masterpiece", "best quality"}) == List({"masterpiece"}));
    CHECK(boostersToAdd(PromptParser::parse("a cat"), {"masterpiece", "best quality"}) == List({"masterpiece", "best quality"}));
    CHECK(boostersToAdd(PromptParser::parse("a cat"), {}).empty());

    fs::remove_all(dir);
}

// The command line: the readers of its values, the seed counted from an
// image's, the settings taken from an image's data.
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
    {
        // A flag followed by several values (sheet --in a b c): all of them
        // up to the next flag, and those of a second --in after them.
        auto w = args({"app", "--in", "a.png", "b.png", "--cell-size", "256", "--in", "c.png", "--out", "s.png"});
        auto v = argvOf(w);
        const int n = static_cast<int>(v.size());
        CHECK(argValues(n, v.data(), {"--in"}) == std::vector<std::string>({"a.png", "b.png", "c.png"}));
        CHECK(argValues(n, v.data(), {"--out"}) == std::vector<std::string>({"s.png"}));
        CHECK(argValues(n, v.data(), {"--mask"}).empty());
        CHECK(argValues(n, v.data(), {"--cell-size"}) == std::vector<std::string>({"256"}));
    }
    {
        // A flag that makes no sense twice: the second one used to be dropped.
        auto w = args({"app", "--lora", "a.safetensors", "--seed", "1", "--lora", "b.safetensors"});
        auto v = argvOf(w);
        const int n = static_cast<int>(v.size());
        CHECK(argCount(n, v.data(), "--lora") == 2 && argCount(n, v.data(), "--seed") == 1);
        CHECK(argCount(n, v.data(), "--mask") == 0);
        CHECK(throws([&] { requireAtMostOnce(n, v.data(), "--lora", "one LoRA"); }));
        CHECK(!throws([&] { requireAtMostOnce(n, v.data(), "--seed", "one seed"); }));
        CHECK(!throws([&] { requireAtMostOnce(n, v.data(), "--mask", "one mask"); }));
        try { requireAtMostOnce(n, v.data(), "--lora", "a run takes one LoRA"); }
        catch (const headless::BadCommandLine& e) {
            CHECK(std::string(e.what()) == "--lora is given 2 times: a run takes one LoRA");
        }
    }
    {
        auto w = args({"app", "--in", "a.png", "--out", "b.png", "--hires"});
        auto v = argvOf(w);
        const int n = static_cast<int>(v.size());
        CHECK(std::string(argValue(n, v.data(), "--in", "")) == "a.png");
        CHECK(std::string(argValue(n, v.data(), "--out", "")) == "b.png");
        CHECK(argValue(n, v.data(), "--mask") == nullptr);
        CHECK(std::string(argValue(n, v.data(), "--mask", "none")) == "none");
        CHECK(hasFlag(n, v.data(), "--hires") && !hasFlag(n, v.data(), "--no-hires"));
    }
    {
        auto w = args({"app", "--out", "--seed", "5"});               // no value
        auto v = argvOf(w);
        const int n = static_cast<int>(v.size());
        CHECK(throws([&] { argValue(n, v.data(), "--out"); }));
        CHECK(std::string(argValue(n, v.data(), "--seed")) == "5");
    }

    // python-env takes one of the two states.
    CHECK(pythonEnvStateOf("light") == pyenv::State::Light && pythonEnvStateOf("cuda") == pyenv::State::Cuda);
    CHECK(throws([] { pythonEnvStateOf("gpu"); }));

    testCommandLine();
    testCommandSettings();

    // A line of a sequence file.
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
            try { checkRegions(regions, 0.0f); } catch (const headless::BadCommandLine& e) { return e.what(); }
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

    // The golden harness's prompts and negatives (scripts/golden/golden_harness.sh,
    // run with --no-config: no boosters) come out of the window's compile as they
    // were typed: generate compiling them that way (R11 step 2) gives the text
    // encoders the same strings, and the goldens stay valid.
    for (const std::string& typed : std::vector<std::string>{"a photorealistic portrait of a red fox in a forest",
                                                             "a serene mountain lake at sunrise, mist",
                                                             "a still life of fruit on a wooden table",
                                                             "a photorealistic portrait of a red fox, autumn palette"}) {
        for (const std::string& neg : std::vector<std::string>{"blurry, lowres, deformed", ""}) {
            const Prompt p = PromptParser::parse(typed, neg);
            CHECK(prompt::compileForRun(p, {}, nullptr, ModelType::SD15) == typed);
            CHECK(PromptCompiler::compileNegative(p) == neg);
        }
    }

    // The prompts a command gives the text encoders (headless::commandPrompts).
    {
        using headless::commandPrompts;
        const std::vector<std::string> boosters{"masterpiece", "best quality"};
        // --prompt compiled as the window does: the boosters it lacks added at
        // its end, one it has not doubled; empty parts dropped, weights kept.
        auto c = commandPrompts("a knight,, (castle:1.234), masterpiece,", "blurry,(lowres:1.2)", boosters,
                                ModelType::SD15, nullptr);
        CHECK(c.positive == "a knight, (castle:1.23), masterpiece, best quality");
        CHECK(c.negative == "blurry, (lowres:1.2)");
        CHECK((c.added == std::vector<std::string>{"best quality"}));
        // --no-boosters: none.
        c = commandPrompts("a knight", nullptr, {}, ModelType::SDXL, nullptr);
        CHECK(c.positive == "a knight" && c.negative.empty() && c.added.empty());
        // An image's own strings, kept as they are, for what is not given again.
        gallery::GenerationRecord image;
        image.compiledPrompt   = "a fox,  (forest:1.300)";
        image.compiledNegative = "lowres,,";
        c = commandPrompts(nullptr, nullptr, boosters, ModelType::SD15, &image);
        CHECK(c.positive == image.compiledPrompt && c.negative == image.compiledNegative && c.added.empty());
        c = commandPrompts(nullptr, "deformed", boosters, ModelType::SD15, &image);
        CHECK(c.positive == image.compiledPrompt && c.negative == "deformed");
        c = commandPrompts("a cat", nullptr, boosters, ModelType::SD15, &image);
        CHECK(c.positive == "a cat, masterpiece, best quality" && c.negative == image.compiledNegative);
        // Nothing given and no image: empty.
        c = commandPrompts(nullptr, nullptr, boosters, ModelType::SD15, nullptr);
        CHECK(c.positive.empty() && c.negative.empty());
    }
}

// Contact sheet: the grid, where each image goes, the names.
// ── The `list` command's output ───────────────────────────────────────────────
void testListOutput(const fs::path& tmp) {
    using namespace headless;
    using listing::Json;

    CHECK(listing::listNames() == "models, loras, controlnets, upscalers, detectors, presets");

    // Models: the id first; a family this version does not run is listed and
    // said not to run.
    {
        ImportedModel a;
        a.id = "anything_v5"; a.name = "Anything v5"; a.arch = "sd15"; a.onnxPath = "models/imported/anything_v5";
        a.capabilities = {true, true, true, false};
        ImportedModel b;
        b.id = "klein"; b.arch = "flux2"; b.capabilities = {false, false, false, false};
        const Json doc = listing::models({a, b});
        CHECK(doc.at("items").size() == 2);
        const Json& first = doc.at("items")[0];
        CHECK(first.begin().key() == "id" && first.at("id") == "anything_v5" && first.at("name") == "Anything v5");
        CHECK(first.at("family") == "sd15" && first.at("runs") == true && first.at("inputImage") == true
              && first.at("loras") == true && first.at("anySize") == true && first.at("pixelHires") == false);
        CHECK(doc.at("items")[1].at("name") == "klein" && doc.at("items")[1].at("runs") == false);
        const std::string text = listing::lines(doc, listing::kJsonOnly);
        CHECK(text == "  anything_v5  name: Anything v5; family: sd15; runs: yes; inputImage: yes; loras: yes; "
                      "anySize: yes; pixelHires: no\n"
                      "  klein  name: klein; family: flux2; runs: no; inputImage: no; loras: no; anySize: no; "
                      "pixelHires: no\n");
        CHECK(listing::lines(doc).find("folder: models/imported/anything_v5") != std::string::npos);
        CHECK(listing::models({}).at("items").empty() && listing::lines(listing::models({})).empty());
    }

    // LoRAs: the name --lora takes, the words, the files left out.
    {
        lora_catalog::Catalog catalog;
        lora_catalog::Words   words;
        words.exact = true;
        words.words = {{"mira", 0}, {"red coat", 0}};
        catalog.loras   = {{"loras/mira_v2.safetensors", lora_catalog::Family::Sdxl, words},
                           {"loras/style.safetensors", lora_catalog::Family::Unknown, {}}};
        catalog.skipped = {{"model.safetensors", "a checkpoint, not a LoRA"}};
        const Json doc = listing::loras(catalog);
        CHECK(doc.at("items")[0].at("name") == "mira_v2" && doc.at("items")[0].at("family") == "sdxl");
        CHECK(doc.at("items")[0].at("words") == Json({"mira", "red coat"}) && doc.at("items")[0].at("wordsExact") == true);
        CHECK(doc.at("items")[1].at("family") == "unknown" && doc.at("items")[1].at("words").empty());
        CHECK(doc.at("notListed")[0].at("name") == "model.safetensors");
        CHECK(listing::lines(doc, listing::kJsonOnly)
              == "  mira_v2  family: sdxl; words: mira, red coat; wordsExact: yes\n"
                 "  style  family: unknown; wordsExact: no\n"
                 "  not listed: model.safetensors (a checkpoint, not a LoRA)\n");
        CHECK(!listing::loras({}).contains("notListed"));
    }

    // ControlNets, upscalers (the one a run takes), detectors.
    {
        const Json nets = listing::controlNets({{"control_v11p_sd15_canny", "controlnets/control_v11p_sd15_canny",
                                                 "canny", ModelType::SD15, controlnet::Reads::Edges},
                                                {"my_net", "controlnets/my_net", "my_net", ModelType::SDXL,
                                                 controlnet::Reads::Unknown}});
        CHECK(listing::lines(nets, listing::kJsonOnly)
              == "  control_v11p_sd15_canny  name: canny; family: sd15; reads: edges\n"
                 "  my_net  name: my_net; family: sdxl; reads: unknown\n");

        upscale::UpscalerInfo a, b;
        a.id = "anime_x4"; a.name = "Anime"; a.tags = {"anime"}; a.description = "Line art.";
        b.id = "sharp_x2"; b.name = "Sharp"; b.scale = 2;
        Json ups = listing::upscalers({a, b}, "sharp_x2");
        CHECK(ups.at("items")[0].at("inUse") == false && ups.at("items")[1].at("inUse") == true);
        CHECK(ups.at("items")[1].at("scale") == 2 && ups.at("items")[0].at("tags") == Json({"anime"}));
        ups = listing::upscalers({a, b}, "gone");               // not there: the first is the one a run takes
        CHECK(ups.at("items")[0].at("inUse") == true && ups.at("items")[1].at("inUse") == false);
        CHECK(listing::lines(ups, listing::kJsonOnly)
              == "  anime_x4  name: Anime; scale: 4; inUse: yes; tags: anime; description: Line art.\n"
                 "  sharp_x2  name: Sharp; scale: 2; inUse: no\n");

        detect::Catalog   catalog;
        detect::DetectorInfo pose;
        pose.id = "dwpose"; pose.name = "DWPose"; pose.task = detect::Task::Pose; pose.dir = "detectors/dwpose";
        catalog.detectors = {pose};
        catalog.rejected  = {{"broken", "detector.json is not JSON"}};
        const Json dets = listing::detectors(catalog);
        CHECK(dets.at("items")[0].at("task") == detect::taskName(detect::Task::Pose));
        CHECK(dets.at("notListed")[0].at("reason") == "detector.json is not JSON");
    }

    // Presets: the name first, then what it sets; the prompts in the JSON only.
    {
        Preset p;
        p.id = "preset_1"; p.name = "Portrait"; p.modelId = "anything_v5"; p.steps = 28; p.cfg = 6.5f;
        p.width = 512; p.height = 768;
        p.dsl = PromptParser::parse("a portrait, soft light");
        p.control.enabled     = true;
        p.control.settings.id = "control_v11p_sd15_canny";
        const Json doc = listing::presets({p, Preset{}});
        const Json& item = doc.at("items")[0];
        CHECK(item.begin().key() == "name" && item.at("id") == "preset_1" && item.at("model") == "anything_v5");
        CHECK(item.at("steps") == 28 && item.at("size") == "512x768" && item.at("controlnet") == "control_v11p_sd15_canny");
        CHECK(item.at("prompt") == "a portrait, soft light" && !item.contains("regions"));
        CHECK(!doc.at("items")[1].contains("size") && !doc.at("items")[1].contains("controlnet"));
        const std::string text = listing::lines(doc, listing::kJsonOnly);
        CHECK(text.find("  Portrait  id: preset_1; model: anything_v5; steps: 28; guidance: 6.5; sampler: ") == 0);
        CHECK(text.find("a portrait") == std::string::npos);
    }

    // PresetManager::read: the presets of a file, nothing written beside it.
    {
        const fs::path file = tmp / "list_presets.json";
        CHECK(!PresetManager::read(file.string()));                          // no file
        { std::ofstream(file) << "{ not an array"; }
        CHECK(!PresetManager::read(file.string()));
        { std::ofstream(file) << R"([{"id": "p1", "name": "One", "steps": "many"}, 7, {"id": "p2", "name": "Two", "steps": 9}])"; }
        const auto read = PresetManager::read(file.string());
        CHECK(read && read->size() == 2);
        if (read && read->size() == 2) {
            CHECK((*read)[0].name == "One" && (*read)[0].steps == 20);       // a wrong-typed value: the default
            CHECK((*read)[1].id == "p2" && (*read)[1].steps == 9);
        }
        CHECK(!fs::exists(file.string() + ".corrupt") && !fs::exists(file.string() + ".bak"));
        fs::remove(file);
    }
}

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

// The window and the command line build the same job for the same settings
// (audit T3): the command line's flags through headless::parseGenerate, the
// window's values into the jobbuilder::Request that
// ImageGeneratorController::launchGeneration fills, both through
// jobbuilder::build(), compared field by field (GenerationJob's ==). The
// window's side is filled here as launchGeneration fills it: this checks the
// command line against build(), not the controller's own filling. Not
// comparable by design: a mask (a file on the command line, painted bytes in
// the window), the weight of the prompt alone over regions (the window has
// none), LoRAs on a model that cannot take them (applied as given on the
// command line).
// ── generate --preset ─────────────────────────────────────────────────────────
void testGeneratePreset(const fs::path& tmp) {
    const fs::path root = tmp / "generate_preset";
    fs::remove_all(root);
    fs::create_directories(root / "m1");
    fs::create_directories(root / "xl");
    fs::create_directories(root / "controlnets");
    {
        std::ofstream(root / "m1" / "model.json")
            << R"({"type": "sd15", "capabilities": {"vae_encoder_available": true, "lora_compatible": true,)"
               R"( "hires_capable": true, "pixel_hires_capable": true}})";
        std::ofstream(root / "xl" / "model.json")
            << R"({"type": "sdxl", "capabilities": {"vae_encoder_available": true, "lora_compatible": true,)"
               R"( "hires_capable": true, "pixel_hires_capable": false}})";
    }
    const std::string m1 = (root / "m1").string(), xl = (root / "xl").string();
    const std::string out = (root / "out.png").string();
    const std::string file = (root / "presets.json").string();
    const std::string nets = (root / "controlnets").string();

    // The presets, written as the window writes them.
    std::string portraitId;
    {
        PresetManager manager(file);
        GenerationSettings g;
        g.dsl     = PromptParser::parse("a portrait, soft light", "blurry");
        g.modelId = "m1";
        g.steps = 28; g.cfg = 6.5f;
        g.sampler = Sampler::EulerA; g.schedule = NoiseSchedule::Normal;
        g.width = 512; g.height = 768;
        portraitId = manager.createFromGeneration(g, "Portrait").id;
        manager.createFromGeneration(g, "Twin");
        manager.createFromGeneration(g, "Twin");
        g.control.enabled        = true;
        g.control.settings.id    = "control_v11p_sd15_canny";
        g.control.settings.image = (root / "edges.png").string();
        g.regions.enabled      = true;
        g.regions.card.layout  = region::Layout::Columns2;
        g.regions.card.texts   = {"a knight", "a dragon"};
        manager.createFromGeneration(g, "With a ControlNet");
    }

    // A preset by its name or its id; what is not there, and a name two have.
    using headless::presetNamed;
    CHECK(presetNamed(file, "Portrait").id == portraitId && presetNamed(file, portraitId).name == "Portrait");
    const auto refusalOf = [&](const std::string& presets, const std::string& name) {
        try { presetNamed(presets, name); } catch (const headless::BadCommandLine& e) { return std::string(e.what()); }
        return std::string();
    };
    CHECK(refusalOf(file, "portrait").find("(there: Portrait, Twin, Twin, With a ControlNet)") != std::string::npos);
    CHECK(refusalOf(file, "Twin").find("2 presets are named Twin: give the id of one (") != std::string::npos);
    CHECK(refusalOf((root / "none.json").string(), "Portrait").find("cannot be read") != std::string::npos);

    const headless::Settings none;
    const auto run = [&](std::vector<std::string> words) {
        words.insert(words.begin(), "image_generator");
        std::vector<char*> args;
        args.reserve(words.size());
        for (std::string& w : words) args.push_back(w.data());
        return headless::parseGenerate(static_cast<int>(args.size()), args.data(), none, nullptr);
    };
    const auto refused = [&](std::vector<std::string> words) {
        try { run(std::move(words)); } catch (const headless::BadCommandLine& e) { return std::string(e.what()); }
        return std::string();
    };

    // The preset is the start: the same job as its values given flag by flag.
    {
        const headless::GenerateRun preset = run({"--preset", "Portrait", "--presets", file, "--model-dir", m1,
                                                  "--out", out, "--seed", "7"});
        const headless::GenerateRun flags = run({"--model-dir", m1, "--out", out, "--seed", "7",
                                                 "--prompt", "a portrait, soft light", "--neg", "blurry",
                                                 "--steps", "28", "--guidance", "6.5", "--sampler", "euler_a",
                                                 "--schedule", "normal", "--width", "512", "--height", "768"});
        CHECK(preset.job == flags.job);
        CHECK(preset.job.params.numSteps == 28 && preset.job.params.sampler == Sampler::EulerA
              && preset.job.params.width == 512 && preset.job.params.height == 768);
        CHECK(preset.job.prompt == "a portrait, soft light" && preset.job.negativePrompt == "blurry");
        CHECK(preset.changed.empty() && preset.fromImageNote.find("preset: settings of Portrait") == 0);
    }
    // Every other flag wins; --prompt and --neg each take one side.
    {
        const headless::GenerateRun r = run({"--preset", portraitId, "--presets", file, "--model-dir", m1, "--out", out,
                                             "--seed", "7", "--steps", "9", "--width", "640", "--prompt", "a cat"});
        CHECK(r.job.params.numSteps == 9 && r.job.params.width == 640 && r.job.params.height == 768);
        CHECK(r.job.params.guidanceScale == 6.5f && r.job.prompt == "a cat" && r.job.negativePrompt == "blurry");
        const headless::GenerateRun n = run({"--preset", "Portrait", "--presets", file, "--model-dir", m1, "--out", out,
                                             "--seed", "7", "--neg", "text"});
        CHECK(n.job.prompt == "a portrait, soft light" && n.job.negativePrompt == "text");
    }
    // --debug-gpu-error-exit is read, and off without it.
    {
        CHECK(run({"--model-dir", m1, "--out", out, "--prompt", "x", "--debug-gpu-error-exit"}).gpuErrorExit);
        CHECK(!run({"--model-dir", m1, "--out", out, "--prompt", "x"}).gpuErrorExit);
    }
    // --debug-ort-profile PREFIX is read, and off (empty) without it.
    {
        CHECK(run({"--model-dir", m1, "--out", out, "--prompt", "x", "--debug-ort-profile", "prof/run"}).ortProfile
              == "prof/run");
        CHECK(run({"--model-dir", m1, "--out", out, "--prompt", "x"}).ortProfile.empty());
    }
    // On a model of the other family the size is that family's, as in the window.
    {
        const headless::GenerateRun r = run({"--preset", "Portrait", "--presets", file, "--model-dir", xl, "--out", out,
                                             "--seed", "7"});
        CHECK(r.job.params.width > 512 && r.job.params.height > r.job.params.width);
    }
    // What the preset cannot restore is said, and the run goes on without it:
    // here its ControlNet is not installed. Its regions are the run's.
    {
        const headless::GenerateRun r = run({"--preset", "With a ControlNet", "--presets", file, "--model-dir", m1,
                                             "--controlnets-dir", nets, "--out", out, "--seed", "7"});
        CHECK(!r.changed.empty() && r.job.params.control.modelDir.empty());
        CHECK(r.job.params.regions.size() == 2);
        if (r.job.params.regions.size() == 2)
            CHECK(r.job.params.regions[0].text == "a knight" && r.job.params.regions[1].text == "a dragon");
        // Regions given take the place of the preset's.
        const headless::GenerateRun own = run({"--preset", "With a ControlNet", "--presets", file, "--model-dir", m1,
                                               "--controlnets-dir", nets, "--out", out, "--seed", "7",
                                               "--region", "0,0,1,1:a castle"});
        CHECK(own.job.params.regions.size() == 1);
    }
    // The ControlNet installed and its image there: the card of the preset is
    // the run's, and a flag changes it.
    {
        fs::create_directories(root / "controlnets" / "control_v11p_sd15_canny");
        std::ofstream(root / "controlnets" / "control_v11p_sd15_canny" / "controlnet.json")
            << R"({"kind": "controlnet", "type": "sd15",
                   "components": {"controlnet": {"onnx": "controlnet.onnx"}}, "down_block_residuals": 12})";
        { std::ofstream(root / "edges.png") << "x"; }
        const headless::GenerateRun r = run({"--preset", "With a ControlNet", "--presets", file, "--model-dir", m1,
                                             "--controlnets-dir", nets, "--out", out, "--seed", "7"});
        CHECK(r.changed.empty());
        CHECK(fs::path(r.job.params.control.modelDir).filename() == "control_v11p_sd15_canny");
        CHECK(r.job.params.control.imagePath == (root / "edges.png").string());
        const headless::GenerateRun weaker = run({"--preset", "With a ControlNet", "--presets", file,
                                                  "--model-dir", m1, "--controlnets-dir", nets, "--out", out,
                                                  "--seed", "7", "--control-strength", "0.4"});
        CHECK(weaker.job.params.control.strength == 0.4f && r.job.params.control.strength != 0.4f);
    }
    // Refused: two starts, a file without a preset to look for, a name not there.
    CHECK(refused({"--preset", "Portrait", "--presets", file, "--from-image", out, "--model-dir", m1, "--out", out})
          != "");
    CHECK(refused({"--presets", file, "--model-dir", m1, "--out", out, "--prompt", "x"}).find("there is no --preset")
          != std::string::npos);
    CHECK(refused({"--preset", "Nobody", "--presets", file, "--model-dir", m1, "--out", out}).find("no preset named")
          != std::string::npos);
    fs::remove_all(root);
}

void testSameJobBothWays(const fs::path& tmp) {
    const fs::path root = tmp / "same_job";
    fs::create_directories(root / "m1");
    fs::create_directories(root / "fixed_vae");
    {
        std::ofstream(root / "m1" / "model.json")
            << R"({"type": "sd15", "capabilities": {"vae_encoder_available": true, "lora_compatible": true,)"
               R"( "hires_capable": true, "pixel_hires_capable": true}})";
        std::ofstream(root / "fixed_vae" / "model.json")
            << R"({"type": "sdxl", "capabilities": {"vae_encoder_available": true, "lora_compatible": true,)"
               R"( "hires_capable": true, "pixel_hires_capable": false}})";
        writeSafetensors(root / "style.safetensors", R"({"some.tensor":{"dtype":"F16","shape":[1],"data_offsets":[0,2]}})", "xx");   // a header that reads, no LoRA in it
    }
    const std::string out = (root / "out.png").string();

    // The command line's job.
    const auto commandJob = [&](const headless::Settings& settings, std::vector<std::string> words) {
        words.insert(words.begin(), "image_generator");
        std::vector<char*> args;
        args.reserve(words.size());
        for (std::string& w : words) args.push_back(w.data());
        return headless::parseGenerate(static_cast<int>(args.size()), args.data(), settings, nullptr).job;
    };
    // The window's: what the screen holds (jobbuilder::Screen, which
    // launchGeneration fills from its controls) through jobbuilder::requestOf,
    // for a model of the list whose id and display name are its folder's name
    // (what --model-dir gives).
    struct Screen {
        std::string     model = "m1";
        ModelType       type  = ModelType::SD15;
        ModelCapabilities caps{true, true, true, true};
        std::string     positive, negative;
        GenerationParams panel;
        std::string     seed = "42";
        std::vector<LoraEntry>    loras;
        std::vector<std::string>  boosters;
        std::vector<region::Region> regions;
    };
    const std::vector<upscale::UpscalerInfo> noUpscaler;
    const auto screenOf = [&](const Screen& sc) {
        jobbuilder::Screen screen;
        screen.model.id           = sc.model;
        screen.model.displayName  = sc.model;
        screen.model.path         = (root / sc.model).string();
        screen.model.type         = sc.type;
        screen.model.capabilities = sc.caps;
        screen.outputPath  = out;
        screen.typedPrompt = PromptParser::parse(sc.positive, sc.negative);
        screen.panel       = sc.panel;
        screen.regions     = sc.regions;
        screen.seedLocked  = true;
        screen.seedText    = sc.seed;
        screen.freshSeed   = 99;
        screen.loras       = sc.loras;
        return screen;
    };
    const auto windowJob = [&](const Screen& sc) {
        AppConfig settings;
        if (!sc.boosters.empty()) settings.modelConfigs[sc.model].qualityBoosters = sc.boosters;
        return jobbuilder::build(jobbuilder::requestOf(screenOf(sc), settings, noUpscaler)).job;
    };
    const headless::Settings none;   // --no-config: the built-in values
    const std::string m1 = (root / "m1").string();

    // A run from the prompt, at a size that is rounded.
    {
        Screen sc;
        sc.positive = "a red fox,, (snow:1.234)";
        sc.negative = "blurry, (lowres:1.2)";
        sc.panel.numSteps = 12; sc.panel.guidanceScale = 7.5f;
        sc.panel.width = 700;   sc.panel.height = 500;
        const GenerationJob cli = commandJob(none, {"--model-dir", m1, "--out", out, "--prompt", sc.positive,
                                                    "--neg", sc.negative, "--seed", "42", "--steps", "12",
                                                    "--guidance", "7.5", "--width", "700", "--height", "500"});
        const GenerationJob win = windowJob(sc);
        CHECK(cli == win);
        CHECK(cli.params.width % 64 == 0 && cli.prompt == "a red fox, (snow:1.23)");
    }
    // The model's quality boosters of the settings.
    {
        headless::Settings settings;
        settings.config.modelConfigs["m1"].qualityBoosters = {"masterpiece", "best quality"};
        Screen sc;
        sc.positive = "a red fox, masterpiece";
        sc.boosters = {"masterpiece", "best quality"};
        sc.panel.numSteps = settings.config.stepsFor("m1");
        sc.panel.guidanceScale = settings.config.guidanceFor("m1");
        const GenerationJob cli = commandJob(settings, {"--model-dir", m1, "--out", out, "--prompt", sc.positive,
                                                        "--seed", "42"});
        CHECK(cli == windowJob(sc));
        CHECK(cli.prompt == "a red fox, masterpiece, best quality");
    }
    // A LoRA at 0.8.
    {
        const std::string lora = (root / "style.safetensors").string();
        Screen sc;
        sc.positive = "a red fox";
        sc.panel.numSteps = 12; sc.panel.guidanceScale = 7.0f;
        sc.loras = {{lora, 0.8f}};
        const GenerationJob cli = commandJob(none, {"--model-dir", m1, "--out", out, "--prompt", sc.positive,
                                                    "--seed", "42", "--steps", "12", "--guidance", "7",
                                                    "--lora-file", lora, "--lora-scale", "0.8"});
        CHECK(cli == windowJob(sc));
        CHECK(cli.params.loras.size() == 1);
    }
    // A prompt per region: two boxes, the same rectangles given.
    {
        Screen sc;
        sc.positive = "a meadow";
        sc.panel.numSteps = 12; sc.panel.guidanceScale = 7.0f;
        region::Boxes boxes;
        boxes.setLayout(region::Layout::Columns2);
        boxes.setText(0, "(a cat:1.2)");
        boxes.setText(1, "a dog");
        boxes.press(0.5f, 0.5f, 0.01f, 0.01f);   // the right edge of the first
        CHECK(boxes.dragTo(0.4321f, 0.5f));
        sc.regions = boxes.all();
        const std::vector<region::Region>& parts = boxes.all();
        CHECK(parts.size() == 2 && parts[0].x1 == 0.4321f);
        std::vector<std::string> words = {"--model-dir", m1, "--out", out, "--prompt", sc.positive, "--seed", "42",
                                          "--steps", "12", "--guidance", "7"};
        for (const region::Region& part : parts) {
            char rect[96];
            std::snprintf(rect, sizeof rect, "%g,%g,%g,%g:", static_cast<double>(part.x0),
                          static_cast<double>(part.y0), static_cast<double>(part.x1), static_cast<double>(part.y1));
            words.emplace_back("--region");
            words.push_back(rect + part.text);
        }
        const GenerationJob cli = commandJob(none, words);
        CHECK(cli == windowJob(sc));
        CHECK(cli.params.regions.size() == 2 && cli.params.regions[0].text == "(a cat:1.2)");
    }
    // An Edit asked with a size and a hires pass: neither, on both sides.
    {
        Screen sc;
        sc.positive = "a red fox";
        sc.panel.numSteps = 12; sc.panel.guidanceScale = 7.0f;
        sc.panel.width = 768; sc.panel.height = 768;
        sc.panel.initImagePath = (root / "source.png").string();
        sc.panel.strength      = 0.5f;
        sc.panel.hires.enabled = true;
        const GenerationJob cli = commandJob(none, {"--model-dir", m1, "--out", out, "--prompt", sc.positive,
                                                    "--seed", "42", "--steps", "12", "--guidance", "7",
                                                    "--init", sc.panel.initImagePath, "--strength", "0.5",
                                                    "--width", "768", "--height", "768", "--hires"});
        CHECK(cli == windowJob(sc));
        CHECK(!cli.params.hires.enabled && cli.params.width == 0);
    }
    // Pixel hires on a model whose VAE encoder has a fixed size: Latent on both.
    {
        Screen sc;
        sc.model = "fixed_vae";
        sc.type  = ModelType::SDXL;
        sc.caps  = {true, true, true, false};
        sc.positive = "a red fox";
        sc.panel.numSteps = 12; sc.panel.guidanceScale = 7.0f;
        sc.panel.hires.enabled = true;
        sc.panel.hires.mode    = UpscaleMode::Pixel;
        const GenerationJob cli = commandJob(none, {"--model-dir", (root / "fixed_vae").string(), "--out", out,
                                                    "--prompt", sc.positive, "--seed", "42", "--steps", "12",
                                                    "--guidance", "7", "--hires", "--hires-mode", "pixel"});
        CHECK(cli == windowJob(sc));
        CHECK(cli.params.hires.enabled && cli.params.hires.mode == UpscaleMode::Latent);
    }

    // An image redrawn: the source, how much may change, no size asked.
    {
        Screen sc;
        sc.positive = "a red fox";
        sc.panel.numSteps = 12; sc.panel.guidanceScale = 7.0f;
        sc.panel.width = 512;   sc.panel.height = 768;
        const std::string source = (root / "source.png").string();
        const GenerationJob cli = commandJob(none, {"--model-dir", m1, "--out", out, "--prompt", sc.positive,
                                                    "--seed", "42", "--steps", "12", "--guidance", "7",
                                                    "--init", source, "--strength", "0.35"});
        jobbuilder::Screen screen = screenOf(sc);
        edit::Session edit;
        jobbuilder::startFrom(screen, edit);
        CHECK(screen.panel == sc.panel && !screen.mask);   // no Edit
        edit.begin(source, {640, 512});
        edit.setStrength(0.35);
        jobbuilder::startFrom(screen, edit);
        CHECK(cli == jobbuilder::build(jobbuilder::requestOf(screen, AppConfig{}, noUpscaler)).job);
        CHECK(cli.params.initImagePath == source && cli.params.width == 0);

        // A painted area: its mask, what it starts from, its soft edge.
        edit.startPainting();
        edit.mask().stroke(100, 100, 200, 100, 20, true);
        edit.setFill(MaskFill::Colour);
        edit.setFillColour(0x112233);
        edit.setSoftEdge(12);
        jobbuilder::startFrom(screen, edit);
        const GenerationParams painted =
            jobbuilder::build(jobbuilder::requestOf(screen, AppConfig{}, noUpscaler)).job.params;
        const GenerationParams asked =
            commandJob(none, {"--model-dir", m1, "--out", out, "--prompt", sc.positive, "--init", source, "--mask",
                              source, "--mask-fill", "colour:112233", "--mask-feather", "12"}).params;
        CHECK(painted.maskGrey == edit.mask().grey() && painted.maskW == 640 && painted.maskH == 512);
        CHECK(painted.maskFill == asked.maskFill && painted.maskFillColour == asked.maskFillColour
              && painted.maskFeather == asked.maskFeather);

        // Sides to extend, with the area painted or not: no size asked.
        edit.toggleExtend(0);
        edit.toggleExtend(2);
        edit.setExtendAmount(128);
        edit.setStrength(0.9);
        jobbuilder::startFrom(screen, edit);
        CHECK(jobbuilder::build(jobbuilder::requestOf(screen, AppConfig{}, noUpscaler)).job.params.maskW == 640);
        edit::Session wider;
        wider.begin(source, {640, 512});
        wider.setExtendAmount(128);
        wider.toggleExtend(0);
        wider.toggleExtend(2);
        jobbuilder::Screen extended = screenOf(sc);
        jobbuilder::startFrom(extended, wider);
        const GenerationJob byCommand = commandJob(none, {"--model-dir", m1, "--out", out, "--prompt", sc.positive,
                                                          "--seed", "42", "--steps", "12", "--guidance", "7", "--init",
                                                          source, "--extend", "left=128,right=128", "--strength",
                                                          "0.9"});
        CHECK(byCommand == jobbuilder::build(jobbuilder::requestOf(extended, AppConfig{}, noUpscaler)).job);
        CHECK((byCommand.params.extend == outpaint::Sides{128, 0, 128, 0}));

        // The same area recoloured, by its own colour; a copy of the mask.
        edit.setRecolour(0x445566);
        const recolour::Request recolour = jobbuilder::recolourOf(edit, "/out/r.png");
        CHECK(recolour.sourcePath == source && recolour.outputPath == "/out/r.png" && recolour.maskPath.empty());
        CHECK(recolour.colour == 0x445566 && recolour.feather == 12);
        CHECK(recolour.maskGrey == edit.mask().grey() && recolour.maskW == 640 && recolour.maskH == 512);
    }

    // A guide: the ControlNet, the picture, how it is read, how strongly.
    {
        Screen sc;
        sc.positive = "a red fox";
        sc.panel.numSteps = 12; sc.panel.guidanceScale = 7.0f;
        const std::string picture = (root / "dancer.png").string();
        const auto net = [&root](const char* id) { return (root / id).string(); };
        controlnet::CardState guide;
        guide.setInstalled({{"c_canny", net("c_canny"), "c_canny", ModelType::SD15, controlnet::Reads::Edges},
                            {"c_depth", net("c_depth"), "c_depth", ModelType::SD15, controlnet::Reads::Depth},
                            {"c_pose", net("c_pose"), "c_pose", ModelType::SD15, controlnet::Reads::Pose}});
        guide.setDetectors({{"p1", "One"}}, {{"d1", "One"}});
        CHECK(!jobbuilder::guideOf(guide).enabled());   // no picture
        guide.setImage(picture);
        const auto sameAs = [&](std::vector<std::string> flags) {
            std::vector<std::string> args = {"--model-dir", m1, "--out", out, "--prompt", sc.positive, "--seed", "42",
                                             "--steps", "12", "--guidance", "7", "--control-image", picture};
            args.insert(args.end(), flags.begin(), flags.end());
            jobbuilder::Screen screen = screenOf(sc);
            screen.control = jobbuilder::guideOf(guide);
            const ControlConfig window =
                jobbuilder::build(jobbuilder::requestOf(screen, AppConfig{}, noUpscaler)).job.params.control;
            const ControlConfig command = commandJob(none, args).params.control;
            return window.enabled() && window.modelDir == command.modelDir && window.imagePath == command.imagePath
                   && window.image == command.image && window.strength == command.strength;
        };
        CHECK(sameAs({"--controlnet-dir", net("c_canny"), "--control-canny"}));
        guide.setStrength(0.6f);
        CHECK(guide.setKind(controlnet::Reads::Pose));
        CHECK(sameAs({"--controlnet-dir", net("c_pose"), "--control-pose", "--control-strength", "0.6"}));
        CHECK(guide.setKind(controlnet::Reads::Depth) && guide.setDetector("d1"));
        CHECK(sameAs({"--controlnet-dir", net("c_depth"), "--control-depth", "--detector", "d1", "--control-strength",
                      "0.6"}));
        CHECK(guide.setMethod(controlnet::ImageMethod::AsGiven));
        CHECK(sameAs({"--controlnet-dir", net("c_depth"), "--control-strength", "0.6"}));
    }

    // What requestOf decides between the screen and the builder.
    const AppConfig settings;   // upscalerId: the built-in one
    // The seed: the switch left on over an empty field locks nothing, and the
    // run takes the seed drawn.
    {
        jobbuilder::Screen screen = screenOf(Screen{});
        screen.seedText.clear();
        const jobbuilder::Request r = jobbuilder::requestOf(screen, settings, noUpscaler);
        CHECK(!r.seedLocked);
        const jobbuilder::Built built = jobbuilder::build(r);
        CHECK(built.seed.drawn && built.seed.value == 99);
        screen.seedText   = "7";
        screen.seedLocked = false;
        CHECK(!jobbuilder::requestOf(screen, settings, noUpscaler).seedLocked);
        screen.seedLocked = true;
        CHECK(jobbuilder::requestOf(screen, settings, noUpscaler).seedLocked);
    }
    // The mask: none without an Edit, none while nothing is painted, the
    // canvas's own once something is.
    {
        jobbuilder::Screen screen = screenOf(Screen{});
        CHECK(jobbuilder::requestOf(screen, settings, noUpscaler).maskGrey == nullptr);
        inpaint::MaskCanvas mask;
        mask.reset(8, 4);
        screen.mask = &mask;
        CHECK(jobbuilder::requestOf(screen, settings, noUpscaler).maskGrey == nullptr);
        mask.stroke(2, 2, 2, 2, 1.5f, true);
        const jobbuilder::Request r = jobbuilder::requestOf(screen, settings, noUpscaler);
        CHECK(r.maskGrey == &mask.grey() && r.maskW == 8 && r.maskH == 4);
    }
    // The regions' texts reach the builder compiled, and the boosters are
    // those of the model's id only.
    {
        Screen sc;
        sc.regions = {{0.0f, 0.0f, 0.5f, 1.0f, "a cat,, (snow:1.234)"}, {0.5f, 0.0f, 1.0f, 1.0f, "a dog"}};
        AppConfig withBoosters;
        withBoosters.modelConfigs["m1"].qualityBoosters    = {"masterpiece"};
        withBoosters.modelConfigs["other"].qualityBoosters = {"sharp"};
        const jobbuilder::Request r = jobbuilder::requestOf(screenOf(sc), withBoosters, noUpscaler);
        CHECK(!r.regionsOn && r.givenRegions.size() == 2 && r.givenRegions[0].text == "a cat, (snow:1.23)");
        CHECK(r.boosters == (std::vector<std::string>{"masterpiece"}));
        CHECK(jobbuilder::requestOf(screenOf(sc), settings, noUpscaler).boosters.empty());
    }
    // The hires upscaler: the one of the settings, only when the hires pass is
    // on, on a model that can run it, in the mode Upscaler as the model takes
    // it, and not after "Pixel this time"; "on the CPU" is the answer's.
    {
        std::vector<upscale::UpscalerInfo> upscalers(2);
        upscalers[0].id = "other";
        upscalers[1].id = settings.upscalerId;
        Screen sc;
        sc.panel.hires.enabled = true;
        sc.panel.hires.mode    = UpscaleMode::Upscaler;
        jobbuilder::Screen screen = screenOf(sc);
        CHECK(jobbuilder::hiresUpscalerOf(screen, settings, upscalers) == &upscalers[1]);
        const jobbuilder::Request asked = jobbuilder::requestOf(screen, settings, upscalers);
        CHECK(asked.hiresUpscaler == &upscalers[1] && !asked.upscalerOnCpu);
        CHECK(jobbuilder::build(asked).job.params.hires.mode == UpscaleMode::Upscaler);

        screen.route = upscale::HiresRoute::Cpu;
        const jobbuilder::Request onCpu = jobbuilder::requestOf(screen, settings, upscalers);
        CHECK(onCpu.hiresUpscaler == &upscalers[1] && onCpu.upscalerOnCpu);
        screen.route = upscale::HiresRoute::Pixel;
        const jobbuilder::Request pixel = jobbuilder::requestOf(screen, settings, upscalers);
        CHECK(pixel.hiresUpscaler == nullptr && !pixel.upscalerOnCpu);
        CHECK(jobbuilder::build(pixel).job.params.hires.mode == UpscaleMode::Pixel);
        screen.route = upscale::HiresRoute::Ask;

        CHECK(jobbuilder::hiresUpscalerOf(screen, settings, noUpscaler) == nullptr);   // none installed
        screen.panel.hires.enabled = false;
        CHECK(jobbuilder::hiresUpscalerOf(screen, settings, upscalers) == nullptr);
        screen.panel.hires.enabled = true;
        screen.panel.hires.mode    = UpscaleMode::Pixel;
        CHECK(jobbuilder::hiresUpscalerOf(screen, settings, upscalers) == nullptr);
        screen.panel.hires.mode    = UpscaleMode::Upscaler;
        screen.model.capabilities.pixelHiresCapable = false;   // the mode is Latent there
        CHECK(jobbuilder::hiresUpscalerOf(screen, settings, upscalers) == nullptr);
        screen.model.capabilities.pixelHiresCapable = true;
        screen.model.capabilities.hiresCapable      = false;
        CHECK(jobbuilder::hiresUpscalerOf(screen, settings, upscalers) == nullptr);
    }
}

// The names of a record (--from-image, detail) are looked for only inside
// their folder: one with a separator, a ':' or ".." is refused, or left out for
// another tool's LoRA (audit X1). And --then-upscale finds its upscaler before
// anything is loaded (audit H3).
void testRecordNamesAndThenUpscale(const fs::path& tmp) {
    const fs::path root = tmp / "record_names";
    fs::create_directories(root / "m1");
    fs::create_directories(root / "loras");
    fs::create_directories(root / "upscalers");
    std::ofstream(root / "m1" / "model.json")
        << R"({"type": "sd15", "capabilities": {"vae_encoder_available": true, "lora_compatible": true,)"
           R"( "hires_capable": true, "pixel_hires_capable": true}})";
    writeSafetensors(root / "loras" / "style.safetensors", R"({"some.tensor":{"dtype":"F16","shape":[1],"data_offsets":[0,2]}})", "xx");   // a header that reads, no LoRA in it
    std::ofstream(root / "upscalers" / "x4.onnx") << "not a real model";

    // The message of what `f` throws as headless::BadCommandLine; "" when it does not.
    const auto refusal = [](auto&& f) -> std::string {
        try { f(); } catch (const headless::BadCommandLine& e) { return e.what(); }
        return "";
    };

    // The helper.
    {
        using headless::inFolder;
        const fs::path dir = root / "loras";
        CHECK(inFolder(dir, "style.safetensors") == dir / "style.safetensors");
        CHECK(inFolder(dir, "a b.safetensors") == dir / "a b.safetensors");
        CHECK(inFolder(dir, "..x.safetensors") == dir / "..x.safetensors");   // a name, not the parent
        for (const char* bad : {"", ".", "..", "../x.safetensors", "sub/x.safetensors", "sub\\x.safetensors",
                                "/abs/x.safetensors", "C:x.safetensors", "C:\\x.safetensors"})
            CHECK(!inFolder(dir, bad));
    }

    // The LoRAs of a record.
    {
        const auto lorasOf = [&](const gallery::GenerationRecord& r) {
            std::vector<std::string> words = {"image_generator"};
            std::vector<char*> args;
            args.reserve(words.size());
            for (std::string& w : words) args.push_back(w.data());
            GenerationParams p;
            headless::addLoras(static_cast<int>(args.size()), args.data(), r, root / "loras", p);
            return p.loras;
        };
        gallery::GenerationRecord own;
        own.loras = {{"style.safetensors", 0.7f}};
        const auto kept = lorasOf(own);
        CHECK(kept.size() == 1 && kept[0].path == (root / "loras" / "style.safetensors").string());
        own.loras = {{"../loras/style.safetensors", 0.7f}};
        CHECK(refusal([&] { lorasOf(own); }).find("is not a file name") != std::string::npos);
        own.loras = {{"/abs/style.safetensors", 0.7f}};
        CHECK(refusal([&] { lorasOf(own); }).find("is not a file name") != std::string::npos);

        gallery::GenerationRecord other;
        other.otherTool.enabled = true;
        other.loras = {{"sub/style.safetensors", 0.7f}, {"style.safetensors", 0.5f}};
        const auto left = lorasOf(other);   // the first left out, the second kept
        CHECK(left.size() == 1 && left[0].scale == 0.5f);
    }

    // The model of a record: an id that is not a folder name is not looked for.
    {
        gallery::GenerationRecord r;
        r.modelId = "../../m1";
        CHECK(refusal([&] { headless::modelFolderOf(r); }).find("is not installed") != std::string::npos);
    }

    const std::string m1  = (root / "m1").string();
    const std::string out = (root / "out.png").string();
    const auto parse = [&](std::vector<std::string> words) {
        words.insert(words.begin(), "image_generator");
        std::vector<char*> args;
        args.reserve(words.size());
        for (std::string& w : words) args.push_back(w.data());
        return headless::parseGenerate(static_cast<int>(args.size()), args.data(), headless::Settings{}, nullptr);
    };

    // The ControlNet of a record.
    {
        gallery::GenerationRecord r;
        r.modelId = "m1";
        r.seed = 5; r.steps = 4; r.cfg = 7.0f; r.width = 512; r.height = 512;
        r.control.enabled = true;
        r.control.model   = "../controlnets/canny";
        r.control.source  = "edges.png";
        std::vector<unsigned char> png = tinyPng();
        CHECK(gallery::embedRecord(png, r));
        const fs::path file = root / "with_control.png";
        std::ofstream(file, std::ios::binary)
            .write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
        const std::string why = refusal([&] {
            parse({"--model-dir", m1, "--out", out, "--from-image", file.string(), "--control-image", "edges.png"});
        });
        CHECK(why.find("is not a folder name") != std::string::npos);
    }

    // --then-upscale.
    {
        const std::string ups = (root / "upscalers").string();
        const std::vector<std::string> base = {"--model-dir", m1, "--out", out, "--prompt", "a cat", "--seed", "1",
                                               "--upscalers-dir", ups};
        auto words = base;
        words.insert(words.end(), {"--then-upscale", "x2"});
        const std::string why = refusal([&] { parse(words); });
        CHECK(why.find("--then-upscale: no upscaler with the id x2") != std::string::npos);
        CHECK(why.find("x4") != std::string::npos);
        words = base;
        words.insert(words.end(), {"--then-upscale", "x4"});
        const headless::GenerateRun run = parse(words);
        CHECK(run.thenUpscale && run.thenUpscale->id == "x4");
        CHECK(!parse(base).thenUpscale);
    }
}
