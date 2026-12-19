#include "TestSupport.hpp"

#include "family/ModelFamily.hpp"
#include "edit/EditStart.hpp"
#include "upscale/HiresUpscalerFit.hpp"

#include "config/AppConfig.hpp"
#include "config/SettingsStore.hpp"
#include "config/SettingsFolders.hpp"
#include "catalogs/CatalogWatcher.hpp"
#include "platform/JsonFileIO.hpp"
#include "gpu/GpuMemory.hpp"
#include "sd/core/GenerationParams.hpp"
#include "sd/core/SdModelConfig.hpp"
#include "prompt/PromptJson.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

// ── AppConfig ─────────────────────────────────────────────────────────────────
void testAppConfig(const fs::path& tmp) {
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
                                controlnet::ImageMethod::AsGiven, 0.25f, 1.5f, {}},
                         "control_v11p_sd15_canny", "control_sdxl_pose"};
        c.defaultNumSteps = 31; c.defaultGuidanceScale = 5.5f;
        c.lastModelId = "anything-v5_1a2b3c";
        c.importDir   = R"(C:\My Files\safetensors)";
        c.trainDatasets = {R"(D:\datasets\mira)", "datasets/kael"};
        c.trainCheckpoints["anima_xl"] = R"(D:\files\anima.safetensors)";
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
        // The import chooser's folder; none kept: no key, and empty when read.
        CHECK(r.importDir == R"(C:\My Files\safetensors)");
        CHECK(AppConfig{}.importDir.empty());
        // The Train screen's datasets, in their order; none: no key.
        CHECK((r.trainDatasets == std::vector<std::string>{R"(D:\datasets\mira)", "datasets/kael"}));
        CHECK(AppConfig{}.trainDatasets.empty());
        CHECK(r.trainCheckpoints.size() == 1 && r.trainCheckpoints.at("anima_xl") == R"(D:\files\anima.safetensors)");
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

        // The guide keeps one ControlNet per family; a file from
        // before it did has `id` only, which is then the choice of both.
        {
            auto j = nlohmann::json::parse(slurp(path));
            CHECK(j["controlCard"].value("idSd15", "") == "control_v11p_sd15_canny");
            CHECK(j["controlCard"].value("idSdxl", "") == "control_sdxl_pose");
            j["controlCard"].erase("idSd15");
            j["controlCard"].erase("idSdxl");
            { std::ofstream(path) << j.dump(2); }
            const AppConfig old = AppConfig::load(path);
            CHECK(!fs::exists(corrupt) && old.controlCard.settings.id == "control_v11p_sd15_canny");
            CHECK(old.controlCard.idSd15 == "control_v11p_sd15_canny" && old.controlCard.idSdxl == "control_v11p_sd15_canny");
            c.save(path);
        }

        // The file says which version of the format it is; a file with another
        // number, or with none, is read the same way.
        {
            auto j = nlohmann::json::parse(slurp(path));
            CHECK(j.value("version", 0) == kConfigVersion);
            j["version"] = 99;
            { std::ofstream(path) << j.dump(2); }
            const AppConfig other = AppConfig::load(path);
            CHECK(!fs::exists(corrupt) && other.outputDir == r.outputDir);
            j.erase("version");
            { std::ofstream(path) << j.dump(2); }
            CHECK(AppConfig::load(path).outputDir == r.outputDir && !fs::exists(corrupt));
        }
    }

    // read(): the same values and nothing touched (a command-line run). A file
    // that is not there or not a JSON object is none, and stays as it is: no
    // .corrupt, no values taken from the .bak.
    {
        const std::string other = (tmp / "read_only.json").string();
        CHECK(!AppConfig::read(other) && !fs::exists(other));
        { std::ofstream(other) << R"({"loraBaseDir": "D:/loras", "outputDir": 7, "trainCheckpoints": {"m": "D:/m.safetensors"}})"; }
        const auto r = AppConfig::read(other);
        CHECK(r && r->loraBaseDir == "D:/loras" && r->outputDir == "assets/generated");
        CHECK(r && r->trainCheckpoints.size() == 1 && r->trainCheckpoints.at("m") == "D:/m.safetensors");
        CHECK(!fs::exists(other + ".corrupt"));
        { std::ofstream(other + ".bak") << R"({"loraBaseDir": "from the bak"})"; }
        { std::ofstream(other) << "{ not json"; }
        CHECK(!AppConfig::read(other) && !fs::exists(other + ".corrupt"));
        std::ifstream f(other);
        const std::string left((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        CHECK(left == "{ not json");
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

    // A file that is not JSON at all never becomes the backup: the `.bak` of
    // the save before stays, and stays over the saves that follow the repair
    // (QA pass 18: the app saves twice when Create opens).
    {
        JsonFileIO::releaseBackup(path);       // the repairs above held it
        AppConfig good; good.outputDir = "good_one";
        good.save(path);
        good.save(path);                       // .bak = a good file
        const std::string bakPath = path + ".bak";
        const std::string goodBak = slurp(bakPath);
        CHECK(goodBak.find("good_one") != std::string::npos);
        { std::ofstream(path) << "{ cut"; }
        const AppConfig repaired = AppConfig::load(path);
        // Read from the `.bak` and written back at once: with no save after it
        // the file stayed broken and the next start repaired it again (QA pass
        // 20, E1). The `.bak` is not touched by that write.
        CHECK(slurp(path).find("good_one") != std::string::npos);
        CHECK(slurp(bakPath) == goodBak);
        {
            const AppConfig again = AppConfig::load(path);   // a clean read: no new copy
            CHECK(again.outputDir == "good_one" && !fs::exists(path + ".corrupt.3"));
        }
        repaired.save(path);
        CHECK(slurp(bakPath) == goodBak);
        repaired.save(path);                   // the second save kept it too
        repaired.save(path);
        CHECK(slurp(bakPath) == goodBak);
        // The copy of the repair before stays (QA pass 17, I4): this one is the
        // second. The same broken file read again makes no third.
        CHECK(slurp(corrupt).find("keep_me") != std::string::npos);
        CHECK(slurp(path + ".corrupt.2") == "{ cut");
        { std::ofstream(path) << "{ cut"; }
        (void)AppConfig::load(path);
        CHECK(!fs::exists(path + ".corrupt.3"));
        { std::ofstream(path) << "{ cut again"; }
        (void)AppConfig::load(path);
        CHECK(slurp(path + ".corrupt.2") == "{ cut" && slurp(path + ".corrupt.3") == "{ cut again");
        fs::remove(path + ".corrupt.2");
        fs::remove(path + ".corrupt.3");
        repaired.save(path);                   // a whole file again
        // The broken file was read back from that `.bak` (QA pass 19), and the
        // saves wrote its values to config.json again.
        CHECK(repaired.outputDir == "good_one");
        CHECK(AppConfig::load(path).outputDir == "good_one");
        JsonFileIO::releaseBackup(path);       // a new start: the backup rotates again
        AppConfig later = repaired;            // the same values as the backup until here
        later.outputDir = "later_one";
        later.save(path);
        later.save(path);
        CHECK(slurp(bakPath) != goodBak);
    }

    // A broken file with a good `.bak`: every value of the `.bak`, not only
    // the output folder; a wrong-typed value in the file itself is not a reason
    // to go to the `.bak` (it costs that value only, above).
    {
        JsonFileIO::releaseBackup(path);
        AppConfig good;
        good.loraBaseDir = "my loras"; good.lastModelId = "model_b_99";
        good.promptEnhancer.enabled = true; good.promptEnhancer.modelDir = "llm/phi";
        good.modelConfigs["model_b_99"].numSteps = 9;
        good.save(path);
        good.save(path);                       // .bak = these values
        { std::ofstream(path) << ""; }         // emptied
        fs::remove(corrupt);
        const AppConfig back = AppConfig::load(path);
        CHECK(back.loraBaseDir == "my loras" && back.lastModelId == "model_b_99");
        CHECK(back.promptEnhancer.enabled && back.promptEnhancer.modelDir == "llm/phi");
        CHECK(back.modelConfigs.count("model_b_99") == 1);
        CHECK(fs::exists(corrupt) && slurp(corrupt).empty());

        { std::ofstream(path) << R"({"outputDir": "typed", "loraBaseDir": 7})"; }
        const AppConfig partly = AppConfig::load(path);
        CHECK(partly.outputDir == "typed" && partly.loraBaseDir == "loras" && partly.lastModelId.empty());

        // A `.bak` that is broken too: the defaults.
        { std::ofstream(path) << "{ cut"; }
        { std::ofstream(path + ".bak") << "[1, 2]"; }
        CHECK(AppConfig::load(path).loraBaseDir == "loras");
    }

    // Unparsable / wrong-shaped file with no backup: defaults, no throw,
    // original preserved.
    fs::remove(path + ".bak");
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

// ── catalogs::Watcher ─────────────────────────────────────────────────────────
void testCatalogWatcher(const fs::path& tmp) {
    const fs::path dir = tmp / "catalog_watcher";
    fs::remove_all(dir);
    catalogs::Folders at{dir / "registry.json", dir / "loras", dir / "upscalers", dir / "controlnets",
                         dir / "detectors"};
    for (const fs::path& folder : {at.loras, at.upscalers, at.controlNets, at.detectors})
        fs::create_directories(folder);

    // A folder's own date after an entry was added: moved by hand, because two
    // changes can fall in one tick of the disk's clock.
    int moves = 0;
    const auto touch = [&](const fs::path& path) {
        fs::last_write_time(path, fs::last_write_time(path) + std::chrono::seconds(10 * ++moves));
    };
    const auto lora = [&](const fs::path& file) {
        writeSafetensors(file, R"({"some.tensor":{"dtype":"F32","shape":[1],"data_offsets":[0,2]}})", "xx");
    };
    const auto controlNet = [&](const fs::path& folder, const std::string& name) {
        fs::create_directories(folder / name);
        std::ofstream(folder / name / "controlnet.json")
            << R"({"kind": "controlnet", "type": "sd15",
                   "components": {"controlnet": {"onnx": "controlnet.onnx"}}, "down_block_residuals": 12})";
        touch(folder);
    };
    lora(at.loras / "a.safetensors");
    { std::ofstream(at.upscalers / "sharp_x4.safetensors") << "x"; }
    controlNet(at.controlNets, "control_v11p_sd15_canny");

    catalogs::Watcher watcher;
    catalogs::Watcher::Clock::time_point now{};
    const auto later = [&](int ms) { return now += std::chrono::milliseconds(ms); };

    // The first look reads everything, the model list's file included though
    // it is not there.
    catalogs::Changed c = watcher.look(at, now);
    CHECK(c.looked && c.models && c.loras && c.upscalers && c.controlNets && c.detectors);
    CHECK(watcher.loras().loras.size() == 1 && watcher.upscalers().size() == 1);
    CHECK(watcher.controlNets().size() == 1 && watcher.detectors().detectors.empty());

    // Within the second: the disk is not looked at, whatever changed on it.
    lora(at.loras / "b.safetensors");
    c = watcher.look(at, later(999));
    CHECK(!c.looked && !c.any() && watcher.loras().loras.size() == 1);

    // After it: the LoRAs alone.
    c = watcher.look(at, later(1));
    CHECK(c.looked && c.loras && !c.models && !c.upscalers && !c.controlNets && !c.detectors);
    CHECK(watcher.loras().loras.size() == 2);
    // Nothing changed: a look, and nothing read.
    c = watcher.look(at, later(1000));
    CHECK(c.looked && !c.any());

    // Each of the others on its own: an upscaler added, its description
    // added, a ControlNet, a detector's folder, the model list's file.
    { std::ofstream(at.upscalers / "anime_x4.safetensors") << "x"; }
    c = watcher.look(at, later(1000));
    CHECK(c.upscalers && !c.loras && !c.models && !c.controlNets && !c.detectors);
    CHECK(watcher.upscalers().size() == 2);
    { std::ofstream(at.upscalers / "anime_x4.json") << R"({"name": "Anime"})"; }
    c = watcher.look(at, later(1000));
    CHECK(c.upscalers && !c.loras && watcher.upscalers().size() == 2);
    CHECK(upscale::stamp(at.upscalers) != upscale::stamp(at.loras) && upscale::stamp(dir / "none").empty());
    { std::ofstream(at.upscalers / "notes.txt") << "x"; }      // not an upscaler's file
    c = watcher.look(at, later(1000));
    CHECK(!c.any());

    controlNet(at.controlNets, "control_v11p_sd15_depth");
    c = watcher.look(at, later(1000));
    CHECK(c.controlNets && !c.loras && !c.upscalers && !c.detectors && !c.models);
    CHECK(watcher.controlNets().size() == 2);

    fs::create_directories(at.detectors / "a_detector");
    touch(at.detectors);
    c = watcher.look(at, later(1000));
    CHECK(c.detectors && !c.controlNets && !c.loras && !c.upscalers && !c.models);

    { std::ofstream(at.modelList) << "{}"; }
    c = watcher.look(at, later(1000));
    CHECK(c.models && !c.loras && !c.upscalers && !c.controlNets && !c.detectors);
    touch(at.modelList);
    c = watcher.look(at, later(1000));
    CHECK(c.models);
    // The file gone: not a change, the list read last stays its owner's.
    fs::remove(at.modelList);
    c = watcher.look(at, later(1000));
    CHECK(c.looked && !c.any());

    // A list whose folder is another one is read again, alone; and back.
    const fs::path otherLoras = dir / "other loras";
    fs::create_directories(otherLoras);
    catalogs::Folders moved = at;
    moved.loras = otherLoras;
    c = watcher.look(moved, later(1000));
    CHECK(c.loras && !c.upscalers && !c.controlNets && !c.detectors && watcher.loras().loras.empty());
    moved.controlNets = dir / "no such folder";
    c = watcher.look(moved, later(1000));
    CHECK(c.controlNets && !c.loras && watcher.controlNets().empty());
    c = watcher.look(moved, later(1000));
    CHECK(!c.any());                           // a folder that is not there is read once
    c = watcher.look(at, later(1000));
    CHECK(c.loras && c.controlNets && !c.upscalers && !c.detectors);
    CHECK(watcher.loras().loras.size() == 2 && watcher.controlNets().size() == 2);

    // readAgain: everything at the next look, without waiting for the second,
    // once.
    watcher.readAgain();
    c = watcher.look(at, later(1));
    CHECK(c.looked && c.models && c.loras && c.upscalers && c.controlNets && c.detectors);
    c = watcher.look(at, later(1));
    CHECK(!c.looked && !c.any());
    c = watcher.look(at, later(1000));
    CHECK(c.looked && !c.any());

    fs::remove_all(dir);
}

// ── settings::Store ───────────────────────────────────────────────────────────
void testSettingsStore(const fs::path& tmp) {
    const fs::path dir = tmp / "settings_store";
    fs::remove_all(dir);
    fs::create_directories(dir);
    const fs::path file = dir / "config.json";
    const std::string path = file.string();
    JsonFileIO::releaseBackup(file);

    // The file written as another program would: its content, and a date that
    // is not the one the store saw (two writes can fall in one tick of a disk).
    int edits = 0;
    const auto writeOutside = [&](const std::string& text) {
        { std::ofstream(file, std::ios::trunc) << text; }
        fs::last_write_time(file, fs::last_write_time(file) + std::chrono::seconds(10 * ++edits));
    };
    const auto fileJson = [&] { return nlohmann::json::parse(slurp(file)); };

    // No file: the defaults, and nothing written by a look or by a change
    // that changes nothing.
    {
        settings::Store store(path);
        CHECK(store.get().outputDir == "assets/generated");
        CHECK(store.revision() == 0 && store.saveError().empty());
        CHECK(!store.change([](AppConfig&) {}));
        CHECK(!store.change([](AppConfig& c) { c.outputDir = "assets/generated"; }));
        CHECK(!fs::exists(file) && store.revision() == 0);

        // A change: in memory, in the file, one step of the revision.
        const AppConfig* held = &store.get();
        CHECK(store.change([](AppConfig& c) { c.lastModelId = "model_a"; }));
        CHECK(store.get().lastModelId == "model_a" && store.revision() == 1);
        CHECK(&store.get() == held);            // a reader's reference stays good
        CHECK(fileJson().at("lastModelId") == "model_a");

        // The same value again: no write (the file's date stays), no revision.
        const auto date = fs::last_write_time(file);
        fs::last_write_time(file, date);
        CHECK(!store.change([](AppConfig& c) { c.lastModelId = "model_a"; }));
        CHECK(fs::last_write_time(file) == date && store.revision() == 1);
    }

    // A new store reads what the last one wrote.
    {
        settings::Store store(path);
        CHECK(store.get().lastModelId == "model_a");
    }

    // A file edited outside the app is read again before a change: the edit is
    // kept, in the file and in memory, with the change on top of it.
    {
        settings::Store store(path);
        nlohmann::json j = fileJson();
        j["modelConfigs"]["model_a"]["numSteps"] = 12;
        j["defaultNumSteps"] = 40;
        j["lastModelId"]     = "model_b";
        writeOutside(j.dump(4));
        CHECK(store.get().defaultNumSteps == 25);      // not looked at before a change
        CHECK(store.change([](AppConfig& c) { c.promptBlocks = true; }));
        CHECK(store.get().defaultNumSteps == 40 && store.get().stepsFor("model_a") == 12);
        CHECK(store.get().lastModelId == "model_b" && store.get().promptBlocks);
        const nlohmann::json after = fileJson();
        CHECK(after.at("defaultNumSteps") == 40 && after.at("promptBlocks") == true);
        CHECK(after.at("modelConfigs").at("model_a").at("numSteps") == 12);
        CHECK(!fs::exists(path + ".corrupt"));

        // An edit and a change that changes nothing: the edit is taken (the
        // settings in memory changed), and the file is left as the edit made it.
        j = fileJson();
        j["defaultNumSteps"] = 33;
        writeOutside(j.dump(1));
        const std::string asEdited = slurp(file);
        const auto        revision = store.revision();
        CHECK(store.change([](AppConfig&) {}));
        CHECK(store.get().defaultNumSteps == 33 && store.revision() == revision + 1);
        CHECK(slurp(file) == asEdited);
    }

    // An edit that left a file which cannot be read: the settings in use are
    // kept and written, the broken file kept aside.
    {
        settings::Store store(path);
        CHECK(store.get().defaultNumSteps == 33);
        writeOutside(R"({"defaultNumSteps": 50, )");
        CHECK(store.change([](AppConfig& c) { c.upscalerId = "anime_x4"; }));
        CHECK(store.get().defaultNumSteps == 33 && store.get().upscalerId == "anime_x4");
        CHECK(fileJson().at("defaultNumSteps") == 33 && fileJson().at("upscalerId") == "anime_x4");
        CHECK(slurp(path + ".corrupt") == R"({"defaultNumSteps": 50, )");
        fs::remove(path + ".corrupt");
        JsonFileIO::releaseBackup(file);

        // A wrong-typed value: it costs that value (the default), the rest of
        // the edit is taken, the file is kept aside and rewritten.
        nlohmann::json j = fileJson();
        j["defaultNumSteps"]      = "many";
        j["defaultGuidanceScale"] = 4.5;
        writeOutside(j.dump(4));
        CHECK(store.change([](AppConfig&) {}));
        CHECK(store.get().defaultNumSteps == 25 && store.get().defaultGuidanceScale == 4.5f);
        CHECK(fileJson().at("defaultNumSteps") == 25);
        CHECK(fs::exists(path + ".corrupt"));
        fs::remove(path + ".corrupt");
        JsonFileIO::releaseBackup(file);

        // The file removed: written again at the next change.
        fs::remove(file);
        CHECK(!store.change([](AppConfig&) {}));
        CHECK(fs::exists(file) && fileJson().at("upscalerId") == "anime_x4");
    }

    // A folder of the Settings page: the setting it is, kept as typed; a
    // folder edited outside the app and typed back as the window had it
    // changes nothing.
    {
        settings::Store store(path);
        const AppConfig& c = store.get();
        for (const settings::FolderSpec& spec : settings::kFolders) {
            CHECK(settings::folderOf(spec.id) == spec.folder && settings::specOf(spec.folder).id == spec.id);
        }
        CHECK(!settings::folderOf("llm") && !settings::folderOf(""));
        CHECK(&settings::valueOf(c, settings::Folder::Images) == &c.outputDir
              && &settings::valueOf(c, settings::Folder::Loras) == &c.loraBaseDir
              && &settings::valueOf(c, settings::Folder::Upscalers) == &c.upscalerDir
              && &settings::valueOf(c, settings::Folder::Guides) == &c.controlnetDir
              && &settings::valueOf(c, settings::Folder::Detectors) == &c.detectorDir);
        CHECK(store.change([](AppConfig& a) { settings::valueOf(a, settings::Folder::Guides) = "C:/nets/guides"; }));
        CHECK(fileJson().at("controlnetDir") == "C:/nets/guides");
        nlohmann::json j = fileJson();
        j["controlnetDir"] = "elsewhere";
        writeOutside(j.dump(4));
        CHECK(!store.change([](AppConfig& a) { settings::valueOf(a, settings::Folder::Guides) = "C:/nets/guides"; }));
        CHECK(c.controlnetDir == "C:/nets/guides" && fileJson().at("controlnetDir") == "C:/nets/guides");
    }

    // Whether a folder typed can be taken: there, relative to the app's folder
    // or absolute; nothing is made for one that is not.
    {
        const fs::path base = dir / "app";
        fs::create_directories(base / "loras");
        { std::ofstream(base / "notes.txt") << "x"; }
        CHECK(settings::tidied("  loras \t") == "loras" && settings::tidied("   ").empty());
        CHECK(settings::whyNotFolder("loras", base).empty() && settings::whyNotFolder(" loras ", base).empty());
        CHECK(settings::whyNotFolder((base / "loras").string(), base).empty());
        CHECK(settings::whyNotFolder("", base) == "Type a folder, or choose one.");
        CHECK(settings::whyNotFolder("  ", base) == "Type a folder, or choose one.");
        CHECK(settings::whyNotFolder("notes.txt", base).find("is a file, not a folder.") != std::string::npos);
        const std::string missing = settings::whyNotFolder("lora", base);
        CHECK(missing.find("There is no folder at ") == 0 && missing.find("lora") != std::string::npos);
        CHECK(!fs::exists(base / "lora"));
    }

    // A write that fails: the settings in memory are the new ones, the reason
    // is kept until a write succeeds, and the next change writes them all.
    {
        // atomicWrite's own file, taken by a folder that is not empty (it
        // removes what it finds there after a failure).
        const fs::path blocked = dir / "config.json.tmp";
        fs::create_directories(blocked);
        { std::ofstream(blocked / "kept") << "x"; }
        settings::Store store(path);
        CHECK(store.saveError().empty());
        CHECK(store.change([](AppConfig& c) { c.lastModelId = "model_c"; }));
        CHECK(store.get().lastModelId == "model_c" && !store.saveError().empty());
        // The reason names the step and the file, in words (the log's line):
        // not the stream's own "basic_ios::clear: iostream error".
        CHECK(store.saveError().starts_with("cannot open for writing " + blocked.string()));
        CHECK(store.saveError().find("basic_ios") == std::string::npos);
        CHECK(fileJson().at("lastModelId") != "model_c");
        CHECK(store.change([](AppConfig& c) { c.importDir = "files"; }));
        CHECK(!store.saveError().empty());

        fs::remove_all(blocked);
        // Nothing new to change: what was not written is written now.
        CHECK(!store.change([](AppConfig&) {}));
        CHECK(store.saveError().empty());
        CHECK(fileJson().at("lastModelId") == "model_c" && fileJson().at("importDir") == "files");
    }

    JsonFileIO::releaseBackup(file);
    fs::remove_all(dir);
}

// ── GPU memory: meter tip, level, "does it fit" ─────────────────────────────
void testGpuMemory() {
    using namespace gpu;
    const GpuMemory none;
    CHECK(!none.detected && none.freeMb() == 0);
    CHECK(usedFraction(none) == 0.0f && levelOf(none) == Level::Unknown);
    CHECK(meterTip(none) == "Graphics memory: not detected" && describe(none) == "not detected");
    CHECK(fits(none, 100) == Fit::Unknown);

    // The card of the dev box, as read on 2026-12-04.
    GpuMemory m{true, "NVIDIA GeForce RTX 4070 SUPER", 12282, 1105};
    CHECK(m.freeMb() == 11177);
    CHECK(meterTip(m) == "Graphics memory: 1.1 of 12.0 GB");
    CHECK(describe(m) == "NVIDIA GeForce RTX 4070 SUPER, 1.1 of 12.0 GB used (10.9 GB free)");
    CHECK(cardLine(m) == "NVIDIA GeForce RTX 4070 SUPER, 12.0 GB" && cardLine(none) == "No NVIDIA card detected");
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
        const std::int64_t kSd15ModelMb = modelfamily::of(ModelType::SD15).modelMb;
        const std::int64_t kSdxlModelMb = modelfamily::of(ModelType::SDXL).modelMb;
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

    // The card already in use before a run (gpu::busyCard): from 3 GB held by
    // other programs, and never without a reading.
    {
        GpuMemory card; card.detected = true; card.totalMb = 12282; card.name = "Card";
        card.usedMb = kBusyCardFromMb - 1; CHECK(!busyCard(card, false));
        CHECK(!busyCard(card, true));                      // a second window alone is no reason
        card.usedMb = kBusyCardFromMb;     CHECK(busyCard(card, false).has_value());
        card.usedMb = 10035;
        const auto busy = busyCard(card, false);
        CHECK(busy && busy->title == "The graphics card is already in use");
        CHECK(busy && busy->text == "9.8 of 12.0 GB are taken by other programs.\nThis run may be slow or fail.");
        CHECK(busy && busy->logLine.find("9.8 of 12.0 GB used") != std::string::npos);
        const auto second = busyCard(card, true);
        CHECK(second && second->text == "9.8 of 12.0 GB are taken by other programs. "
                                        "Another Image Generator is running.\nThis run may be slow or fail.");
        CHECK(!busyCard(GpuMemory{}, true));               // no card detected: nothing to go by
        card.detected = false;             CHECK(!busyCard(card, false));
    }

    // The question of the hires mode "Upscaler" (upscale::hiresFitQuestion):
    // asked only when the upscaler is not expected to fit beside the model.
    {
        using upscale::HiresRoute;
        GpuMemory card; card.detected = true; card.totalMb = 12282; card.usedMb = 11000;
        upscale::UpscalerInfo up;
        up.name = "RealESRGAN x4plus"; up.vramMb = 2300;
        CHECK(!upscale::hiresFitQuestion(card, 900, ModelType::SD15, up));    // fits
        CHECK(!upscale::hiresFitQuestion(card, 3970, ModelType::SD15, up));   // just
        CHECK(!upscale::hiresFitQuestion(GpuMemory{}, 0, ModelType::SDXL, up));   // no card detected
        upscale::UpscalerInfo unknown = up; unknown.vramMb = 0;
        CHECK(!upscale::hiresFitQuestion(card, 0, ModelType::SDXL, unknown));     // no memory figure
        const auto q = upscale::hiresFitQuestion(card, 0, ModelType::SDXL, up);
        CHECK(q.has_value());
        if (q) {
            CHECK(q->title == "The upscaler may not fit on the graphics card");
            CHECK(q->text.rfind("RealESRGAN x4plus needs about 2.2 GB next to the image model (about 11.2 GB). "
                                "The card has 12.0 GB.\n", 0) == 0);
            CHECK(q->logLine == "Hires upscaler not expected to fit on the GPU: card 12.0 GB, other programs 0.0 GB, "
                                "model 11.2 GB, upscaler 2.2 GB - asking");
            CHECK(q->answers.size() == 3 && q->answers[0].primary && !q->answers[1].primary && !q->answers[2].primary);
            if (q->answers.size() == 3) {
                CHECK(q->answers[0].route == HiresRoute::Cpu && q->answers[0].label == "Upscaler on the processor");
                CHECK(q->answers[1].route == HiresRoute::Pixel && q->answers[2].route == HiresRoute::Cancel);
            }
        }
        // What other programs hold is said, and a negative reading counts as none.
        const auto shared = upscale::hiresFitQuestion(card, 3971, ModelType::SD15, up);
        CHECK(shared && shared->text.find("The card has 12.0 GB, 3.9 GB of it used by other programs.") != std::string::npos);
        const auto negative = upscale::hiresFitQuestion(card, -50, ModelType::SDXL, up);
        CHECK(negative && negative->text.find("The card has 12.0 GB.\n") != std::string::npos);
    }

    // An Edit's starting strength (edit::startStrength): the panel's, the middle at an end.
    CHECK(edit::startStrength(0.35f) == 0.35f && edit::startStrength(0.99f) == 0.99f);
    CHECK(edit::startStrength(0.0f) == 0.5f && edit::startStrength(1.0f) == 0.5f
          && edit::startStrength(-0.2f) == 0.5f && edit::startStrength(1.5f) == 0.5f);

    // A detected card with no total is treated as not detected.
    const GpuMemory odd{true, "x", 0, 0};
    CHECK(levelOf(odd) == Level::Unknown && fits(odd, 1) == Fit::Unknown
          && meterTip(odd) == "Graphics memory: not detected");
    // No name: the description still reads.
    CHECK(describe(GpuMemory{true, "", 2048, 1024}) == "GPU, 1.0 of 2.0 GB used (1.0 GB free)");
}

// ── Upscaler: description files and tiling ───────────────────────────────────
void testUpscalePlan(const fs::path& tmp) {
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
    write(dir / "b_full.safetensors", "x");
    write(dir / "b_full.json", R"({
        "name": "Full one", "description": "général, lent", "tags": ["photo", 3, "general"],
        "scale": 2, "tile": 128, "overlap": 8, "vramMb": 900, "source": "somewhere", "license": "BSD-3-Clause"
    })");
    write(dir / "a_bare.SAFETENSORS", "x");          // no description file
    write(dir / "b_full.onnx", "x");                 // the ONNX path's file beside one: not an upscaler of its own
    write(dir / "old.pth", "x");                     // a pickle: never listed
    write(dir / "c_bad.safetensors", "x");
    write(dir / "c_bad.json", R"({"name": 5, "scale": 40, "tile": 3, "overlap": 9000, "tags": "photo"})");
    write(dir / "d_garbage.safetensors", "x");
    write(dir / "d_garbage.json", "{ not json");
    write(dir / "notes.txt", "x");                   // not a model
    write(dir / "orphan.json", "{}");                // a description without a model
    write(dir / "sub" / "nested.safetensors", "x");         // not scanned

    const auto list = scan(dir);
    CHECK(list.size() == 4);
    if (list.size() == 4) {
        CHECK(list[0].id == "a_bare" && list[0].name == "a_bare" && list[0].description.empty());
        CHECK(list[0].scale == 4 && list[0].tile == 256 && list[0].overlap == 16 && list[0].tags.empty());
        CHECK(fs::path(list[0].path).filename() == "a_bare.SAFETENSORS");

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
            const UpscalerInfo u = describe(shipped / (std::string(id) + ".safetensors"));
            if (!u.description.empty() && !u.tags.empty() && u.name != u.id && u.scale == 4
                && u.vramMb > 0 && !u.source.empty() && !u.license.empty())
                ++found;
        }
        CHECK(found == 3);
    }
}

void testModelConfig(const fs::path& tmp) {
    const fs::path dir = tmp / "model_cfg";
    fs::create_directories(dir);
    const auto write = [&](const std::string& body) { std::ofstream(dir / "model.json") << body; };
    // The config, or its failure thrown.
    const auto load  = [&] { return sd::loadModelConfig(dir.string()).orThrow(); };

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

    // The format: an ONNX export names none; the conversion's says 2 (the
    // pipeline refuses it until the engine runs); not a number is refused.
    CHECK(load().format == 1);
    write(R"({"format": 2, "type": "sdxl", "capabilities": {}})");
    CHECK(load().format == 2 && load().type == ModelType::SDXL);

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
                            R"({"type": "sdxl", "capabilities": {"hires_capable": "yes"}})",
                            R"({"type": "sdxl", "format": "2"})"}) {
        write(bad);
        std::string msg;
        try { load(); } catch (const std::exception& e) { msg = e.what(); }
        CHECK(msg.find("model.json") != std::string::npos);
    }
}
