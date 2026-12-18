#include "TestSupport.hpp"

#include "import/ImportedModelRegistry.hpp"
#include "models/ModelSelection.hpp"
#include "models/ModelsPage.hpp"

#include <fstream>
#include <nlohmann/json.hpp>

#include <string>
#include <vector>

// The model list of Create (models::Selection): which model is
// selected after each kind of change, and whether the model's defaults apply
// (docs/ui.md, "Create").
void testModelSelection(const fs::path& tmp) {
    using models::By;
    const auto model = [](const char* id, const char* arch = "sd15") {
        ImportedModel m;
        m.id = id;
        m.name = std::string("Name of ") + id;
        m.arch = arch;
        m.onnxPath = fs::path("models") / id;
        return m;
    };
    const auto idOf = [](const models::Selection& s) { return s.current() ? s.current()->id : std::string("none"); };

    // An entry of the list: its display name is the registry's, its family the arch's.
    {
        ImportedModel m = model("xl", "sdxl");
        m.capabilities.hiresCapable = true;
        const std::optional<models::Entry> xl = models::entryOf(m);
        CHECK(xl.has_value());
        if (xl) {
            CHECK(xl->id == "xl" && xl->displayName == "Name of xl" && xl->type == ModelType::SDXL);
            CHECK(xl->path == (fs::path("models") / "xl").string() && xl->capabilities.hiresCapable);
        }
        const std::optional<models::Entry> sd15 = models::entryOf(model("a", "sd15"));
        CHECK(sd15 && sd15->type == ModelType::SD15);
        // An arch that is not a family the app runs: no entry, never SD 1.5.
        CHECK(!models::entryOf(model("a", "flux2")) && !models::entryOf(model("a", ""))
              && !models::entryOf(model("a", "SDXL")));
    }

    // A model of an unknown family is not in the list: it cannot be selected or
    // come back from the last session, and is given apart with what the registry says.
    {
        models::Selection s;
        ImportedModel unnamed = model("bare", "");
        unnamed.name.clear();
        const models::Change c = s.refill({model("future", "flux2"), model("a"), unnamed, model("b", "sdxl")}, {}, "future");
        CHECK(c.changed && idOf(s) == "a" && s.index() == 0);
        CHECK(s.list().size() == 2 && s.list()[1].id == "b");
        CHECK((s.unknownFamily() == std::vector<models::UnknownFamily>{{"Name of future", "flux2"}, {"bare", ""}}));
        CHECK(!s.find("future") && !s.select("future", By::Hand).changed);
        s.refill({model("a")}, {}, "");
        CHECK(s.unknownFamily().empty());
        models::Selection only;
        only.refill({model("future", "flux2")}, {}, "future");
        CHECK(!only.current() && only.index() == -1 && only.unknownFamily().size() == 1);
    }

    // The family table: one parse of an id, which refuses what it does not know,
    // and each family's own figures.
    {
        CHECK(modelfamily::fromId("sd15") == ModelType::SD15 && modelfamily::fromId("sdxl") == ModelType::SDXL);
        CHECK(!modelfamily::fromId("") && !modelfamily::fromId("SDXL") && !modelfamily::fromId("sdxl ")
              && !modelfamily::fromId("sd1.5") && !modelfamily::fromId("flux2"));
        for (const ModelFamily* family : modelfamily::kAll) {
            CHECK(&modelfamily::of(family->type) == family);
            CHECK(modelfamily::fromId(family->id) == family->type);
            // A size the family offers by name can be run as it is.
            CHECK(family->nativeSide >= family->minSide && family->nativeSide <= family->maxSide);
            for (const ModelFamily::Named& size : family->namedSizes)
                CHECK(size.w >= family->minSide && size.h >= family->minSide && size.w <= family->maxSide
                      && size.h <= family->maxSide
                      && static_cast<long long>(size.w) * size.h <= family->maxPixels);
            CHECK(family->hiresSliderEnd > 1.0f && family->modelMb > 0 && family->vaeScalingFactor > 0.0f);
        }
        const ModelFamily& sd15 = modelfamily::of(ModelType::SD15);
        const ModelFamily& sdxl = modelfamily::of(ModelType::SDXL);
        CHECK(std::string(sd15.name) == "SD 1.5" && std::string(sdxl.name) == "SDXL");
        CHECK(sd15.nativeSide == 512 && sdxl.nativeSide == 1024);
        CHECK(sd15.vaeScalingFactor == 0.18215f && sdxl.vaeScalingFactor == 0.13025f);
        CHECK(sd15.hiresScaleCeiling == 0.0f && sd15.hiresMaxPixels == 0 && sd15.hiresSliderEnd == 2.0f);
        CHECK(sdxl.hiresScaleCeiling == 1.5f && sdxl.hiresMaxPixels == 1536LL * 1536);
        CHECK(sd15.modelMb == 5500 && sdxl.modelMb == 11500);
        CHECK(!sd15.trainable && sdxl.trainable);
    }

    // Nothing in the list: nothing selected; the first fill still applies the defaults.
    {
        models::Selection s;
        CHECK(!s.current() && s.index() == -1);
        const models::Change c = s.refill({}, {}, "a");
        CHECK(!c.changed && c.applyDefaults && !s.current() && s.index() == -1);
        CHECK(!s.select("a", By::Hand).changed && !s.selectIndex(0, By::Hand).changed);
    }

    // The first fill comes back on the model of the last session, the defaults apply.
    {
        models::Selection s;
        const models::Change c = s.refill({model("new"), model("mid"), model("old")}, {"Gone"}, "mid");
        CHECK(c.changed && c.applyDefaults && !c.familyBefore);
        CHECK(idOf(s) == "mid" && s.index() == 1);
        CHECK(s.list().size() == 3 && s.list()[0].id == "new");   // in the order given: newest first
        CHECK(s.unavailable() == std::vector<std::string>{"Gone"});
    }
    // ... and on the first (the newest) when that model is not there any more.
    {
        models::Selection s;
        CHECK(s.refill({model("new"), model("old")}, {}, "deleted").applyDefaults);
        CHECK(idOf(s) == "new");
        models::Selection none;
        none.refill({model("new"), model("old")}, {}, "");
        CHECK(idOf(none) == "new");
    }

    // The list read again (a Settings save, an import): the model is kept by id,
    // wherever it now is, and nothing applies.
    {
        models::Selection s;
        s.refill({model("a"), model("b")}, {}, "b");
        const models::Change c = s.refill({model("c"), model("a"), model("b")}, {}, "a");
        CHECK(!c.changed && !c.applyDefaults);
        CHECK(idOf(s) == "b" && s.index() == 2);
        CHECK(s.unavailable().empty());
    }
    // The selected model gone: the first of the list, not the last session's,
    // and the defaults apply (no family of before: not a change by hand).
    {
        models::Selection s;
        s.refill({model("a"), model("b", "sdxl")}, {}, "b");
        const models::Change c = s.refill({model("a"), model("c")}, {"Name of b"}, "c");
        CHECK(c.changed && c.applyDefaults && !c.familyBefore);
        CHECK(idOf(s) == "a");
        CHECK(s.unavailable() == std::vector<std::string>{"Name of b"});
    }
    // An empty list, then a first import: as a first fill (the last session's model).
    {
        models::Selection s;
        s.refill({}, {}, "b");
        const models::Change c = s.refill({model("a"), model("b")}, {}, "b");
        CHECK(c.changed && c.applyDefaults);
        CHECK(idOf(s) == "b");
    }

    // By hand (the list, Try it): the defaults apply, with the family of before.
    {
        models::Selection s;
        s.refill({model("a", "sd15"), model("b", "sdxl")}, {}, "a");
        models::Change c = s.selectIndex(1, By::Hand);
        CHECK(c.changed && c.applyDefaults && c.familyBefore == ModelType::SD15);
        CHECK(idOf(s) == "b");
        c = s.select("a", By::Hand);
        CHECK(c.changed && c.applyDefaults && c.familyBefore == ModelType::SDXL && idOf(s) == "a");
        // The model already selected, an unknown id or index: nothing.
        c = s.select("a", By::Hand);
        CHECK(!c.changed && !c.applyDefaults);
        CHECK(!s.select("zzz", By::Hand).changed && idOf(s) == "a");
        CHECK(!s.selectIndex(2, By::Hand).changed && !s.selectIndex(-1, By::Hand).changed);
        CHECK(idOf(s) == "a");
    }
    // A restore (Open in Create): selected, the values it brings stay.
    {
        models::Selection s;
        s.refill({model("a"), model("b")}, {}, "a");
        models::Change c = s.select("b", By::Restore);
        CHECK(c.changed && !c.applyDefaults && !c.familyBefore && idOf(s) == "b");
        c = s.selectIndex(0, By::Restore);
        CHECK(c.changed && !c.applyDefaults && idOf(s) == "a");
        CHECK(!s.select("not installed", By::Restore).changed && idOf(s) == "a");
    }

    // find(): by id only.
    {
        models::Selection s;
        s.refill({model("a"), model("b")}, {}, "");
        CHECK(s.find("b") && s.find("b")->displayName == "Name of b");
        CHECK(!s.find("Name of b") && !s.find(""));
    }

    // From the registry file: newest first, the missing models named.
    {
        const fs::path dir = tmp / "model_selection";
        for (const char* id : {"old", "new"}) {
            fs::create_directories(dir / id);
            std::ofstream(dir / id / "model.json") << R"({"format":2,"capabilities":{}})";
        }
        nlohmann::json j;
        j["models"] = nlohmann::json::array({
            {{"id", "old"}, {"name", "Old one"}, {"arch", "sd15"}, {"onnxPath", (dir / "old").string()},
             {"importedAt", "2026-07-07T12:10:12Z"}},
            {{"id", "gone"}, {"name", "Gone one"}, {"arch", "sdxl"}, {"onnxPath", (dir / "gone").string()}},
            {{"id", "new"}, {"name", "New one"}, {"arch", "sdxl"}, {"onnxPath", (dir / "new").string()},
             {"importedAt", "2026-12-01T19:05:12Z"}},
        });
        { std::ofstream(dir / "registry.json") << j.dump(); }
        const ImportedModelRegistry registry(dir / "registry.json");
        models::Selection s;
        const models::Change c = s.refill(registry, "");
        CHECK(c.applyDefaults);
        CHECK(s.list().size() == 2 && s.list()[0].id == "new" && s.list()[1].id == "old");
        CHECK(idOf(s) == "new" && s.current()->type == ModelType::SDXL);
        CHECK(s.unavailable() == std::vector<std::string>{"Gone one"});
    }
}

void testModelsPage(const fs::path& tmp) {
    using models_page::Card;

    // Forget: only a model whose folder is missing, its line gone from the
    // file, the others kept, nothing on disk touched.
    {
        const fs::path regPath = tmp / "registry.json";
        const fs::path here    = tmp / "here";
        fs::create_directories(here);
        { std::ofstream(here / "model.json") << R"({"format":2,"capabilities":{}})"; }
        nlohmann::json j;
        j["models"] = nlohmann::json::array({
            {{"id", "here"}, {"name", "Here"}, {"arch", "sd15"}, {"onnxPath", here.string()}},
            {{"id", "gone"}, {"name", "Gone"}, {"arch", "sdxl"}, {"onnxPath", (tmp / "gone").string()}},
            {{"id", "gone2"}, {"name", "Gone too"}, {"arch", "sdxl"}, {"onnxPath", (tmp / "gone2").string()}},
        });
        { std::ofstream(regPath) << j.dump(); }
        ImportedModelRegistry reg(regPath);
        CHECK(!reg.forget("here"));      // there: never forgotten
        CHECK(!reg.forget("nobody"));
        CHECK(reg.forget("gone"));
        CHECK(!reg.forget("gone"));      // once
        CHECK(reg.missing().size() == 1 && reg.missing()[0].id == "gone2");
        const ImportedModelRegistry again(regPath);
        CHECK(again.exists("here") && again.missing().size() == 1 && again.missing()[0].id == "gone2");
        CHECK(fs::is_directory(here));
    }

    // The checkpoints: newest first, then those missing; one of a family the
    // app does not run is faint, with why.
    {
        ImportedModel a;
        a.id = "a"; a.name = "Alpha"; a.arch = "sdxl"; a.importedAt = "2026-12-14T10:00:00Z";
        a.capabilities.vaeEncoderAvailable = true; a.capabilities.loraCompatible = true;
        a.capabilities.hiresCapable = false;
        ImportedModel b;
        b.id = "b"; b.arch = "flux2";
        const std::vector<MissingModel> missing{{"c", "Gamma", tmp / "c"}};
        const std::vector<Card> cards = models_page::checkpoints({a, b}, missing, "a");
        CHECK(cards.size() == 3);
        if (cards.size() == 3) {
            CHECK(cards[0].id == "a" && cards[0].name == "Alpha" && cards[0].inUse && !cards[0].faint);
            CHECK(cards[0].kind == "SDXL · imported 2026-12-14");
            CHECK(cards[0].about == "Takes an image to start from, LoRAs. Not other sizes than its own.");
            CHECK(cards[0].whyNot == "In use in Create." && !cards[0].forget);
            CHECK(cards[1].name == "b" && cards[1].faint && !cards[1].whyNot.empty() && !cards[1].inUse);
            CHECK(cards[1].kind == "flux2" && !cards[1].forget);
            CHECK(cards[2].id == "c" && cards[2].faint && cards[2].forget && cards[2].kind == "Not found");
            CHECK(cards[2].about.find((tmp / "c").string()) != std::string::npos);
        }
        CHECK(models_page::checkpoints({a}, {}, "")[0].inUse == false);

        // One of before the engine: after the models, before the missing;
        // faint, with what to do, and no Forget (its folder is there).
        const std::vector<MissingModel> outdated{{"d", "Delta", tmp / "d"}};
        const std::vector<Card> withOld = models_page::checkpoints({a}, missing, "a", outdated);
        CHECK(withOld.size() == 3);
        if (withOld.size() == 3) {
            CHECK(withOld[1].id == "d" && withOld[1].name == "Delta" && withOld[1].faint && !withOld[1].forget);
            CHECK(withOld[1].kind == "Imported by an earlier version" && !withOld[1].inUse);
            CHECK(withOld[1].about.find("Import its file again") != std::string::npos);
            CHECK(withOld[1].whyNot == "Import its file again first.");
            CHECK(withOld[2].id == "c" && withOld[2].forget);
        }
    }

    // The day of an import.
    CHECK(models_page::dayOf("2026-12-14T10:00:00Z") == "2026-12-14");
    CHECK(models_page::dayOf("").empty() && models_page::dayOf("yesterday at noon").empty());

    // The LoRAs: one of the model's family, of the other, of no family
    // written, one in use; without a model; a model that takes none.
    {
        lora_catalog::Catalog catalog;
        catalog.loras.push_back({"/l/kael_tw.safetensors", lora_catalog::Family::Sdxl,
                                 {true, true, {{"kael", 0}, {"travel cloak", 0}}}});
        catalog.loras.push_back({"/l/detail.safetensors", lora_catalog::Family::Sd15, {}});
        catalog.loras.push_back({"/l/plain.safetensors", lora_catalog::Family::Unknown,
                                 {false, false, {{"1girl", 30}}}});
        catalog.loras.push_back({"/l/used.safetensors", lora_catalog::Family::Sdxl, {}});
        catalog.skipped.push_back({"big.safetensors", "a checkpoint, not a LoRA"});
        models::Entry xl;
        xl.id = "xl"; xl.type = ModelType::SDXL; xl.capabilities.loraCompatible = true;
        const std::vector<Card> cards = models_page::loras(catalog, &xl, {"used.safetensors"});
        CHECK(cards.size() == 4);
        if (cards.size() == 4) {
            CHECK(cards[0].id == "kael_tw.safetensors" && cards[0].name == "kael_tw" && cards[0].kind == "SDXL");
            CHECK(cards[0].about == "Called with: kael, travel cloak" && cards[0].whyNot.empty());
            CHECK(cards[1].whyNot == "For SD 1.5 models; the model of Create is SDXL.");
            CHECK(cards[2].whyNot.empty() && cards[2].kind == "Family not written in the file");
            CHECK(cards[2].about == "Tags of its training images: 1girl");
            CHECK(cards[3].inUse && cards[3].whyNot == "In use in Create.");
        }
        CHECK(models_page::loras(catalog, nullptr, {})[0].whyNot == "No model in Create yet.");
        models::Entry none = xl;
        none.capabilities.loraCompatible = false;
        CHECK(models_page::loras(catalog, &none, {})[0].whyNot == "The model of Create takes no LoRA.");
        const std::vector<Card> left = models_page::skippedLoras(catalog);
        CHECK(left.size() == 1 && left[0].name == "big.safetensors" && left[0].faint
              && left[0].about == "a checkpoint, not a LoRA");
    }

    // The upscalers: the one of the settings in use; an unknown id, the one
    // a run takes (upscale::select).
    {
        upscale::UpscalerInfo one;
        one.id = "one"; one.name = "One"; one.scale = 4; one.tags = {"photo", "general"}; one.description = "Sharp.";
        upscale::UpscalerInfo two;
        two.id = "two"; two.name = "Two"; two.scale = 2;
        const std::vector<Card> cards = models_page::upscalers({one, two}, "two");
        CHECK(cards.size() == 2 && !cards[0].inUse && cards[1].inUse && !cards[1].whyNot.empty());
        CHECK(cards[0].kind == "\xc3\x97" "4 · photo, general" && cards[0].about == "Sharp." && cards[0].whyNot.empty());
        CHECK(cards[1].kind == "\xc3\x97" "2");
        const std::vector<upscale::UpscalerInfo> both{one, two};
        const upscale::UpscalerInfo* taken = upscale::select(both, "nothing");
        const std::vector<Card> unknown = models_page::upscalers(both, "nothing");
        CHECK(taken && unknown[0].inUse == (taken->id == "one") && unknown[1].inUse == (taken->id == "two"));
    }

    // The guides and the detectors: what each reads.
    {
        controlnet::Entry pose;
        pose.id = "control_v11p_sd15_openpose"; pose.name = "openpose"; pose.type = ModelType::SD15;
        pose.reads = controlnet::Reads::Pose;
        controlnet::Entry other;
        other.id = "mine"; other.name = "mine"; other.type = ModelType::SDXL;
        const std::vector<Card> guides = models_page::guides({pose, other});
        CHECK(guides.size() == 2 && guides[0].kind == "SD 1.5 · reads a pose" && guides[0].whyNot.empty());
        CHECK(guides[1].kind == "SDXL · reads an image as it is");
        detect::DetectorInfo depth;
        depth.id = "depth"; depth.name = "Depth Anything"; depth.task = detect::Task::Depth;
        depth.description = "Near and far.";
        const std::vector<Card> found = models_page::detectors({depth});
        CHECK(found.size() == 1 && found[0].kind == "Reads a depth" && found[0].about == "Near and far.");
    }
}
