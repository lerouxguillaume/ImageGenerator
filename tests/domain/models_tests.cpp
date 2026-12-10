#include "TestSupport.hpp"

#include "import/ImportedModelRegistry.hpp"
#include "models/ModelSelection.hpp"

#include <nlohmann/json.hpp>

#include <string>
#include <vector>

// The model list of the Generate screen (models::Selection): which model is
// selected after each kind of change, and whether the model's defaults apply
// (docs/ui.md, the rail).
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
        const models::Entry e = models::entryOf(m);
        CHECK(e.id == "xl" && e.displayName == "Name of xl" && e.type == ModelType::SDXL);
        CHECK(e.path == (fs::path("models") / "xl").string() && e.capabilities.hiresCapable);
        CHECK(models::entryOf(model("a", "sd15")).type == ModelType::SD15);
        CHECK(models::entryOf(model("a", "other")).type == ModelType::SD15);   // until R13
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
    // A restore (a preset, Reuse): selected, the values it brings stay.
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
        fs::create_directories(dir / "old");
        fs::create_directories(dir / "new");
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
