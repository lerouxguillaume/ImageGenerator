#pragma once
// The model list of the Generate screen and which model is selected: read from
// the registry, kept by id when the list is read again, back on the model of
// the last session at the first open. Every change of the selection goes
// through here and says whether the model's defaults (steps, CFG) are to be
// applied: they are on a change by hand, never on a restore (a preset, Reuse),
// so that the values those bring are not overwritten (docs/ui.md, the rail).
// Headless, so the window and the tests share the rules.
#include "../import/ImportedModelRegistry.hpp"
#include "../enum/enums.hpp"
#include "../family/ModelFamily.hpp"

#include <optional>
#include <string>
#include <vector>

namespace models {

// One model of the list. Persisted references (presets, AppConfig's
// modelConfigs and lastModelId, a record's modelId) use `id`, never the
// display name.
struct Entry {
    std::string       id;           // stable id == folder name under models/imported/<id>/
    std::string       displayName;  // shown in the UI; only entryOf() sets it
    std::string       path;         // the model's ONNX folder
    ModelType         type = ModelType::SD15;
    ModelCapabilities capabilities;
};

// A registry entry as the list shows it; nothing when its arch is not a family
// the app runs (modelfamily::fromId): such a model is not in the list.
std::optional<Entry> entryOf(const ImportedModel& model);

// A registered model of a family the app does not run (a registry written by a
// newer version, or by hand): shown under the list, greyed, never selected.
struct UnknownFamily {
    std::string name;   // display name
    std::string arch;   // what the registry says
    bool operator==(const UnknownFamily&) const = default;
};

// Who asks for another model: by hand (the model list, Try it) the model's
// defaults apply; a restore (a preset, Reuse) brings its own values.
enum class By { Hand, Restore };

// What a call did to the selection.
struct Change {
    bool changed       = false;   // another model is selected than before the call
    bool applyDefaults = false;   // the model's steps and CFG go into the panel
    // The family of the model of before, on a change by hand only: what
    // imagesize::fitFamily needs to keep a named size across families.
    std::optional<ModelType> familyBefore;
};

class Selection {
public:
    // The list read again (at the start, after an import, a Settings save).
    // The selected model is kept when it is still there, and nothing applies.
    // Otherwise (the first fill, or the selected model is gone) the defaults
    // apply: at the first fill on `lastSessionId` when it is in the list,
    // else, as when the model is gone, on the first of the list (the newest).
    Change refill(const ImportedModelRegistry& registry, const std::string& lastSessionId);
    // The same, from the lists themselves (for the tests): `newestFirst` in
    // display order, `missing` the display names of registered models whose
    // folder is not there.
    Change refill(const std::vector<ImportedModel>& newestFirst, std::vector<std::string> missing,
                  const std::string& lastSessionId);

    // Selects the model of that id, or of that index of the list. An unknown
    // id or index, or the model already selected, changes nothing.
    Change select(const std::string& id, By by);
    Change selectIndex(int index, By by);

    const Entry* current() const;   // nullptr when the list is empty
    int          index() const { return index_; }   // -1 when the list is empty
    const Entry* find(const std::string& id) const;
    const std::vector<Entry>&       list() const { return entries_; }
    const std::vector<std::string>& unavailable() const { return unavailable_; }
    const std::vector<UnknownFamily>& unknownFamily() const { return unknownFamily_; }

private:
    std::vector<Entry>       entries_;
    std::vector<std::string> unavailable_;
    std::vector<UnknownFamily> unknownFamily_;
    int                      index_ = -1;
};

} // namespace models
