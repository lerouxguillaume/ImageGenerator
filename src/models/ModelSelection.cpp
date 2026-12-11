#include "ModelSelection.hpp"
#include "../family/ModelFamily.hpp"

#include <utility>

namespace models {

std::optional<Entry> entryOf(const ImportedModel& model) {
    const std::optional<ModelType> type = modelfamily::fromId(model.arch);
    if (!type) return std::nullopt;
    Entry entry;
    entry.id           = model.id;
    entry.displayName  = model.name;
    entry.path         = model.onnxPath.string();
    entry.type         = *type;
    entry.capabilities = model.capabilities;
    return entry;
}

Change Selection::refill(const ImportedModelRegistry& registry, const std::string& lastSessionId) {
    std::vector<std::string> missing;
    missing.reserve(registry.missing().size());
    for (const MissingModel& gone : registry.missing()) missing.push_back(gone.name);
    return refill(registry.listNewestFirst(), std::move(missing), lastSessionId);
}

Change Selection::refill(const std::vector<ImportedModel>& newestFirst, std::vector<std::string> missing,
                         const std::string& lastSessionId) {
    const std::string previousId = current() ? current()->id : std::string();
    entries_.clear();
    entries_.reserve(newestFirst.size());
    unknownFamily_.clear();
    for (const ImportedModel& model : newestFirst) {
        if (std::optional<Entry> entry = entryOf(model)) entries_.push_back(std::move(*entry));
        else unknownFamily_.push_back({model.name.empty() ? model.id : model.name, model.arch});
    }
    unavailable_ = std::move(missing);

    const auto indexOf = [this](const std::string& id) {
        for (int i = 0; i < static_cast<int>(entries_.size()); ++i)
            if (entries_[static_cast<std::size_t>(i)].id == id) return i;
        return -1;
    };
    // A Settings save or a new import must not jump back to the first model
    // and reset the steps and CFG.
    if (!previousId.empty()) {
        if (const int kept = indexOf(previousId); kept >= 0) {
            index_ = kept;
            return {};
        }
    }
    // The first fill comes back on the model of the last session; a selected
    // model that is gone does not (the first of the list is what is shown).
    int chosen = entries_.empty() ? -1 : 0;
    if (previousId.empty())
        if (const int last = indexOf(lastSessionId); last >= 0) chosen = last;
    index_ = chosen;
    Change change;
    change.changed       = (current() ? current()->id : std::string()) != previousId;
    change.applyDefaults = true;
    return change;
}

Change Selection::select(const std::string& id, By by) {
    const Entry* entry = find(id);
    return entry ? selectIndex(static_cast<int>(entry - entries_.data()), by) : Change{};
}

Change Selection::selectIndex(int index, By by) {
    if (index < 0 || index >= static_cast<int>(entries_.size()) || index == index_) return {};
    Change change;
    change.changed = true;
    if (by == By::Hand) {
        change.applyDefaults = true;
        if (const Entry* before = current()) change.familyBefore = before->type;
    }
    index_ = index;
    return change;
}

const Entry* Selection::current() const {
    return index_ >= 0 && index_ < static_cast<int>(entries_.size()) ? &entries_[static_cast<std::size_t>(index_)]
                                                                      : nullptr;
}

const Entry* Selection::find(const std::string& id) const {
    for (const Entry& entry : entries_)
        if (entry.id == id) return &entry;
    return nullptr;
}

} // namespace models
