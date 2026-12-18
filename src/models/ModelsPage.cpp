#include "ModelsPage.hpp"

#include "../family/ModelFamily.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>

namespace models_page {

namespace {

std::string joined(const std::vector<std::string>& parts, const char* between) {
    std::string out;
    for (const std::string& part : parts) out += (out.empty() ? "" : between) + part;
    return out;
}

// What a model's files allow, as a sentence.
std::string allows(const ModelCapabilities& c) {
    std::vector<std::string> can;
    std::vector<std::string> cannot;
    (c.vaeEncoderAvailable ? can : cannot).push_back("an image to start from");
    (c.loraCompatible ? can : cannot).push_back("LoRAs");
    (c.hiresCapable ? can : cannot).push_back("other sizes than its own");
    std::string text;
    if (!can.empty()) text = "Takes " + joined(can, ", ") + ".";
    if (!cannot.empty()) text += std::string(text.empty() ? "" : " ") + "Not " + joined(cannot, ", ") + ".";
    return text;
}

const char* familyName(lora_catalog::Family family) {
    switch (family) {
        case lora_catalog::Family::Sd15: return modelfamily::of(ModelType::SD15).name;
        case lora_catalog::Family::Sdxl: return modelfamily::of(ModelType::SDXL).name;
        case lora_catalog::Family::Unknown: break;
    }
    return "";
}

const char* readsText(controlnet::Reads reads) {
    switch (reads) {
        case controlnet::Reads::Edges: return "reads edges";
        case controlnet::Reads::Pose:  return "reads a pose";
        case controlnet::Reads::Depth: return "reads a depth";
        case controlnet::Reads::Unknown: break;
    }
    return "reads an image as it is";
}

}  // namespace

std::string dayOf(const std::string& iso) {
    if (iso.size() < 10 || iso[4] != '-' || iso[7] != '-') return {};
    for (const int i : {0, 1, 2, 3, 5, 6, 8, 9})
        if (!std::isdigit(static_cast<unsigned char>(iso[static_cast<std::size_t>(i)]))) return {};
    return iso.substr(0, 10);
}

std::vector<Card> checkpoints(const std::vector<ImportedModel>& newestFirst, const std::vector<MissingModel>& missing,
                              const std::string& currentId, const std::vector<MissingModel>& outdated) {
    std::vector<Card> cards;
    for (const ImportedModel& model : newestFirst) {
        Card card;
        card.id   = model.id;
        card.name = model.name.empty() ? model.id : model.name;
        const std::string day = dayOf(model.importedAt);
        const std::optional<ModelType> type = modelfamily::fromId(model.arch);
        if (!type) {
            card.kind   = model.arch.empty() ? std::string("No family given") : model.arch;
            card.about  = "This version of the app does not run " + (model.arch.empty() ? std::string("it") : card.kind + " models") + ".";
            card.whyNot = "This version of the app does not run it.";
            card.faint  = true;
        } else {
            card.kind  = std::string(modelfamily::of(*type).name) + (day.empty() ? "" : " · imported " + day);
            card.about = allows(model.capabilities);
            card.inUse = model.id == currentId;
            if (card.inUse) card.whyNot = "In use in Create.";
        }
        cards.push_back(std::move(card));
    }
    for (const MissingModel& old : outdated) {
        Card card;
        card.id     = old.id;
        card.name   = old.name.empty() ? old.id : old.name;
        card.kind   = "Imported by an earlier version";
        card.about  = "This version of the app reads models in another form. Import its file again "
                      "(Import a model\xe2\x80\xa6): it keeps its name and replaces this one.";
        card.whyNot = "Import its file again first.";
        card.faint  = true;
        cards.push_back(std::move(card));
    }
    for (const MissingModel& gone : missing) {
        Card card;
        card.id     = gone.id;
        card.name   = gone.name.empty() ? gone.id : gone.name;
        card.kind   = "Not found";
        card.about  = "Its folder is not there: " + gone.path.string()
                    + ". Forget takes it out of the list; nothing on disk is touched.";
        card.whyNot = "Its folder is not there.";
        card.faint  = true;
        card.forget = true;
        cards.push_back(std::move(card));
    }
    return cards;
}

std::vector<Card> loras(const lora_catalog::Catalog& catalog, const models::Entry* current,
                        const std::vector<std::string>& usedFiles) {
    std::vector<Card> cards;
    for (const lora_catalog::Entry& entry : catalog.loras) {
        const std::filesystem::path file(entry.path);
        Card card;
        card.id   = file.filename().string();
        card.name = file.stem().string();
        const std::string family = familyName(entry.family);
        card.kind = family.empty() ? std::string("Family not written in the file") : family;
        std::vector<std::string> words;
        words.reserve(entry.words.words.size());
        for (const lora_catalog::Word& w : entry.words.words) words.push_back(w.text);
        if (!words.empty())
            card.about = (entry.words.exact ? "Called with: " : "Tags of its training images: ") + joined(words, ", ");
        card.inUse = lora_catalog::findByName(usedFiles, card.id) >= 0;
        if (!current)
            card.whyNot = "No model in Create yet.";
        else if (!current->capabilities.loraCompatible)
            card.whyNot = "The model of Create takes no LoRA.";
        else if (card.inUse)
            card.whyNot = "In use in Create.";
        else if (entry.family != lora_catalog::Family::Unknown
                 && entry.family != lora_catalog::familyOf(current->type))
            card.whyNot = "For " + family + " models; the model of Create is "
                        + modelfamily::of(current->type).name + ".";
        cards.push_back(std::move(card));
    }
    return cards;
}

std::vector<Card> skippedLoras(const lora_catalog::Catalog& catalog) {
    std::vector<Card> cards;
    for (const lora_catalog::Skipped& skipped : catalog.skipped) {
        Card card;
        card.id     = skipped.file;
        card.name   = skipped.file;
        card.kind   = "Not in the list";
        card.about  = skipped.reason;
        card.whyNot = "Not a LoRA the app can use.";
        card.faint  = true;
        cards.push_back(std::move(card));
    }
    return cards;
}

std::vector<Card> guides(const std::vector<controlnet::Entry>& entries) {
    std::vector<Card> cards;
    for (const controlnet::Entry& entry : entries) {
        Card card;
        card.id    = entry.id;
        card.name  = entry.name;
        card.kind  = std::string(modelfamily::of(entry.type).name) + " · " + readsText(entry.reads);
        card.about = entry.id;
        cards.push_back(std::move(card));
    }
    return cards;
}

std::vector<Card> detectors(const std::vector<detect::DetectorInfo>& list) {
    std::vector<Card> cards;
    for (const detect::DetectorInfo& d : list) {
        Card card;
        card.id    = d.id;
        card.name  = d.name;
        card.kind  = d.task == detect::Task::Pose ? "Reads a pose" : "Reads a depth";
        card.about = d.description;
        cards.push_back(std::move(card));
    }
    return cards;
}

std::vector<Card> upscalers(const std::vector<upscale::UpscalerInfo>& list, const std::string& chosenId) {
    const upscale::UpscalerInfo* inUse = upscale::select(list, chosenId);
    std::vector<Card> cards;
    for (const upscale::UpscalerInfo& u : list) {
        Card card;
        card.id    = u.id;
        card.name  = u.name;
        card.kind  = "\xc3\x97" + std::to_string(u.scale) + (u.tags.empty() ? "" : " · " + joined(u.tags, ", "));
        card.about = u.description;
        card.inUse = &u == inUse;
        if (card.inUse) card.whyNot = "In use.";
        cards.push_back(std::move(card));
    }
    return cards;
}

}  // namespace models_page
