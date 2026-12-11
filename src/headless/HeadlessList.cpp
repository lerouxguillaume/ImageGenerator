#include "HeadlessList.hpp"

#include "BadCommandLine.hpp"
#include "CommandLine.hpp"
#include "CommandSettings.hpp"
#include "HeadlessArgs.hpp"
#include "ListOutput.hpp"
#include "../import/ImportedModelRegistry.hpp"
#include "../import/ModelStore.hpp"
#include "../platform/ExecutablePath.hpp"
#include "../platform/AtomicFile.hpp"
#include "../presets/PresetManager.hpp"

#include <algorithm>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace headless;

int runList(int argc, char** argv) {
    namespace fs = std::filesystem;
    const std::string what = operandOf(argc, argv);
    if (std::find(std::begin(listing::kLists), std::end(listing::kLists), what) == std::end(listing::kLists))
        throw BadCommandLine("list is followed by one of: " + listing::listNames());
    requireAtMostOnce(argc, argv, "--json", "the list is written once");
    const Settings settings = readSettings(argc, argv);
    std::cout << settingsLine(settings) << "\n";

    listing::Json document;
    fs::path      from;   // the file or the folder the list is read from
    if (what == "models") {
        from = model_store::registryPath();
        // No list yet (nothing was imported) is an empty list; one that
        // cannot be read stops the command.
        std::error_code ec;
        if (fs::exists(from, ec)) {
            const ImportedModelRegistry registry(from);
            if (registry.unreadable())
                throw BadCommandLine("the model list cannot be read: " + from.string());
            document = listing::models(registry.list(), registry.missing());
        } else {
            document = listing::models({});
        }
    } else if (what == "loras") {
        from     = folderOf(argc, argv, "--loras-dir", settings.config.loraBaseDir);
        document = listing::loras(lora_catalog::scan(from));
    } else if (what == "controlnets") {
        from     = folderOf(argc, argv, "--controlnets-dir", settings.config.controlnetDir);
        document = listing::controlNets(controlnet::scan(from));
    } else if (what == "upscalers") {
        from     = folderOf(argc, argv, "--upscalers-dir", settings.config.upscalerDir);
        document = listing::upscalers(upscale::scan(from), settings.config.upscalerId);
    } else if (what == "detectors") {
        from     = folderOf(argc, argv, "--detectors-dir", settings.config.detectorDir);
        document = listing::detectors(detect::scan(from));
    } else {
        requireAtMostOnce(argc, argv, "--presets", "the presets are one file");
        from = argValue(argc, argv, "--presets", platform::appPath("presets.json").c_str());
        std::vector<Preset> presets;
        std::error_code     ec;
        if (fs::exists(from, ec)) {
            auto read = PresetManager::read(from.string());
            if (!read) throw BadCommandLine("the presets cannot be read (not a JSON array): " + from.string());
            presets = std::move(*read);
        }
        document = listing::presets(presets);
    }

    const std::size_t count = document.at("items").size();
    std::cout << "From: " << shownPath(from) << "\n"
              << what << ": " << count << "\n"
              << listing::lines(document, listing::kJsonOnly);

    if (const char* jsonFile = argValue(argc, argv, "--json")) {
        listing::Json whole;
        whole["list"] = what;
        whole["from"] = shownPath(from);
        for (auto& [key, value] : document.items()) whole[key] = std::move(value);
        if (!platform::writeFileAtomic(jsonFile, whole.dump(2) + "\n")) {
            std::cout << "list FAILED: " << jsonFile << " could not be written\n";
            return 1;
        }
        std::cout << "Written: " << shownPath(jsonFile) << "\n";
    }
    std::cout << "list OK\n";
    return 0;
}
