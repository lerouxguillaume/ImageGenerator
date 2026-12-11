#include "HeadlessDelete.hpp"

#include "BadCommandLine.hpp"
#include "CommandLine.hpp"
#include "CommandSettings.hpp"
#include "HeadlessArgs.hpp"
#include "../gallery/OutputGallery.hpp"
#include "../gallery/Trash.hpp"
#include "../managers/Logger.hpp"
#include "../platform/ExecutablePath.hpp"

#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace headless;

int runDelete(int argc, char** argv) {
    namespace fs = std::filesystem;
    const std::vector<std::string> files = argValues(argc, argv, {"--in"});
    const bool                     undo  = hasFlag(argc, argv, "--undo");
    if (undo && !files.empty()) throw BadCommandLine("--undo takes back the last deletion: it goes without --in");
    if (!undo && files.empty()) throw BadCommandLine("delete needs --in with one image or more, or --undo");

    const Settings settings = readSettings(argc, argv);
    std::cout << settingsLine(settings) << "\n";
    requireAtMostOnce(argc, argv, "--output-dir", "the images are of one output folder");
    const char*    given     = argValue(argc, argv, "--output-dir");
    const fs::path outputDir = given ? fs::path(given)
                                     : fs::path(gallery::absoluteOutputDir(settings.config.outputDir,
                                                                           platform::executableDir()));
    std::cout << "Output folder: " << shownPath(outputDir) << "\n";

    if (undo) {
        const gallery::Restored restored = gallery::restoreLastDeleted(outputDir);
        if (!restored.ok) {
            std::cout << "delete FAILED: nothing restored (" << restored.error << ")\n";
            return 1;
        }
        Logger::info("delete --undo: restored " + restored.path);
        std::cout << "Restored: " << shownPath(restored.path) << "\n"
                  << "delete OK: 1 image back in the output folder\n";
        return 0;
    }

    int deleted = 0;
    for (const std::string& file : files) {
        const gallery::Deleted result = gallery::deleteImage(file, outputDir);
        if (result.ok) {
            ++deleted;
            Logger::info("delete: " + file + " moved to " + result.trashed);
            std::cout << "Deleted: " << shownPath(file) << " (in the trash as " << shownPath(result.trashed) << ")"
                      << (result.recorded ? "" : "; the record of deletions could not be written") << "\n";
        } else {
            std::cout << "NOT DELETED: " << shownPath(file) << " ("
                      << (result.refused ? "not an image of the output folder" : result.error) << ")\n";
        }
    }
    const int failed = static_cast<int>(files.size()) - deleted;
    if (failed > 0) {
        std::cout << "delete FAILED: " << failed << " of " << files.size() << " not deleted\n";
        return 1;
    }
    std::cout << "delete OK: " << deleted << (deleted == 1 ? " image" : " images")
              << " in the trash; delete --undo brings the last one back\n";
    return 0;
}
