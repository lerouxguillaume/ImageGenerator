#include "ModelStore.hpp"

#include "ImportPlan.hpp"
#include "ImportedModelRegistry.hpp"
#include "../managers/Logger.hpp"
#include "../platform/ExecutablePath.hpp"

#include <exception>
#include <string>
#include <system_error>

namespace model_store {

std::filesystem::path modelsDir() { return platform::executableDir() / "models" / "imported"; }

std::filesystem::path registryPath() { return modelsDir() / "registry.json"; }

namespace {

// What a cancelled or failed import left in one folder.
void cleanUp(const std::filesystem::path& dir, const char* what, const char* unfinished) {
    // First the models a swap left aside: the staging cleanup below must not
    // run while `<id>.old` is the only copy of a model.
    const import_plan::ReplacedRecovery r = import_plan::recoverReplaced(dir);
    for (const std::string& id : r.restored)
        Logger::info(std::string("Import: the ") + what + " " + id + " was left in " + id
                     + ".old by a replacement that did not end; put back");
    for (const std::string& id : r.removed)
        Logger::info(std::string("Import: removed ") + id + ".old, left by the replacement of the "
                     + what + " " + id);
    for (const std::string& id : r.kept)
        Logger::error(std::string("Import: ") + id + ".old holds an earlier copy of the " + what
                      + " " + id + " and was left as it is, in " + dir.string());
    // What a cancelled or failed re-import left behind is only disk space once
    // the process that made it has ended.
    for (const std::string& name : import_plan::removeStagingDirs(dir))
        Logger::info(std::string("Import: removed the ") + unfinished + " " + name);
}

} // namespace

platform::ExclusiveLock importLock(const std::filesystem::path& managedDir) {
    return platform::ExclusiveLock::tryTake(managedDir / ".import.lock");
}

void removeUnfinishedImports(const std::filesystem::path& managedDir, const std::filesystem::path& controlnetDir) {
    // Held for the whole cleanup: no import starts in the middle of it. A lock
    // that cannot be tried cleans nothing: what is left costs disk space until
    // a later start, a wrong guess would remove an import that runs.
    const platform::ExclusiveLock lock = importLock(managedDir);
    if (lock.state() == platform::ExclusiveLock::State::Held) {
        Logger::info("Import: an import is running; what earlier imports left is not touched");
        return;
    }
    if (!lock.taken()) {
        Logger::warn("Import: the import lock in " + managedDir.string()
                     + " could not be tried; what earlier imports left is not touched");
        return;
    }
    try {
        cleanUp(managedDir, "model", "unfinished re-import");
        cleanUp(controlnetDir, "ControlNet", "unfinished ControlNet import");
    } catch (const std::exception& ex) {
        Logger::error(std::string("Import: what earlier imports left could not be put right: ") + ex.what());
    }
}

void repairAtStart(const std::filesystem::path& managedDir, const std::filesystem::path& controlnetDir) {
    removeUnfinishedImports(managedDir, controlnetDir);

    // A registry that cannot be read, or that is gone while model folders are
    // there: the finished exports are registered again (the unreadable file was
    // kept as `.corrupt` by the load). Otherwise the models would be on disk,
    // out of the list, and each would need its checkpoint imported again.
    try {
        std::error_code ec;
        const std::filesystem::path path = managedDir / "registry.json";
        const bool present = std::filesystem::exists(path, ec);
        ImportedModelRegistry registry(path);
        if (!registry.unreadable() && present) return;
        for (const std::string& id : registry.rebuildFromFolders())
            Logger::info("Import: the model list was lost; " + id + " is registered again from its folder");
        // Said, not guessed at: such a folder would be listed without knowing
        // that its export ended.
        for (const std::string& id : import_plan::foldersLeftOut(managedDir))
            if (!registry.exists(id))
                Logger::warn("Import: the folder " + id + " is not registered again (its model.json "
                             "is not whole: the import did not end, it was made by an earlier version of "
                             "the app, or the type is not SD 1.5 / SDXL); import its file again to list it");
    } catch (const std::exception& ex) {
        Logger::error(std::string("Import: the model list could not be rebuilt: ") + ex.what());
    }
}

} // namespace model_store
