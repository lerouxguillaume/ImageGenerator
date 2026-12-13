#pragma once
// The folder of the imported models and its registry: where they are, and what
// is put right at the start of a process (the window, or a command that reads
// the model list). Headless: the window and the commands share it.
#include "../platform/ExclusiveLock.hpp"

#include <filesystem>

namespace model_store {

// models/imported/ beside the executable, and the registry in it.
std::filesystem::path modelsDir();
std::filesystem::path registryPath();

// What earlier imports left, put right before the model list is read
// (`managedDir`: modelsDir(), a test's folder in the tests): a model
// a replacement left in `<id>.old` is put back, unfinished `.staging` exports
// are removed (both in the models folder and in `controlnetDir`); then a
// registry that cannot be read or is gone while model folders are there is
// rebuilt from the finished exports. The first two only with the store's
// import lock (importLock) taken: while an import runs, in this process or in
// another (a window, a command), its staging folder or `<id>.old` is its own.
// Each thing done is logged. Never throws.
void repairAtStart(const std::filesystem::path& managedDir, const std::filesystem::path& controlnetDir);

// The first part of repairAtStart alone, under the same rule (the import lock
// taken): the `.staging` and `<id>.old` folders are put right, the registry is
// not looked at. For an import command that was stopped, once its import has
// ended: the staging of a stopped re-import is up to 16 GB that nothing would
// resume from (the next start removes it). Not after a failure: the script's
// whole output, which says why, is in that folder (QA pass 35b). A new model's
// unfinished folder is no staging and stays, for the resume. Never throws.
void removeUnfinishedImports(const std::filesystem::path& managedDir, const std::filesystem::path& controlnetDir);

// The lock an import holds for its whole run (ModelImporter), from its plan to
// the swap and the registration, and that the cleanup above takes while it
// works: one for the models and the ControlNets, `<managedDir>/.import.lock`
// (the registry lists folders only). Without waiting: Held when an import runs.
platform::ExclusiveLock importLock(const std::filesystem::path& managedDir);

} // namespace model_store
