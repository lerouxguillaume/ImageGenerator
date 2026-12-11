#pragma once
// The folder of the imported models and its registry: where they are, and what
// is put right at the start of a process (the window, or a command that reads
// the model list). Headless: the window and the commands share it.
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
// rebuilt from the finished exports. The first two only in the first instance
// of the app (Logger::isPrimaryInstance): for another one, a staging folder or
// an `<id>.old` can belong to an import running in the first. Each thing done
// is logged. Never throws.
void repairAtStart(const std::filesystem::path& managedDir, const std::filesystem::path& controlnetDir);

// The first part of repairAtStart alone, under the same rule (first instance
// only): the `.staging` and `<id>.old` folders are put right, the registry is
// not looked at. For an import command that was stopped, once its import has
// ended: the staging of a stopped re-import is up to 16 GB that nothing would
// resume from (the next start removes it). Not after a failure: the script's
// whole output, which says why, is in that folder (QA pass 35b). A new model's
// unfinished folder is no staging and stays, for the resume. Never throws.
void removeUnfinishedImports(const std::filesystem::path& managedDir, const std::filesystem::path& controlnetDir);

} // namespace model_store
