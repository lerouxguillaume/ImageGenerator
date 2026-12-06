#pragma once
// The file and folder choosers of the OS. Both calls block until the chooser
// is closed: from the window they are run through DialogTask, never on the UI
// thread. Windows: the system dialogs. Linux: zenity (ZenityCommand.hpp).
#include "ZenityCommand.hpp"   // FileFilter

#include <string>

namespace platform {

// A folder; `startPath` is the one shown first when it is not empty. "" when
// the chooser is closed without a choice (or cannot be opened).
std::string pickFolder(const std::string& startPath);

// One existing file among those of `filter` (all files can be asked for in the
// chooser). `startDir`: the folder shown first when it is not empty. "" as above.
std::string pickFile(const std::string& title, const FileFilter& filter, const std::string& startDir);

} // namespace platform
