#pragma once
// The file and folder choosers of the OS. Both calls block until the chooser
// is closed: from the window they are run through DialogTask, never on the UI
// thread. Windows: the system dialogs. Linux: zenity (ZenityCommand.hpp).
#include "ZenityCommand.hpp"   // FileFilter

#include <string>
#include <vector>

namespace platform {

// A folder; `startPath` is the one shown first when it is not empty. "" when
// the chooser is closed without a choice (or cannot be opened).
std::string pickFolder(const std::string& startPath);

// One existing file among those of `filter` (all files can be asked for in the
// chooser). `startDir`: the folder shown first when it is not empty. "" as above.
std::string pickFile(const std::string& title, const FileFilter& filter, const std::string& startDir);

// The same chooser with several files selectable (Ctrl or Shift + click): the
// files chosen, in the chooser's order. Empty when it is closed without a
// choice (or cannot be opened).
std::vector<std::string> pickFiles(const std::string& title, const FileFilter& filter,
                                   const std::string& startDir);

// The app's window (sf::Window::getSystemHandle), given once at start. On
// Windows the choosers are opened as its dialogs: they stay above it and it
// takes no click until they are closed, while it goes on drawing. Without it a
// click on the app put the app in front and the chooser was lost behind it (QA
// pass 16, L1). Not used on Linux (zenity is another process).
void setDialogOwner(void* nativeWindowHandle);

} // namespace platform
