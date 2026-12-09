#pragma once
// Files dropped on the app's window from the system's file manager. Windows
// only: SFML has no such event (none up to 3.1.0), so the window is given an
// OLE drop target of its own. On Linux nothing is ever dropped.
//
// Everything here is called from the UI thread; the drop target's own calls
// arrive on it too, while the window's events are read.
#include <string>
#include <vector>

namespace platform {

// false: this build takes no drop (Linux), or the window refused the target.
bool fileDropAvailable();

// Makes the window (sf::Window::getSystemHandle) a place to drop files. Once,
// at start.
void enableFileDrop(void* nativeWindowHandle);

// Whether a drop is wanted now (the screen shown can take files). When not,
// the pointer shows that nothing can be dropped and nothing is kept.
void setFileDropWanted(bool wanted);

// Files are held over the window now, and a drop is wanted.
bool filesHeldOver();

// The files dropped since the last call, as UTF-8 paths; folders included as
// they were dropped (not looked into).
std::vector<std::string> takeDroppedFiles();

} // namespace platform
