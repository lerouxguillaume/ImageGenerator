#pragma once
#include <filesystem>

// The Qt window (roadmap_ui.md). Everything of Qt is behind this header, which
// names none of it: main.cpp and the command line are compiled without a Qt
// include path, and a command makes no Qt object.
namespace window {

struct RunOptions {
    std::filesystem::path shot;              // the window's picture is saved there; empty: none
    int                   exitAfterMs = 0;   // the window closes by itself; 0: when it is closed
};

// Opens the window and returns when it is closed: 0, or 2 when the page could
// not be made, 3 when no frame was drawn before `exitAfterMs`. The Qt
// application object lives inside this call only. `program`: argv[0].
int run(char* program, const RunOptions& options);

}  // namespace window
