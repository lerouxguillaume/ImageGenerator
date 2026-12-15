#pragma once
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace sd { class Pipeline; }

// The Qt window (roadmap_ui.md). Everything of Qt is behind this header, which
// names none of it: main.cpp and the command line are compiled without a Qt
// include path, and a command makes no Qt object.
namespace window {

struct RunOptions {
    std::filesystem::path shot;              // the window's picture is saved there; empty: none
    int                   exitAfterMs = 0;   // the window closes by itself; 0: when it is closed
    std::optional<std::int64_t> seed;        // the seed of every generation; none: a fresh one each
    std::string           pressControl;      // a command asked the assistant's way, by its control; empty: none
    int                   pressAfterMs = 0;  // that long after the first frame
    // Texts typed the assistant's way into named fields, each that long after
    // the first frame.
    struct Typed {
        std::string control;
        std::string text;
        int         afterMs = 0;
    };
    std::vector<Typed>    typed;
    std::string           dropped;           // a file taken as if dropped on the image; empty: none
    bool                  components = false; // the page of the design system in place of the app's
    bool                  busyCard = false;  // the question of a card in use is asked whatever the card holds
    int                   crashAfterMs = 0;  // a crash on purpose that long after the first frame; 0: none
};

// Opens the window and returns when it is closed: 0, or 2 when the page could
// not be made, 3 when no frame was drawn before `exitAfterMs`. The Qt
// application object lives inside this call only. `program`: argv[0];
// `pipeline`: the process's one, which the window's generations run on.
int run(char* program, const RunOptions& options, sd::Pipeline& pipeline);

}  // namespace window
