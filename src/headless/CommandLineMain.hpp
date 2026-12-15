#pragma once
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace sd { class Pipeline; }

// The command line: `image_generator COMMAND [flags]` runs one command without
// the window (a generation, an upscale, a training...) and ends. The commands
// and the flags of each are in CommandLine.hpp, the readers of their values in
// HeadlessArgs.hpp; `image_generator help` prints them.
//
// What each command does is in the Headless*.cpp files beside this one; this
// is the door: the command found, its flags checked, its paths made absolute,
// Ctrl+C watched (Interrupt.hpp), the command run.
namespace headless {

// What the command `window` asks of the window (its two --debug flags).
struct WindowRun {
    std::filesystem::path shot;          // the window's picture is saved there; empty: none
    int                   exitAfterMs = 0;   // the window closes by itself; 0: when it is closed
    std::optional<std::int64_t> seed;        // the seed of every generation of the window
    std::string           pressControl;      // a control pressed the assistant's way; empty: none
    int                   pressAfterMs = 0;  // that long after the first frame
    // Texts typed the assistant's way into named fields (--debug-type).
    struct Typed {
        std::string control;
        std::string text;
        int         afterMs = 0;
    };
    std::vector<Typed>    typed;
    std::string           dropped;           // a file taken as if dropped on the image (--debug-drop)
    bool                  components = false; // the page of the design system (--debug-components)
    bool                  busyCard = false;   // the card is taken as in use (--debug-busy-card)
    int                   crashAfterMs = 0;   // a crash on purpose (--debug-crash-after); 0: none
};

// Without an argument, or with the command `window` (whose flags are checked
// as any command's and written to `window`): nothing is returned, and main()
// opens the window. With any other: runs the command
// and returns the exit code (0 when it worked, 1 on an error or a bad command
// line, kStoppedExitCode when it was stopped; detail has 2 for "nothing to
// redraw"). `launchDir`: the folder the command was typed in, which the paths
// of the command line are counted from. `pipeline`: the process's one, which
// the commands that generate run on.
// What `image_generator --version` prints, ending with a new line: the commit
// the binary was built from, its day, the system, the kind of build and the
// ONNX Runtime version. Also the line under the log's header (main()).
std::string versionText();

std::optional<int> maybeRunHeadless(int argc, char** argv, const std::filesystem::path& launchDir,
                                    sd::Pipeline& pipeline, WindowRun& window);

} // namespace headless
