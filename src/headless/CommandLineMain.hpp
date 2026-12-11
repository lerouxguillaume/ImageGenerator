#pragma once
#include <filesystem>
#include <optional>
#include <string>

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

// Without an argument: nothing, the window opens. With any: runs the command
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
                                    sd::Pipeline& pipeline);

} // namespace headless
