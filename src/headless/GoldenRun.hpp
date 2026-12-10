#pragma once
#include <filesystem>
#include <optional>

// The command line: `image_generator COMMAND [flags]` runs one command without
// the window (a generation, an upscale, a training...) and ends. The commands
// and the flags of each are in CommandLine.hpp, the readers of their values in
// HeadlessArgs.hpp; `image_generator help` prints them.
//
// The golden harness drives `generate` with fixed settings and compares the
// images of one build with those of another (docs/golden_harness.md). Two
// things here are for it alone:
// - `generate --debug-cancel-after-steps N` makes two runs in the process: one
//   that cancels itself after N steps (N inside the hires pass), then one
//   without hires to --out, which proves the sizes are restored after a cancel;
// - `sequence FILE` makes the runs of FILE (one per line, the flags of
//   generate) one after the other in the process, each on a thread of its own
//   as in the window, and prints a "SEQ key=value ..." line per run.
namespace headless {

// The exit code of a command that Ctrl+C stopped (128 + SIGINT, as a shell
// reports an interrupted program).
inline constexpr int kStoppedExitCode = 130;

// Whether Ctrl+C asked the running command to stop: a command that can stop
// midway looks at it (the training's loop; the others go through a stop token).
bool stopAsked();

// Without an argument: nothing, the window opens. With any: runs the command
// and returns the exit code (0 when it worked, 1 on an error or a bad command
// line, kStoppedExitCode when it was stopped; detail has 2 for "nothing to
// redraw"). `launchDir`: the folder the command was typed in, which the paths
// of the command line are counted from.
std::optional<int> maybeRunHeadless(int argc, char** argv, const std::filesystem::path& launchDir);

} // namespace headless
