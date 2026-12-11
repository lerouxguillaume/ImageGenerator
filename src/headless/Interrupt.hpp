#pragma once
#include <stop_token>

// Ctrl+C, as a command sees it. The first one asks the running command to stop
// as Cancel does in the window; the watch that hears it and ends a command
// that does not stop is the command line's own (CommandLineMain.cpp).
namespace headless {

// The exit code of a command that Ctrl+C stopped (128 + SIGINT, as a shell
// reports an interrupted program).
inline constexpr int kStoppedExitCode = 130;

// Whether Ctrl+C asked the running command to stop: a command that can stop
// midway looks at it (the training's loop, the import's, between two runs of
// a sequence).
bool stopAsked();

// The same as a token, for what takes one (a generation, an upscale).
std::stop_token stopToken();

} // namespace headless
