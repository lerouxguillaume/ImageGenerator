#pragma once

// "list WHAT": what is installed, for a caller that has to choose before it
// runs a command: models, loras, controlnets, upscalers, detectors or presets.
// Read as the other commands read them (the folders of the settings, each
// with its flag; the app's model list and presets.json), and nothing written.
// What it prints is ListOutput's: one line per thing, beginning with what a
// command takes to name it; --json FILE also writes the list as a document.
// `argv` is the command's own (the program, the operand, the flags).
int runList(int argc, char** argv);
