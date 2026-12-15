#pragma once

// sharpen --in FILE --out FILE: Sharpen detail, as the window's tool does it.
// The image is enlarged and redrawn in part at the larger size, with the
// model, the prompts, the settings, the LoRAs and the seed recorded in it: an
// image without the app's data is refused.
// --scale N, --strength N: the pass as --hires-scale and --hires-strength of
// generate, so that a plain image sharpened is the one generate --hires makes
// (the size is the app's own choice without --scale). --upscaler ID: the one
// that enlarges (the one chosen in the window); --no-upscaler: the plain
// resize, which is also what runs when none is installed.
// Its flags are in CommandLine.hpp; `argv` is the command's own (the program,
// then the flags).
namespace sd { class Pipeline; }

// `pipeline`: the process's one (main()).
int runSharpen(int argc, char** argv, sd::Pipeline& pipeline);
