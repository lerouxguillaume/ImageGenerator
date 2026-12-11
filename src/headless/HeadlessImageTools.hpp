#pragma once

namespace sd { class Pipeline; }

// The commands that work on image files without a Stable Diffusion model:
// upscale, sheet, recolour, info. Their flags are in CommandLine.hpp; `argv`
// is the command's own (the program, then the flags).

// upscale --in FILE --out FILE [--upscalers-dir DIR] [--upscaler ID]
// [--scale N]: one image through an upscaler, to check the upscaler without the
// window. --scale under the model's own (2 with a x4 model) shrinks the result.
// `pipeline`: the process's one (main()); the upscale releases what it holds.
int runUpscale(int argc, char** argv, sd::Pipeline& pipeline);

// sheet --in FILE FILE ... --out FILE [--cell-size N]: the images side by
// side in one, to compare them. No model.
int runSheet(int argc, char** argv);

// recolour --in FILE --mask FILE --colour RRGGBB --out FILE
// [--mask-feather N]: the white area of the mask takes that colour and keeps
// its lighting. No model.
int runRecolour(int argc, char** argv);

// info FILE [--chain]: the generation data of an image as the Info column
// shows it. --chain: the images it was made from, back
// to the first, read in the image's folder.
int runInfo(int argc, char** argv);
