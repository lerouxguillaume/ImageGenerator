#pragma once

// The commands that show what a ControlNet would read in an image, without a
// generation: canny, detect. Their flags are in CommandLine.hpp; `argv` is the
// command's own (the program, then the flags).

// canny --in FILE --out FILE [--width W --height H] [--canny-low N --canny-high N]:
// the edges of a photo as a canny ControlNet reads them, to look at them
// without a generation. Without a size: the photo's own.
int runCanny(int argc, char** argv);

// detect --in FILE --out FILE [--task pose|depth] [--detector ID]
// [--detectors-dir DIR] [--width W --height H] [--json FILE] [--hands] [--face]:
// what a detector finds in an image, drawn as a ControlNet reads it, to look at
// it without a generation: the pose of the people (the default task), or the
// depth. --json (pose) also writes the joints. Without a size: the image's own.
int runDetect(int argc, char** argv);
