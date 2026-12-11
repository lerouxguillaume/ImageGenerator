#pragma once

// The commands about the computer and the app's Python: gpu-info, python-env.
// `argv` is the command's own (the program, then the operand).

// gpu-info: what the app detects of the graphics card's memory.
int runGpuInfo(int, char**);

// python-env light|cuda: brings the Python environment of the import
// to that state, as the import itself would at its next run, and says what it
// was and what it is (docs/import.md). The CUDA state is for
// Windows with an NVIDIA card: nothing else was tried.
int runPythonEnv(int argc, char** argv);
