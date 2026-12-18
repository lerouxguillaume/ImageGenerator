#pragma once

// The commands about the computer and the app's Python: gpu-info, python-env.
// `argv` is the command's own (the program, then the operand).

// gpu-info: what the app detects of the graphics card's memory.
int runGpuInfo(int, char**);

// python-env: installs the app's Python packages, or brings them to the
// app's versions, as an import would at its next run, and says what was
// installed and what is (docs/import.md). Which packages is the computer's.
int runPythonEnv(int, char**);
