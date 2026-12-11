#pragma once

// "import FILE": a checkpoint (SD 1.5, SDXL) or a ControlNet imported as the
// window's Import Model does, through the same importer (src/import/
// ModelImporter): the Python environment set up when needed, the export, the
// checks, and a model added to the list. Its flags are in CommandLine.hpp;
// `argv` is the command's own (the program, the operand, the flags).
//
// It prints each phase and the status line as they change, the export's steps,
// the checks of the model at the end, then "import OK: <id> in <folder>" or
// "import FAILED: <why>" (exit code 1). Ctrl+C cancels the import as Cancel
// does; the same file imported again resumes it.
namespace sd { class Pipeline; }

// `pipeline`: the process's one (main()).
int runImport(int argc, char** argv, sd::Pipeline& pipeline);
