#pragma once
#include <filesystem>

namespace sd { class Pipeline; }

// The commands that run generations: generate and sequence. The flags of
// generate are read into the window's job by GenerateFlags (parseGenerate,
// jobbuilder::build); this is the run itself. `argv` is the command's own (the
// program, then the flags); `pipeline` the process's one (main()).
//
// The golden harness drives both (docs/golden_harness.md). Two things here are
// for it alone:
// - `generate --debug-cancel-after-steps N` makes two runs in the process: one
//   that cancels itself after N steps (N inside the hires pass), then one
//   without hires to --out, which proves the sizes are restored after a cancel;
// - `sequence FILE` makes the runs of FILE one after the other in the process,
//   each on a thread of its own as in the window, and prints a
//   "SEQ key=value ..." line per run.

// generate: one run, "generate OK: <out>  (seed N)" or "generate failed: ..."
// (exit code 1). --then-upscale ID also writes "<out>.upscaled.png". Ctrl+C
// stops it as Cancel does.
int runGenerate(int argc, char** argv, sd::Pipeline& pipeline);

// sequence FILE [--repeat N] [--out-dir DIR] [--config FILE | --no-config]: the runs of FILE one
// after the other in this one process, the model cache shared, as runs made
// one after the other in the window (docs/golden_harness.md, "Several
// runs in one process"). One run per line, written with the flags of
// generate (quoted as in a shell; a line starting with '#' is a
// comment). --repeat N: the whole file N times. Without --out on a line its
// image goes to DIR/r<repeat>_l<line>.png (DIR: assets/generated/sequence).
// Every line is read before the first run, so a bad one stops nothing midway.
// For each run one line "SEQ key=value ..." on the standard output.
// Exit code 1 when a run failed; the runs after it are still made.
// `launchDir`: the folder the command was typed in, which the paths of a line
// are counted from, as those of the command line are.
int runSequence(int argc, char** argv, const std::filesystem::path& launchDir, sd::Pipeline& pipeline);
