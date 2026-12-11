#pragma once

// "enhance": the window's Enhance without the window. The language model
// rewrites --prompt for the family of --model, from --instruction (else the
// model's hint of the settings), and the answer is applied as in the window
// (llm::applyEnhancement: the positive replaced, the negatives merged into
// --negative, a negative that is a sentence or names the subject left out).
// Prints the two texts; --json FILE also writes them. Each call starts from
// nothing: the window's memory of its earlier Enhances is not there.
// `argv` is the command's own (the program, then the flags).
int runEnhance(int argc, char** argv);
