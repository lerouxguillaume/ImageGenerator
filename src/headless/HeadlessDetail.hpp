#pragma once

// detail --in FILE --out FILE: the faces of an image redrawn one by
// one at the model's size and laid back.
// The model, the prompts, the steps, the sampler, the guidance, the seed and
// the LoRAs are those recorded in the image when it has generation data; each
// can be given and then wins: --model (or --model-dir), --prompt, --neg, --steps, --sampler,
// --schedule, --guidance, --seed, --lora or --lora-file (--lora-scale). An image
// without data needs --model and --prompt.
// --strength S (0.5): of each redraw. --hands: the hands too. --no-faces.
// --max-regions N: no more than N regions. --detector ID, --detectors-dir DIR: the pose
// detector that finds them. --boxes FILE: also writes the image with what was
// found drawn on it; with --boxes-only nothing else is done (no model loaded).
// Exit code 2, and no file, when nothing was redrawn (no face found, or all
// large enough already).
// Its flags are in CommandLine.hpp; `argv` is the command's own (the program,
// then the flags).
namespace sd { class Pipeline; }

// `pipeline`: the process's one (main()).
int runDetail(int argc, char** argv, sd::Pipeline& pipeline);
