#pragma once

// "--headless-train": a LoRA training from the command line, through the
// app's own code (the dataset's rules, the checks, the runner of src/train/).
//
//   --headless-train --dataset DIR --model ID --name NAME
//                    [--trigger WORD] [--preset character|outfit]
//                    [--lora-dir DIR] [--check-only] [--length STEPS]
//                    [--checkpoint FILE] [--config FILE] [--replace]
//
// The LoRA folder, the output folder and the original file named for a model
// come from the app's config.json (--config: from another file); --lora-dir
// and --checkpoint come before it.
//
// It prints what the checks say, stops on what cannot be passed (exit code 1),
// goes on when there are only warnings (nobody is there to answer), runs the
// training and names the LoRA. A name that is taken (its LoRA or the files of
// its training are there) stops it too, unless --replace is given. --check-only stops after the checks. --length
// is the number of steps (the preset's without it): 10 is a trial of a minute.
int runHeadlessTrain(int argc, char** argv);
