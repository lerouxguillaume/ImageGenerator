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

// "--headless-train-list": the trainings of the LoRA folder, as the training
// page lists them (src/train/TrainHistory).
//
//   --headless-train-list [--dataset DIR] [--lora-dir DIR] [--config FILE]
//
// With --dataset: those of that dataset, then those nothing says the dataset
// of. Without: all of them. Each has its name, what became of it with the
// size it takes, what is known of it, and its dataset.
int runHeadlessTrainList(int argc, char** argv);

// "--headless-train-delete NAME": removes a training, as Delete does on the
// training page: its files, its sheet, its log and record, and the LoRA of
// that name in the LoRA folder. The command is the yes. --keep-lora removes
// the files of the epochs and the sheet only ("Remove its files").
//
//   --headless-train-delete NAME [--keep-lora] [--lora-dir DIR] [--config FILE]
//
// It prints each file it removes. A name without a training's folder stops it
// (exit code 1): a LoRA that comes from elsewhere is never removed.
int runHeadlessTrainDelete(int argc, char** argv);
