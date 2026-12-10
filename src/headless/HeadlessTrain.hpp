#pragma once

// The training commands, run through the app's own code (the dataset's rules,
// the checks, the runner of src/train/). Their flags are in CommandLine.hpp;
// `argv` is the command's own (the program, the operand, the flags).
//
// The LoRA folder, the output folder and the original file named for a model
// come from the app's config.json (--config: from another file); --lora-dir
// and --checkpoint come before it.

// "train start --dataset DIR --model ID --name NAME": a LoRA training.
//
// It prints what the checks say, stops on what cannot be passed (exit code 1),
// goes on when there are only warnings (nobody is there to answer), runs the
// training and names the LoRA. A name that is taken (its LoRA or the files of
// its training are there) stops it too, unless --replace is given.
// --check-only stops after the checks. --length is the number of steps (the
// preset's without it): 10 is a trial of a minute.
int runTrainStart(int argc, char** argv);

// "train list": the trainings of the LoRA folder, as the training page lists
// them (src/train/TrainHistory). With --dataset: those of that dataset, then
// those nothing says the dataset of. Without: all of them. Each has its name,
// what became of it with the size it takes, what is known of it, and its
// dataset.
int runTrainList(int argc, char** argv);

// "train delete NAME": removes a training, as Delete does on the training
// page: its files, its sheet, its log and record, and the LoRA of that name in
// the LoRA folder. The command is the yes. --keep-lora removes the files of
// the epochs and the sheet only ("Remove its files").
//
// It prints each file it removes. A name without a training's folder stops it
// (exit code 1): a LoRA that comes from elsewhere is never removed.
int runTrainDelete(int argc, char** argv);
