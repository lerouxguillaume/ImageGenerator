#pragma once

#include "BadCommandLine.hpp"
#include "../platform/ExecutablePath.hpp"
#include <array>
#include <algorithm>
#include <filesystem>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// The commands of the command line and the flags of each: one table, read by
// the check of a command line (requireKnownFlags) and by the help, so the two
// cannot say different things. No ONNX Runtime, no files: covered by
// domain_tests. What a command does is in the Headless*.cpp files;
// the readers of the values are in HeadlessArgs.hpp.
//
//   image_generator                      the window
//   image_generator COMMAND [flags]      one command, without the window
//   image_generator help [COMMAND]       this table, as text
//
// A new flag goes in the table of its command, with its help line. A flag
// that is only for the harness or an investigation is named --debug-... and
// marked `debug`: the help leaves it out (docs/golden_harness.md has it).
//
// A value named FILE, DIR, FILE... or PREFIX is a path (isPathValue): one
// that is not absolute is counted from the folder the command was typed in,
// by withAbsolutePaths, before the command sees it. Name the value of a new
// flag accordingly.
namespace headless {

// How many values follow a flag on the command line.
enum class FlagValues {
    None,   // a switch: --hires
    One,    // --prompt "a cat"
    Many,   // --in a.png b.png c.png
};

struct Flag {
    std::string_view name;
    FlagValues       values;
    std::string_view value;   // how the help names the value: "N", "FILE"
    std::string_view help;
    bool             debug = false;
};

struct Command {
    std::string_view name;      // one word, or two: "train start"
    std::string_view operand;   // the word that follows the command ("FILE"), "" when it has none
    std::string_view summary;
    std::array<std::span<const Flag>, 4> groups;
    bool             testing = false;   // listed apart by the help
};

// The name the log puts on the lines of a command (Logger::ThreadTag), the
// one the window's same task gives its own: "" for a command that has none (a
// generation's lines carry their job's). Set around the whole command, so that
// its last line ("import: stopped") carries it too (QA pass 35b).
constexpr std::string_view logTagOf(std::string_view command) {
    if (command == "import")      return "import";
    if (command == "train start") return "train";
    if (command == "enhance")     return "llm";
    return "";
}

// ── The flags ────────────────────────────────────────────────────────────────

inline constexpr std::string_view kWindowCommand = "window";

// Of every command that puts a model on the graphics card (BusyCard.hpp).
inline constexpr Flag kAllowBusyCard = {"--allow-busy-card", FlagValues::None, "",
                                        "runs even when other programs hold much of the graphics card"};

// What a run that denoises takes: generate, a line of a sequence, detail.
inline constexpr Flag kSamplingFlags[] = {
    {"--model", FlagValues::One, "ID", "the model, by its id in the app's list"},
    {"--model-dir", FlagValues::One, "DIR", "the model, by its folder (one that is not in the list)"},
    {"--prompt", FlagValues::One, "TEXT", "the prompt; several words go between quotes"},
    {"--neg", FlagValues::One, "TEXT", "the negative prompt (leave the flag out for none)"},
    {"--seed", FlagValues::One, "N", "the seed; negative: a random one; +N: the image's seed plus N"},
    {"--steps", FlagValues::One, "N", "the number of steps (the model's in the settings)"},
    {"--sampler", FlagValues::One, "NAME", "dpmpp_2m (default), euler, euler_a or lcm"},
    {"--schedule", FlagValues::One, "NAME", "karras (default), normal or sgm_uniform"},
    {"--guidance", FlagValues::One, "N", "the CFG scale (the model's in the settings); at 1 the negative prompt is not used"},
    {"--cfg-rescale", FlagValues::One, "N", "the CFG rescale, 0 to 1"},
    {"--no-boosters", FlagValues::None, "", "the model's quality boosters of the settings are not added to --prompt"},
    {"--lora", FlagValues::One, "NAME", "one LoRA, by its name in the LoRA folder"},
    {"--lora-file", FlagValues::One, "FILE", "one LoRA, by its file (one that is not in the folder)"},
    {"--lora-scale", FlagValues::One, "N", "its weight (1)"},
    {"--loras-dir", FlagValues::One, "DIR", "the LoRA folder (the one of the settings)"},
};

// Which settings a command runs with.
inline constexpr Flag kSettingsFlags[] = {
    {"--config", FlagValues::One, "FILE", "another settings file than the app's config.json; never written to"},
    {"--no-config", FlagValues::None, "", "no settings file: the built-in values"},
};

// The rest of a generation: generate and a line of a sequence.
inline constexpr Flag kGenerateFlags[] = {
    {"--out", FlagValues::One, "FILE", "the image written (required)"},
    {"--from-image", FlagValues::One, "FILE", "start from the settings of that image; every other flag wins"},
    {"--preset", FlagValues::One, "NAME", "start from a preset of the window, by its name or its id; every other flag wins"},
    {"--presets", FlagValues::One, "FILE", "another presets file than the app's presets.json; never written to"},
    {"--images", FlagValues::One, "N", "a batch: the seeds follow each other"},
    {"--contact-sheet", FlagValues::None, "", "with --images: the batch side by side in <out>_sheet.png"},
    {"--width", FlagValues::One, "W", "the width, rounded to what the model takes"},
    {"--height", FlagValues::One, "H", "the height"},
    {"--init", FlagValues::One, "FILE", "the image to edit (img2img)"},
    {"--strength", FlagValues::One, "N", "how much of --init is redrawn, 0.05 to 1"},
    {"--mask", FlagValues::One, "FILE", "inpainting: only the white area of the mask is redrawn"},
    {"--mask-fill", FlagValues::One, "WHAT", "what that area starts from: original, surroundings, noise, colour or colour:RRGGBB"},
    {"--mask-feather", FlagValues::One, "N", "the soft edge of the mask, in pixels"},
    {"--extend", FlagValues::One, "SIDES", "outpainting: pixels added on each side, as left=256,right=128"},
    {"--region", FlagValues::One, "REGION", "a prompt for a part of the image, as left,top,right,bottom:text; once per region"},
    {"--region-base", FlagValues::One, "N", "the weight of --prompt alone over the whole image"},
    {"--controlnet", FlagValues::One, "NAME", "a ControlNet, by its name in the ControlNet folder"},
    {"--controlnet-dir", FlagValues::One, "DIR", "a ControlNet, by its folder (one that is not in the ControlNet folder)"},
    {"--controlnets-dir", FlagValues::One, "DIR", "the ControlNet folder (the one of the settings)"},
    {"--control-image", FlagValues::One, "FILE", "the image it follows"},
    {"--control-strength", FlagValues::One, "N", "how closely it is followed"},
    {"--control-canny", FlagValues::None, "", "the control image is a photo: its edges are detected first"},
    {"--canny-low", FlagValues::One, "N", "the low threshold of that detection"},
    {"--canny-high", FlagValues::One, "N", "the high threshold"},
    {"--control-pose", FlagValues::None, "", "the control image is a photo: the pose of its people is detected first"},
    {"--control-pose-hands", FlagValues::None, "", "the pose with the hands"},
    {"--control-depth", FlagValues::None, "", "the control image is a photo: its depth is estimated first"},
    {"--detector", FlagValues::One, "ID", "the detector of the pose or the depth (the first installed)"},
    {"--detectors-dir", FlagValues::One, "DIR", "the detector folder (the one of the settings)"},
    {"--hires", FlagValues::None, "", "a second pass at a larger size"},
    {"--no-hires", FlagValues::None, "", "no second pass, whatever --from-image says"},
    {"--hires-scale", FlagValues::One, "N", "how much larger"},
    {"--hires-strength", FlagValues::One, "N", "how much the second pass redraws"},
    {"--hires-steps", FlagValues::One, "N", "its number of steps"},
    {"--hires-mode", FlagValues::One, "MODE", "how the image is enlarged between the passes: pixel (default), latent or upscaler"},
    {"--hires-upscaler", FlagValues::One, "ID", "the upscaler of the upscaler mode (the one chosen in the window)"},
    {"--hires-upscaler-cpu", FlagValues::None, "", "that upscaler runs on the CPU"},
    {"--upscalers-dir", FlagValues::One, "DIR", "the upscaler folder (the one of the settings)"},
    {"--no-generation-data", FlagValues::None, "", "the image is written without its generation data"},
    {"--debug-save-latent", FlagValues::One, "FILE", "the latent the image is decoded from, as a NumPy file", true},
    {"--debug-save-cond", FlagValues::One, "PREFIX", "what the UNet is given by the text encoders, as NumPy files", true},
};

// What only a generate of its own takes: not a line of a sequence.
inline constexpr Flag kGenerateOnlyFlags[] = {
    {"--then-upscale", FlagValues::One, "ID", "then upscales the image with that upscaler, to <out>.upscaled.png"},
    {"--debug-cancel-after-steps", FlagValues::One, "N",
     "two runs: one cancelled after N steps, then one without hires to --out", true},
    {"--debug-gpu-error-exit", FlagValues::None, "",
     "leaves as after a GPU error: nothing released, the process ended at once", true},
    {"--debug-ort-profile", FlagValues::One, "PREFIX",
     "ONNX Runtime's profile of each session, to PREFIX_<session>_<time>.json", true},
    kAllowBusyCard,
};

inline constexpr Flag kUpscaleFlags[] = {
    {"--in", FlagValues::One, "FILE", "the image to enlarge"},
    {"--out", FlagValues::One, "FILE", "the image written"},
    {"--upscaler", FlagValues::One, "ID", "the upscaler (the one chosen in the window)"},
    {"--scale", FlagValues::One, "N", "from 1 to the upscaler's own scale"},
    {"--upscalers-dir", FlagValues::One, "DIR", "the upscaler folder (the one of the settings)"},
    kAllowBusyCard,
};

inline constexpr Flag kDetailFlags[] = {
    {"--in", FlagValues::One, "FILE", "the image; its generation data gives the model, the prompts and the settings"},
    {"--out", FlagValues::One, "FILE", "the image written"},
    {"--strength", FlagValues::One, "N", "how much each region is redrawn (0.5)"},
    {"--max-regions", FlagValues::One, "N", "no more than N regions"},
    {"--hands", FlagValues::None, "", "the hands too"},
    {"--no-faces", FlagValues::None, "", "not the faces"},
    {"--boxes", FlagValues::One, "FILE", "also writes the image with what was found drawn on it"},
    {"--boxes-only", FlagValues::None, "", "with --boxes: nothing is redrawn, no model is loaded"},
    {"--detector", FlagValues::One, "ID", "the pose detector that finds the regions (the first installed)"},
    {"--detectors-dir", FlagValues::One, "DIR", "the detector folder (the one of the settings)"},
    kAllowBusyCard,
};

inline constexpr Flag kSharpenFlags[] = {
    {"--in", FlagValues::One, "FILE", "the image, made by the app; its generation data gives everything else"},
    {"--out", FlagValues::One, "FILE", "the image written"},
    {"--scale", FlagValues::One, "N", "how much larger, above 1 (what the graphics card runs well, 1.5 at most)"},
    {"--strength", FlagValues::One, "N", "how much is redrawn (0.5)"},
    {"--upscaler", FlagValues::One, "ID", "the upscaler that enlarges it (the one chosen in the window)"},
    {"--no-upscaler", FlagValues::None, "", "a plain resize in its place"},
    {"--upscalers-dir", FlagValues::One, "DIR", "the upscaler folder (the one of the settings)"},
    {"--loras-dir", FlagValues::One, "DIR", "the LoRA folder (the one of the settings)"},
    kAllowBusyCard,
};

inline constexpr Flag kRecolourFlags[] = {
    {"--in", FlagValues::One, "FILE", "the image"},
    {"--out", FlagValues::One, "FILE", "the image written"},
    {"--mask", FlagValues::One, "FILE", "the area that takes the colour, in white"},
    {"--colour", FlagValues::One, "RRGGBB", "the colour, six hex digits"},
    {"--mask-feather", FlagValues::One, "N", "the soft edge of the mask, in pixels"},
};

inline constexpr Flag kSheetFlags[] = {
    {"--in", FlagValues::Many, "FILE...", "the images, two or more"},
    {"--out", FlagValues::One, "FILE", "the image written"},
    {"--cell-size", FlagValues::One, "N", "the size of one image on the sheet, in pixels"},
};

inline constexpr Flag kInfoFlags[] = {
    {"--chain", FlagValues::None, "", "also the images it was made from, back to the first"},
};

inline constexpr Flag kDetectFlags[] = {
    {"--in", FlagValues::One, "FILE", "the photo"},
    {"--out", FlagValues::One, "FILE", "what was found, drawn as a ControlNet reads it"},
    {"--task", FlagValues::One, "TASK", "pose (default) or depth"},
    {"--detector", FlagValues::One, "ID", "the detector (the first installed for the task)"},
    {"--detectors-dir", FlagValues::One, "DIR", "the detector folder (the one of the settings)"},
    {"--width", FlagValues::One, "W", "the width of the image written (the photo's)"},
    {"--height", FlagValues::One, "H", "its height"},
    {"--json", FlagValues::One, "FILE", "pose: also writes the joints"},
    {"--hands", FlagValues::None, "", "pose: with the hands"},
    {"--face", FlagValues::None, "", "pose: with the face"},
};

inline constexpr Flag kCannyFlags[] = {
    {"--in", FlagValues::One, "FILE", "the photo"},
    {"--out", FlagValues::One, "FILE", "its edges, white on black"},
    {"--width", FlagValues::One, "W", "the width of the image written (the photo's)"},
    {"--height", FlagValues::One, "H", "its height"},
    {"--canny-low", FlagValues::One, "N", "the low threshold"},
    {"--canny-high", FlagValues::One, "N", "the high threshold"},
};

inline constexpr Flag kTrainFolderFlags[] = {
    {"--loras-dir", FlagValues::One, "DIR", "the LoRA folder (the one of the settings)"},
};

inline constexpr Flag kTrainStartFlags[] = {
    {"--dataset", FlagValues::One, "DIR", "the folder of the images and their captions"},
    {"--model", FlagValues::One, "ID", "an SDXL model, by its id in the app's list"},
    {"--name", FlagValues::One, "NAME", "the name of the LoRA"},
    {"--trigger", FlagValues::One, "WORD", "its trigger word"},
    {"--preset", FlagValues::One, "PRESET", "character (default) or outfit"},
    {"--length", FlagValues::One, "N", "the number of steps (the preset's); 10 is a trial of a minute"},
    {"--checkpoint", FlagValues::One, "FILE", "the model's original .safetensors file"},
    {"--check-only", FlagValues::None, "", "stops after the checks; nothing is trained"},
    {"--replace", FlagValues::None, "", "a name that is taken is replaced"},
    kAllowBusyCard,
};

inline constexpr Flag kTrainListFlags[] = {
    {"--dataset", FlagValues::One, "DIR", "the trainings of that dataset, then those whose dataset is not known"},
};

inline constexpr Flag kTrainDeleteFlags[] = {
    {"--keep-lora", FlagValues::None, "", "removes the files of the epochs and the sheet only; the LoRA stays"},
};

inline constexpr Flag kImportFlags[] = {
    {"--controlnets-dir", FlagValues::One, "DIR", "where a ControlNet goes (the ControlNet folder of the settings)"},
};

inline constexpr Flag kListFlags[] = {
    {"--json", FlagValues::One, "FILE", "also writes the list to that file, as JSON"},
    {"--loras-dir", FlagValues::One, "DIR", "the LoRA folder (the one of the settings)"},
    {"--upscalers-dir", FlagValues::One, "DIR", "the upscaler folder (the one of the settings)"},
    {"--controlnets-dir", FlagValues::One, "DIR", "the ControlNet folder (the one of the settings)"},
    {"--detectors-dir", FlagValues::One, "DIR", "the detector folder (the one of the settings)"},
    {"--presets", FlagValues::One, "FILE", "another presets file than the app's presets.json; never written to"},
};

inline constexpr Flag kDeleteFlags[] = {
    {"--in", FlagValues::Many, "FILE...", "the images, of the output folder"},
    {"--undo", FlagValues::None, "", "brings the last deleted image back, in place of deleting"},
    {"--output-dir", FlagValues::One, "DIR", "the output folder (the one of the settings)"},
};

inline constexpr Flag kEnhanceFlags[] = {
    {"--model", FlagValues::One, "ID", "the model the prompt is for, by its id in the app's list: its family, its hint"},
    {"--prompt", FlagValues::One, "TEXT", "the prompt to rewrite; several words go between quotes"},
    {"--negative", FlagValues::One, "TEXT", "the negative prompt the answer's negatives are added to"},
    {"--instruction", FlagValues::One, "TEXT", "what to do with the prompt (the model's hint of the settings)"},
    {"--llm-dir", FlagValues::One, "DIR", "the language model's folder (the one of the settings)"},
    {"--json", FlagValues::One, "FILE", "also writes the two texts to that file, as JSON"},
    kAllowBusyCard,
};

inline constexpr Flag kSequenceFlags[] = {
    {"--repeat", FlagValues::One, "N", "the whole file N times"},
    {"--out-dir", FlagValues::One, "DIR", "where the image of a line without --out goes"},
    kAllowBusyCard,
};

// The window started as a command, for a run nobody watches (a check under
// Xephyr, a start through WMI on Windows).
inline constexpr Flag kWindowFlags[] = {
    {"--debug-shot", FlagValues::One, "FILE", "saves the window's picture after its first frames", true},
    {"--debug-exit-after", FlagValues::One, "MS", "closes the window by itself after that many milliseconds", true},
    {"--debug-seed", FlagValues::One, "N", "the seed of every generation of the window, which has no seed field", true},
    {"--debug-press", FlagValues::One, "NAME@MS", "presses a control the assistant's way, that long after the first frame", true},
    {"--debug-type", FlagValues::One, "NAME=TEXT@MS", "types a text into a field the assistant's way; once per field", true},
    {"--debug-drop", FlagValues::One, "FILE", "shows a file as if dropped on the image, at the first frame", true},
    {"--debug-components", FlagValues::None, "", "shows the page of the design system's components in place of the app's", true},
    {"--debug-busy-card", FlagValues::None, "", "takes the graphics card as in use by other programs, to see the question before a run", true},
    {"--debug-crash-after", FlagValues::One, "MS", "crashes on purpose that long after the first frame, to see what a crash leaves", true},
};

// ── The commands ─────────────────────────────────────────────────────────────

inline constexpr Command kCommands[] = {
    {"generate", "", "one generation (or a batch), with everything the window can set",
     {{kSamplingFlags, kGenerateFlags, kGenerateOnlyFlags, kSettingsFlags}}},
    {"upscale", "", "enlarges an image", {{kUpscaleFlags, kSettingsFlags}}},
    {"detail", "", "redraws the small faces of an image; the flags given win over the image's own settings",
     {{kDetailFlags, kSamplingFlags, kSettingsFlags}}},
    {"sharpen", "", "enlarges an image of the app and redraws its detail at the larger size", {{kSharpenFlags, kSettingsFlags}}},
    {"recolour", "", "gives a masked area a new colour", {{kRecolourFlags}}},
    {"sheet", "", "makes one image of several, side by side", {{kSheetFlags}}},
    {"info", "FILE", "prints the generation data of an image", {{kInfoFlags}}},
    {"list", "WHAT", "prints what is installed: models, loras, controlnets, upscalers, detectors or presets",
     {{kListFlags, kSettingsFlags}}},
    {"delete", "", "moves images of the output folder to its trash, or brings the last one back",
     {{kDeleteFlags, kSettingsFlags}}},
    {"detect", "", "runs a pose or depth detector on a photo", {{kDetectFlags, kSettingsFlags}}},
    {"canny", "", "makes the edge image of a photo", {{kCannyFlags}}},
    {"gpu-info", "", "prints what the app reads of the graphics card's memory", {}},
    {"python-env", "STATE", "brings the Python packages of the import to a state: light or cuda", {}},
    {"import", "FILE", "imports a checkpoint or a ControlNet: exports it to ONNX and adds it to the model list",
     {{kImportFlags, kSettingsFlags}}},
    {"enhance", "", "rewrites a prompt with the language model, as Enhance in the window",
     {{kEnhanceFlags, kSettingsFlags}}},
    {"train start", "", "trains a LoRA on a folder of images", {{kTrainStartFlags, kTrainFolderFlags, kSettingsFlags}}},
    {"train list", "", "prints the trainings of the LoRA folder", {{kTrainListFlags, kTrainFolderFlags, kSettingsFlags}}},
    {"train delete", "NAME", "removes a training: its files and its LoRA",
     {{kTrainDeleteFlags, kTrainFolderFlags, kSettingsFlags}}},
    // The one command that is not run by the command line's door: main() is
    // told to open the window (CommandLineMain.hpp, WindowRun).
    {kWindowCommand, "", "opens the window, as the program without a command does", {{kWindowFlags}}},
    {"sequence", "FILE", "the runs of a file, one per line, in one process, each timed",
     {{kSequenceFlags, kSettingsFlags}}, true},
};

// One line of a sequence file: the flags of generate that make sense there
// (the settings are the sequence's, not a line's). No command of its own, so
// it is not in kCommands.
inline constexpr Command kSequenceLine = {"a line of a sequence", "", "", {{kSamplingFlags, kGenerateFlags}}};

inline const Flag* findFlag(const Command& command, std::string_view name) {
    for (const auto& group : command.groups)
        for (const Flag& f : group)
            if (f.name == name) return &f;
    return nullptr;
}

// The command a command line asks for, and the index of its first argument.
struct Asked {
    const Command* command;
    int            first;
};

// Throws when the first words name no command. The commands were flags
// (--headless-generate) until 2026-12-10: one of those is named as such.
inline Asked findCommand(int argc, char** argv) {
    if (argc < 2) throw BadCommandLine("no command");
    const std::string one = argv[1];
    const std::string two = argc > 2 ? one + " " + argv[2] : std::string();
    std::string after;   // what follows `one` in the commands of two words
    for (const Command& c : kCommands) {
        if (c.name == one) return {&c, 2};
        if (!two.empty() && c.name == two) return {&c, 3};
        if (c.name.starts_with(one + " "))
            after += (after.empty() ? "" : ", ") + std::string(c.name.substr(one.size() + 1));
    }
    if (!after.empty()) throw BadCommandLine(one + " is followed by one of: " + after);
    if (one.starts_with("--headless-"))
        throw BadCommandLine(one + ": a command is a word now, without --headless- (generate, upscale, "
                                          "train list...)");
    throw BadCommandLine("unknown command " + one);
}

// Throws on an argument that is no part of the command, before anything is
// loaded. `argv` is the command's own: the program, the operand when the
// command has one, then its flags.
// - a flag the command does not have. Before the tables were per command a
//   flag of another one was passed over without a word, and before any check
//   `--cfg 1` (the flag is --guidance) ran at the default guidance and ended
//   with exit code 0 (QA pass 23). A value never starts with "--" (see
//   argValue), so every such argument is a flag;
// - a word that is the value of no flag. Before, it was passed over too: a
//   prompt that lost its quotes on the way (`--prompt a stone house by a lake`)
//   ran with the prompt "a" and the image was taken for a fault of the model
//   (QA pass 25).
// A flag without its value is not this function's matter: argValue says so
// when the flag is read.
inline void requireKnownFlags(const Command& command, int argc, char** argv) {
    int i = 1;
    if (!command.operand.empty()) {
        if (argc < 2 || std::string_view(argv[1]).starts_with("--"))
            throw BadCommandLine(std::string(command.name) + " needs " + std::string(command.operand)
                                        + " after it");
        i = 2;
    }
    const Flag* flag   = nullptr;   // the flag the words are read after
    int         values = 0;         // how many it has got so far
    for (; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg.starts_with("--")) {
            flag = findFlag(command, arg);
            if (!flag)
                throw BadCommandLine("unknown flag " + std::string(arg) + " for " + std::string(command.name));
            values = 0;
            continue;
        }
        const std::string word = "unexpected word \"" + std::string(arg) + "\"";
        if (!flag) throw BadCommandLine(word + ": it follows no flag");
        if (flag->values == FlagValues::None)
            throw BadCommandLine(word + " after " + std::string(flag->name) + ", which takes no value");
        if (flag->values != FlagValues::Many && values >= 1)
            throw BadCommandLine(word + " after " + std::string(flag->name) + " " + argv[i - 1]
                                        + ": a value with spaces needs quotes");
        ++values;
    }
}

// Whether a value named `value` in the tables is a path.
inline bool isPathValue(std::string_view value) {
    return value == "FILE" || value == "DIR" || value == "FILE..." || value == "PREFIX";
}

// The command's own arguments with every path made absolute: one that is not
// is counted from `launchDir`, the folder the command was typed in. The app
// works from its own folder (main() moves there, and the paths of the settings
// are counted from it), so without this `--out out.png` landed next to the
// binary. Every path gets the system's separators (platform::systemPath). An
// empty value stays empty. Call after requireKnownFlags.
inline std::vector<std::string> withAbsolutePaths(const Command& command, int argc, char** argv,
                                                  const std::filesystem::path& launchDir) {
    const auto absolute = [&](const std::string& value) {
        const std::filesystem::path p(value);
        if (value.empty()) return value;
        return platform::systemPath(p.is_absolute() ? value : (launchDir / p).lexically_normal().string());
    };
    std::vector<std::string> out;
    out.reserve(static_cast<std::size_t>(argc));
    const Flag* flag = nullptr;
    for (int i = 0; i < argc; ++i) {
        const std::string arg = argv[i];
        if (i == 0) { out.push_back(arg); continue; }
        if (i == 1 && !command.operand.empty()) {
            out.push_back(isPathValue(command.operand) ? absolute(arg) : arg);
            continue;
        }
        if (arg.starts_with("--")) {
            flag = findFlag(command, arg);
            out.push_back(arg);
            continue;
        }
        out.push_back(flag && isPathValue(flag->value) ? absolute(arg) : arg);
    }
    return out;
}

// The operand of a command that has one (requireKnownFlags has seen it).
inline const char* operandOf(int argc, char** argv) { return argc > 1 ? argv[1] : ""; }

// ── The help ─────────────────────────────────────────────────────────────────

inline std::string padded(std::string text, std::size_t width) {
    if (text.size() < width) text.append(width - text.size(), ' ');
    return text;
}

// The flags of one command, the --debug-... ones left out.
inline std::string helpOf(const Command& command) {
    std::string text = "image_generator " + std::string(command.name);
    if (!command.operand.empty()) text += " " + std::string(command.operand);
    std::vector<std::pair<std::string, std::string_view>> rows;
    std::size_t width = 0;
    for (const auto& group : command.groups)
        for (const Flag& f : group) {
            if (f.debug) continue;
            std::string left = std::string(f.name) + (f.value.empty() ? "" : " " + std::string(f.value));
            width = std::max(width, left.size());
            rows.emplace_back(std::move(left), f.help);
        }
    if (!rows.empty()) text += " [flags]";
    text += "\n  " + std::string(command.summary) + "\n";
    if (!rows.empty()) text += "\nFlags:\n";
    for (const auto& [left, help] : rows) text += "  " + padded(left, width + 2) + std::string(help) + "\n";
    return text;
}

// The commands, one line each.
inline std::string overview() {
    std::string text = "image_generator                    opens the window\n"
                       "image_generator COMMAND [flags]    runs one command without the window\n"
                       "image_generator help COMMAND       the flags of a command\n"
                       "image_generator --version          which build this is\n";
    const auto left = [](const Command& c) {
        return std::string(c.name) + (c.operand.empty() ? "" : " " + std::string(c.operand));
    };
    std::size_t width = 0;
    for (const Command& c : kCommands) width = std::max(width, left(c).size());
    for (const bool testing : {false, true}) {
        text += testing ? "\nFor testing:\n" : "\nCommands:\n";
        for (const Command& c : kCommands)
            if (c.testing == testing) text += "  " + padded(left(c), width + 2) + std::string(c.summary) + "\n";
    }
    text += "\nA command prints its log to the console and to a file of the logs folder, named\n"
            "on its last line, and ends with\n"
            "exit code 0 when it worked, 1 on an error, 130 when it was stopped (Ctrl+C).\n"
            "A path that is not absolute is counted from the folder the command is typed in.\n";
    return text;
}

// The help of a topic: a command ("generate", "train list") or the first word
// of several ("train"). Throws when it names none.
inline std::string helpOfTopic(const std::string& topic) {
    std::string text;
    for (const Command& c : kCommands)
        if (c.name == topic || c.name.starts_with(topic + " ")) text += (text.empty() ? "" : "\n") + helpOf(c);
    if (text.empty()) throw BadCommandLine("help: no command named " + topic);
    return text;
}

// The text to print when the command line asks for help, else nothing:
// `help`, `help COMMAND`, `--help` or `-h` alone or after a command.
inline std::optional<std::string> helpAsked(int argc, char** argv) {
    const auto isHelp = [](std::string_view w) { return w == "--help" || w == "-h"; };
    if (argc < 2) return std::nullopt;
    int from = 1, to = argc;   // the words that name the topic
    if (std::string_view(argv[1]) == "help") {
        from = 2;
    } else {
        const auto at = std::find_if(argv + 1, argv + argc, isHelp);
        if (at == argv + argc) return std::nullopt;
        to = static_cast<int>(at - argv);
    }
    std::vector<std::string> words;
    for (int i = from; i < to && words.size() < 2 && !std::string_view(argv[i]).starts_with("-"); ++i)
        words.emplace_back(argv[i]);
    if (words.empty()) return overview();
    // "info a.png --help": the second word is the operand, not a part of the name.
    if (words.size() == 2) {
        const std::string two = words[0] + " " + words[1];
        if (std::any_of(std::begin(kCommands), std::end(kCommands), [&](const Command& c) { return c.name == two; }))
            return helpOf(*std::find_if(std::begin(kCommands), std::end(kCommands),
                                        [&](const Command& c) { return c.name == two; }));
        if (std::string_view(argv[1]) == "help") throw BadCommandLine("help: no command named " + two);
    }
    return helpOfTopic(words[0]);
}

} // namespace headless
