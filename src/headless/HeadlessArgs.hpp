#pragma once
#include "../gallery/ImageMetadata.hpp"
#include "../import/PythonEnvPlan.hpp"
#include "../inpaint/InpaintMask.hpp"
#include "../sd/GenerationParams.hpp"
#include "../sd/SdSampler.hpp"

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

// The command line of the headless modes. No ONNX Runtime, no files: covered by
// domain_tests. The modes themselves are in GoldenRun.cpp; the settings of a run
// taken from an image's data (--from-image) are sd::applyRecord (sd/RecordParams.hpp).
namespace headless {

// Return the value following `key` in argv, or `def` if the flag is absent.
//
// Throws when the flag is there without a value: last argument, or followed by
// another "--flag". A shell that drops an empty argument turns `--neg "" --seed 5`
// into `--neg --seed 5`; that used to run with "--seed" as the negative prompt
// and a random seed.
inline const char* argValue(int argc, char** argv, std::string_view key, const char* def = nullptr) {
    for (int i = 1; i < argc; ++i) {
        if (key != argv[i]) continue;
        if (i + 1 >= argc || std::string_view(argv[i + 1]).starts_with("--"))
            throw std::invalid_argument("missing value for " + std::string(key)
                                        + " (leave the flag out for an empty value)");
        return argv[i + 1];
    }
    return def;
}

// The same for a flag that has several names (--out / --output): every mode
// takes the same ones. Throws when two of them are given.
inline const char* argValueAny(int argc, char** argv, std::initializer_list<std::string_view> keys,
                               const char* def = nullptr) {
    const char*      found = nullptr;
    std::string_view foundKey;
    for (std::string_view key : keys) {
        const char* v = argValue(argc, argv, key);
        if (!v) continue;
        if (found)
            throw std::invalid_argument(std::string(foundKey) + " and " + std::string(key)
                                        + " are the same flag: give one of them");
        found    = v;
        foundKey = key;
    }
    return found ? found : def;
}

// Every value that follows one of `keys`, up to the next "--flag" (--in a.png
// b.png c.png). The flag may be given several times: the values add up, in
// their order on the command line.
inline std::vector<std::string> argValues(int argc, char** argv, std::initializer_list<std::string_view> keys) {
    std::vector<std::string> values;
    for (int i = 1; i < argc; ++i) {
        if (std::find(keys.begin(), keys.end(), std::string_view(argv[i])) == keys.end()) continue;
        while (i + 1 < argc && !std::string_view(argv[i + 1]).starts_with("--")) values.emplace_back(argv[++i]);
    }
    return values;
}

// How many times `key` is on the command line. argValue() reads the first one
// only: a flag that makes no sense twice is checked with this.
inline int argCount(int argc, char** argv, std::string_view key) {
    int n = 0;
    for (int i = 1; i < argc; ++i)
        if (key == argv[i]) ++n;
    return n;
}

// Throws when `key` is given more than once, `why` saying what one is for
// ("the headless run takes one LoRA"). Before, the others were dropped
// without a word.
inline void requireAtMostOnce(int argc, char** argv, std::string_view key, std::string_view why) {
    const int n = argCount(argc, argv, key);
    if (n > 1)
        throw std::invalid_argument(std::string(key) + " is given " + std::to_string(n)
                                    + " times: " + std::string(why));
}

inline bool hasFlag(int argc, char** argv, std::string_view key) {
    for (int i = 1; i < argc; ++i)
        if (key == argv[i]) return true;
    return false;
}

// How many values follow a flag on the command line.
enum class FlagValues {
    None,      // a switch: --hires
    One,       // --prompt "a cat"
    Optional,  // --headless-info [FILE]
    Many,      // --in a.png b.png c.png
};

struct KnownFlag {
    std::string_view name;
    FlagValues       values;
};

// Every flag a headless mode reads, whatever the mode, with the number of
// values it takes. A flag added to a mode goes here too: one that is missing
// is refused at its first use.
inline constexpr KnownFlag kKnownFlags[] = {
    // the modes
    {"--headless-generate", FlagValues::None}, {"--headless-sequence", FlagValues::One},
    {"--headless-upscale", FlagValues::None},  {"--headless-detail", FlagValues::None},
    {"--headless-detect", FlagValues::None},   {"--headless-canny", FlagValues::None},
    {"--headless-sheet", FlagValues::None},    {"--headless-recolour", FlagValues::None},
    {"--headless-info", FlagValues::Optional}, {"--headless-gpu-info", FlagValues::None},
    {"--headless-python-env", FlagValues::One}, {"--headless-train", FlagValues::None},
    {"--headless-train-list", FlagValues::None}, {"--headless-train-delete", FlagValues::One},
    {"--keep-lora", FlagValues::None},
    // a training
    {"--dataset", FlagValues::One}, {"--name", FlagValues::One}, {"--trigger", FlagValues::One},
    {"--preset", FlagValues::One},  {"--check-only", FlagValues::None}, {"--length", FlagValues::One},
    {"--checkpoint", FlagValues::One}, {"--config", FlagValues::One}, {"--replace", FlagValues::None},
    // the files of a mode
    {"--in", FlagValues::Many},  {"--input", FlagValues::Many},
    {"--out", FlagValues::One},  {"--output", FlagValues::One},
    {"--out-dir", FlagValues::One}, {"--json", FlagValues::One},
    // a generation
    {"--model", FlagValues::One},       {"--prompt", FlagValues::One},
    {"--neg", FlagValues::One},         {"--from-image", FlagValues::One},
    {"--seed", FlagValues::One},        {"--steps", FlagValues::One},
    {"--sampler", FlagValues::One},     {"--schedule", FlagValues::One},
    {"--guidance", FlagValues::One},    {"--cfg-rescale", FlagValues::One},
    {"--images", FlagValues::One},      {"--contact-sheet", FlagValues::None},
    {"--width", FlagValues::One},       {"--height", FlagValues::One},
    {"--init", FlagValues::One},        {"--strength", FlagValues::One},
    {"--mask", FlagValues::One},        {"--mask-fill", FlagValues::One},
    {"--mask-feather", FlagValues::One}, {"--extend", FlagValues::One},
    {"--region", FlagValues::One},      {"--region-base", FlagValues::One},
    {"--lora", FlagValues::One},        {"--lora-scale", FlagValues::One},
    {"--lora-dir", FlagValues::One},
    {"--controlnet", FlagValues::One},        {"--control-image", FlagValues::One},
    {"--control-strength", FlagValues::One},  {"--control-canny", FlagValues::None},
    {"--control-canny-low", FlagValues::One}, {"--control-canny-high", FlagValues::One},
    {"--control-pose", FlagValues::None},     {"--control-pose-hands", FlagValues::None},
    {"--control-depth", FlagValues::None},
    {"--detector", FlagValues::One},          {"--detector-dir", FlagValues::One},
    {"--hires", FlagValues::None},            {"--no-hires", FlagValues::None},
    {"--hires-scale", FlagValues::One},       {"--hires-strength", FlagValues::One},
    {"--hires-steps", FlagValues::One},       {"--hires-mode", FlagValues::One},
    {"--hires-upscaler", FlagValues::One},    {"--hires-upscaler-cpu", FlagValues::None},
    {"--then-upscale", FlagValues::One},
    {"--no-generation-data", FlagValues::None}, {"--cancel-after-steps", FlagValues::One},
    {"--repeat", FlagValues::One},
    {"--save-latent", FlagValues::One},       {"--save-cond", FlagValues::One},
    // the other modes
    {"--upscaler", FlagValues::One}, {"--upscaler-dir", FlagValues::One},
    {"--scale", FlagValues::One},    {"--cell", FlagValues::One},
    {"--colour", FlagValues::One},   {"--chain", FlagValues::None},
    {"--low", FlagValues::One},      {"--high", FlagValues::One},
    {"--task", FlagValues::One},     {"--hands", FlagValues::None},
    {"--face", FlagValues::None},    {"--no-faces", FlagValues::None},
    {"--max", FlagValues::One},      {"--boxes", FlagValues::One},
    {"--boxes-only", FlagValues::None},
};

// Throws on an argument that is no part of a headless command line, before
// anything is loaded:
// - one that starts with "--" and is no flag of a headless mode. Before, such a
//   flag was passed over without a word: `--cfg 1` (the flag is --guidance) ran
//   at the default guidance and ended with exit code 0 (QA pass 23). A value
//   never starts with "--" (see argValue), so every such argument is a flag;
// - a word that is the value of no flag. Before, it was passed over too: a
//   prompt that lost its quotes on the way (`--prompt a stone house by a lake`)
//   ran with the prompt "a" and the image was taken for a fault of the model
//   (QA pass 25).
// A flag without its value is not this function's matter: argValue says so
// when the flag is read.
inline void requireKnownFlags(int argc, char** argv) {
    const KnownFlag* flag   = nullptr;   // the flag the words are read after
    int              values = 0;         // how many it has got so far
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg.starts_with("--")) {
            const auto it = std::find_if(std::begin(kKnownFlags), std::end(kKnownFlags),
                                         [&](const KnownFlag& k) { return k.name == arg; });
            if (it == std::end(kKnownFlags)) throw std::invalid_argument("unknown flag " + std::string(arg));
            flag   = it;
            values = 0;
            continue;
        }
        const std::string word = "unexpected word \"" + std::string(arg) + "\"";
        if (!flag) throw std::invalid_argument(word + ": it follows no flag");
        if (flag->values == FlagValues::None)
            throw std::invalid_argument(word + " after " + std::string(flag->name) + ", which takes no value");
        if (flag->values != FlagValues::Many && values >= 1)
            throw std::invalid_argument(word + " after " + std::string(flag->name) + " " + argv[i - 1]
                                        + ": a value with spaces needs quotes");
        ++values;
    }
}

// True when the command line asks for a headless mode (a --headless-* flag).
inline bool asksHeadless(int argc, char** argv) {
    for (int i = 1; i < argc; ++i)
        if (std::string_view(argv[i]).starts_with("--headless-")) return true;
    return false;
}

// The value of --seed. "N": that seed (negative = a random one, as before).
// "+N": the seed of the image given with --from-image, plus N; `recordSeed` is
// that seed, absent without --from-image. Throws on anything else.
inline std::int64_t resolveSeed(std::string_view arg, const std::optional<std::int64_t>& recordSeed) {
    const bool relative = arg.starts_with('+');
    const std::string_view digits = relative ? arg.substr(1) : arg;
    std::int64_t value = 0;
    const auto [end, ec] = std::from_chars(digits.data(), digits.data() + digits.size(), value);
    if (ec != std::errc{} || end != digits.data() + digits.size() || (relative && value < 0))
        throw std::invalid_argument("--seed: not a number: " + std::string(arg));
    if (!relative) return value;
    if (!recordSeed)
        throw std::invalid_argument("--seed " + std::string(arg)
                                    + " is counted from the seed of an image: give --from-image");
    return *recordSeed + value;
}

// The value of --headless-python-env: the state the import's Python
// environment is brought to. Throws on anything else.
inline pyenv::State pythonEnvStateOf(std::string_view arg) {
    if (const auto s = pyenv::stateFromId(arg)) return *s;
    throw std::invalid_argument("--headless-python-env: light or cuda, not " + std::string(arg));
}

// The values of --sampler and --schedule: the ids of sd/SdSampler.hpp. Throw
// on anything else.
inline Sampler samplerOf(std::string_view arg) {
    if (const auto s = sd::samplerFromId(arg)) return *s;
    throw std::invalid_argument("--sampler: dpmpp_2m, euler, euler_a or lcm, not " + std::string(arg));
}
inline NoiseSchedule scheduleOf(std::string_view arg) {
    if (const auto s = sd::scheduleFromId(arg)) return *s;
    throw std::invalid_argument("--schedule: karras, normal or sgm_uniform, not " + std::string(arg));
}

// The value of --mask-fill: "original", "surroundings", "noise", "colour"
// (mid-grey) or "colour:RRGGBB". Throws on anything else.
struct MaskFillChoice {
    MaskFill      fill   = MaskFill::Original;
    std::uint32_t colour = inpaint::kDefaultFillColour;
};
inline MaskFillChoice maskFillOf(std::string_view arg) {
    if (arg == "original")     return {MaskFill::Original};
    if (arg == "surroundings") return {MaskFill::Surroundings};
    if (arg == "noise")        return {MaskFill::Noise};
    if (arg == "colour")       return {MaskFill::Colour};
    if (arg.starts_with("colour:"))
        if (const auto colour = inpaint::colourFromHex(arg.substr(7))) return {MaskFill::Colour, *colour};
    throw std::invalid_argument("--mask-fill: original, surroundings, noise, colour or colour:RRGGBB, not "
                                + std::string(arg));
}

// The value of --mask-feather: the soft edge in pixels, 0 to inpaint::kMaxFeather.
// Throws on anything else.
inline int maskFeatherOf(std::string_view arg) {
    int value = 0;
    const auto [end, ec] = std::from_chars(arg.data(), arg.data() + arg.size(), value);
    if (ec != std::errc{} || end != arg.data() + arg.size() || value < 0 || value > inpaint::kMaxFeather)
        throw std::invalid_argument("--mask-feather: a number of pixels from 0 to "
                                    + std::to_string(inpaint::kMaxFeather) + ", not " + std::string(arg));
    return value;
}

// The value of --extend: the pixels added on each side of the source, as
// "left=256,right=128" (left, top, right, bottom; each at most once, 0 to
// outpaint::kMaxExtend). Throws on anything else.
inline outpaint::Sides extendOf(std::string_view arg) {
    const auto bad = [&] {
        return std::invalid_argument("--extend: sides as left=256,right=128 (left, top, right, bottom; 0 to "
                                     + std::to_string(outpaint::kMaxExtend) + " pixels), not "
                                     + std::string(arg));
    };
    outpaint::Sides sides;
    bool seen[4] = {false, false, false, false};
    if (arg.empty()) throw bad();
    while (!arg.empty()) {
        const auto comma = arg.find(',');
        const std::string_view item = arg.substr(0, comma);
        arg = comma == std::string_view::npos ? std::string_view{} : arg.substr(comma + 1);
        if (comma != std::string_view::npos && arg.empty()) throw bad();   // a comma at the end
        const auto eq = item.find('=');
        if (eq == std::string_view::npos) throw bad();
        const std::string_view name = item.substr(0, eq), digits = item.substr(eq + 1);
        int value = 0;
        const auto [end, ec] = std::from_chars(digits.data(), digits.data() + digits.size(), value);
        if (ec != std::errc{} || end != digits.data() + digits.size() || value < 0
            || value > outpaint::kMaxExtend)
            throw bad();
        int which = -1;
        if      (name == "left")   which = 0;
        else if (name == "top")    which = 1;
        else if (name == "right")  which = 2;
        else if (name == "bottom") which = 3;
        if (which < 0 || seen[which]) throw bad();
        seen[which] = true;
        (which == 0 ? sides.left : which == 1 ? sides.top : which == 2 ? sides.right : sides.bottom) = value;
    }
    return sides;
}

// One number of --region / --region-base: all of `text`, nothing after it.
inline bool fractionOf(std::string_view text, float& out) {
    const std::string copy(text);
    if (copy.empty() || copy.front() == ' ' || copy.front() == '\t') return false;
    char* end = nullptr;
    out = std::strtof(copy.c_str(), &end);
    return end == copy.c_str() + copy.size();
}

// One value of --region: a rectangle in fractions of the image and the text of
// what is drawn there, as "left,top,right,bottom:text" ("0,0,0.5,1:an elf" is
// the left half). The text is everything after the first colon. The rectangle
// itself is checked with the others (region::check). Throws on anything else.
inline region::Region regionOf(std::string_view arg) {
    const auto bad = [&] {
        return std::invalid_argument("--region: left,top,right,bottom:text with the four numbers in fractions "
                                     "of the image (0,0,0.5,1:an elf is the left half), not " + std::string(arg));
    };
    const auto colon = arg.find(':');
    if (colon == std::string_view::npos) throw bad();
    std::string_view numbers = arg.substr(0, colon);
    region::Region r;
    r.text = std::string(arg.substr(colon + 1));
    while (!r.text.empty() && r.text.front() == ' ') r.text.erase(r.text.begin());
    while (!r.text.empty() && r.text.back() == ' ')  r.text.pop_back();
    if (r.text.empty()) throw bad();
    float* const fields[4] = {&r.x0, &r.y0, &r.x1, &r.y1};
    for (int i = 0; i < 4; ++i) {
        const auto comma = numbers.find(',');
        if ((comma == std::string_view::npos) != (i == 3)) throw bad();   // four numbers, no more
        if (!fractionOf(numbers.substr(0, comma), *fields[i])) throw bad();
        numbers = comma == std::string_view::npos ? std::string_view{} : numbers.substr(comma + 1);
    }
    return r;
}

// The value of --region-base: the weight of the prompt alone over the whole
// image, 0 to region::kMaxBase. Throws on anything else.
inline float regionBaseOf(std::string_view arg) {
    float value = 0.0f;
    if (!fractionOf(arg, value) || !(value >= 0.0f) || value > region::kMaxBase)
        throw std::invalid_argument("--region-base: a weight from 0 to 0.9, not " + std::string(arg));
    return value;
}

// region::check for the regions of a command line: the message names the flag
// (QA pass 20, A7: "regions: 5 given, 4 at most" did not say which one).
inline void checkRegions(const std::vector<region::Region>& regions, float base) {
    try {
        region::check(regions, base);
    } catch (const std::invalid_argument& e) {
        throw std::invalid_argument(std::string("--region: ") + e.what());
    }
}

// One line of a --headless-sequence file cut into its words, as a shell would
// for these cases: words separated by blanks, a word in "double" or 'single'
// quotes kept whole (an empty "" gives an empty word). A backslash is dropped
// and keeps the next character as it is only before a double quote (in double
// quotes or outside), and outside quotes before a single quote or a blank;
// anywhere else it is a character like another, so a Windows path keeps its
// separators (C:\dir\file, \\server\share). A word in double quotes cannot end with a
// backslash. A line that is blank or starts with '#' gives no word. Throws on
// a quote left open. A UTF-8 byte order mark at the start of the line is
// skipped: the first line of a file written by a Windows tool has one, and it
// made the first word an unknown flag, ignored without a message (QA pass 20,
// B1: the `--model` of line 1).
inline std::vector<std::string> splitLine(std::string_view line) {
    std::vector<std::string> words;
    if (line.starts_with("\xEF\xBB\xBF")) line.remove_prefix(3);
    std::size_t i = 0;
    const auto blank = [](char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
    while (i < line.size() && blank(line[i])) ++i;
    if (i == line.size() || line[i] == '#') return words;
    while (i < line.size()) {
        while (i < line.size() && blank(line[i])) ++i;
        if (i == line.size()) break;
        std::string word;
        while (i < line.size() && !blank(line[i])) {
            const char c = line[i++];
            if (c == '\'' || c == '"') {
                bool closed = false;
                while (i < line.size()) {
                    char d = line[i++];
                    if (d == c) { closed = true; break; }
                    if (c == '"' && d == '\\' && i < line.size() && line[i] == '"') d = line[i++];
                    word += d;
                }
                if (!closed)
                    throw std::invalid_argument("a quote is left open in: " + std::string(line));
            } else if (c == '\\' && i < line.size()
                       && (line[i] == '"' || line[i] == '\'' || blank(line[i]))) {
                word += line[i++];
            } else {
                word += c;
            }
        }
        words.push_back(std::move(word));
    }
    return words;
}

} // namespace headless
