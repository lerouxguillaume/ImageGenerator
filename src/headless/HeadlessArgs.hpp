#pragma once
#include "BadCommandLine.hpp"
#include "../gallery/ImageMetadata.hpp"
#include "../import/PythonEnvPlan.hpp"
#include "../inpaint/InpaintMask.hpp"
#include "../prompt/PromptBoosters.hpp"
#include "../prompt/PromptCompiler.hpp"
#include "../prompt/PromptForRun.hpp"
#include "../prompt/PromptParser.hpp"
#include "../sd/core/GenerationParams.hpp"
#include "../sd/core/RecordParams.hpp"
#include "../sampling/SdSampler.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

// The readers of a command line's values. No ONNX Runtime, no files: covered by
// domain_tests. The commands and the flags of each are in CommandLine.hpp, what
// a command does in the Headless*.cpp files; the settings of a run taken from an image's
// data (--from-image) are sd::applyRecord (sd/core/RecordParams.hpp).
namespace headless {

// The prompts a command gives the text encoders. --prompt and --neg are read
// as the window reads the prompt panel (PromptParser::parse) and compiled as it
// compiles them (prompt::compileForRun, with the model's quality boosters;
// PromptCompiler::compileNegative); no tokenizer: a prompt typed on a command
// line has no blocks. One not given is the image's own compiled string when
// there is an image (`record`: --from-image, detail's source), kept as it is,
// else empty. `added`: the boosters --prompt did not have, for the log.
struct CommandPrompts {
    std::string              positive, negative;
    std::vector<std::string> added;
};
inline CommandPrompts commandPrompts(const char* prompt, const char* neg, const std::vector<std::string>& boosters,
                                     ModelType type, const gallery::GenerationRecord* record) {
    CommandPrompts out;
    if (prompt) {
        const Prompt typed = PromptParser::parse(prompt);
        out.positive = prompt::compileForRun(typed, boosters, nullptr, type);
        out.added    = boostersToAdd(typed, boosters);
    } else if (record) {
        out.positive = record->compiledPrompt;
    }
    if (neg)         out.negative = PromptCompiler::compileNegative(PromptParser::parse("", neg));
    else if (record) out.negative = record->compiledNegative;
    return out;
}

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
            throw BadCommandLine("missing value for " + std::string(key)
                                        + " (leave the flag out for an empty value)");
        return argv[i + 1];
    }
    return def;
}

// The file a command reads and the one it writes have the same names in
// every command: --in and --out.
inline const char* inputArg(int argc, char** argv, const char* def = nullptr) {
    return argValue(argc, argv, "--in", def);
}
inline const char* outputArg(int argc, char** argv, const char* def = nullptr) {
    return argValue(argc, argv, "--out", def);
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
        throw BadCommandLine(std::string(key) + " is given " + std::to_string(n)
                                    + " times: " + std::string(why));
}

inline bool hasFlag(int argc, char** argv, std::string_view key) {
    for (int i = 1; i < argc; ++i)
        if (key == argv[i]) return true;
    return false;
}

// The value of a flag that takes a whole number, all of `text` and nothing
// after it, at least `min`. Throws on anything else: std::atoi read `--steps
// abc` as 0 and the run went on.
inline int intOf(std::string_view flag, std::string_view text, int min = std::numeric_limits<int>::min()) {
    int value = 0;
    const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (ec != std::errc{} || end != text.data() + text.size() || value < min)
        throw BadCommandLine(std::string(flag) + ": a whole number"
                                    + (min == std::numeric_limits<int>::min() ? "" : " from " + std::to_string(min))
                                    + ", not " + std::string(text));
    return value;
}

// The same for a number with decimals (0.5, 7, 1e-1). Not a number and
// infinity are refused.
inline float floatOf(std::string_view flag, std::string_view text) {
    const std::string copy(text);
    char* end = nullptr;
    const float value = std::strtof(copy.c_str(), &end);
    if (copy.empty() || copy.front() == ' ' || copy.front() == '\t' || end != copy.c_str() + copy.size()
        || !std::isfinite(value))
        throw BadCommandLine(std::string(flag) + ": a number, not " + copy);
    return value;
}

// The value of --hires-mode. Throws on anything else: before, an unknown mode
// was read as pixel.
inline UpscaleMode hiresModeOf(std::string_view arg) {
    if (const auto mode = sd::hiresModeFromId(arg)) return *mode;
    throw BadCommandLine("--hires-mode: pixel, latent or upscaler, not " + std::string(arg));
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
        throw BadCommandLine("--seed: not a number: " + std::string(arg));
    if (!relative) return value;
    if (!recordSeed)
        throw BadCommandLine("--seed " + std::string(arg)
                                    + " is counted from the seed of an image: give --from-image");
    return *recordSeed + value;
}

// python-env takes no operand: which packages is the computer's. A state, as
// it took until 2026-12-18, is refused with the reason; any other word is
// refused as for every command (requireKnownFlags).
inline void refusePythonEnvState(std::string_view arg) {
    if (pyenv::stateFromId(arg))
        throw BadCommandLine("python-env: no state is chosen any more (the packages are those of this computer: "
                             "the CUDA ones on Windows with an NVIDIA card); type python-env alone");
}

// The values of --sampler and --schedule: the ids of sampling/SdSampler.hpp. Throw
// on anything else.
inline Sampler samplerOf(std::string_view arg) {
    if (const auto s = sd::samplerFromId(arg)) return *s;
    throw BadCommandLine("--sampler: dpmpp_2m, euler, euler_a or lcm, not " + std::string(arg));
}
inline NoiseSchedule scheduleOf(std::string_view arg) {
    if (const auto s = sd::scheduleFromId(arg)) return *s;
    throw BadCommandLine("--schedule: karras, normal or sgm_uniform, not " + std::string(arg));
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
    throw BadCommandLine("--mask-fill: original, surroundings, noise, colour or colour:RRGGBB, not "
                                + std::string(arg));
}

// The value of --mask-feather: the soft edge in pixels, 0 to inpaint::kMaxFeather.
// Throws on anything else.
inline int maskFeatherOf(std::string_view arg) {
    int value = 0;
    const auto [end, ec] = std::from_chars(arg.data(), arg.data() + arg.size(), value);
    if (ec != std::errc{} || end != arg.data() + arg.size() || value < 0 || value > inpaint::kMaxFeather)
        throw BadCommandLine("--mask-feather: a number of pixels from 0 to "
                                    + std::to_string(inpaint::kMaxFeather) + ", not " + std::string(arg));
    return value;
}

// The value of --extend: the pixels added on each side of the source, as
// "left=256,right=128" (left, top, right, bottom; each at most once, 0 to
// outpaint::kMaxExtend). Throws on anything else.
inline outpaint::Sides extendOf(std::string_view arg) {
    const auto bad = [&] {
        return BadCommandLine("--extend: sides as left=256,right=128 (left, top, right, bottom; 0 to "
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
        return BadCommandLine("--region: left,top,right,bottom:text with the four numbers in fractions "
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
        throw BadCommandLine("--region-base: a weight from 0 to 0.9, not " + std::string(arg));
    return value;
}

// region::check for the regions of a command line: the message names the flag
// (QA pass 20, A7: "regions: 5 given, 4 at most" did not say which one).
inline void checkRegions(const std::vector<region::Region>& regions, float base) {
    if (const auto checked = region::check(regions, base); !checked)
        throw BadCommandLine("--region: " + checked.failure().userText);
}

// One line of a sequence file cut into its words, as a shell would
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
                    throw BadCommandLine("a quote is left open in: " + std::string(line));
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
