#pragma once
#include "../gallery/ImageMetadata.hpp"
#include "../sd/GenerationParams.hpp"
#include "../sd/SdSampler.hpp"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

// The command line of the headless modes, and the settings of a run taken from
// the generation data of an image (--from-image). No ONNX Runtime, no files:
// covered by domain_tests. The modes themselves are in GoldenRun.cpp.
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

// The value of --mask-fill: "original" or "surroundings". Throws on anything else.
inline MaskFill maskFillOf(std::string_view arg) {
    if (arg == "original")     return MaskFill::Original;
    if (arg == "surroundings") return MaskFill::Surroundings;
    throw std::invalid_argument("--mask-fill: original or surroundings, not " + std::string(arg));
}

// The settings of a run, from the generation data of an image: what the Reuse
// button of the window puts back, as far as it is in the record itself. The
// files (model, LoRAs, source image, ControlNet and its image) are recorded by
// name only: the caller finds them (GoldenRun.cpp). Flags given on the command
// line are applied after this and win.
inline void applyRecord(const gallery::GenerationRecord& r, GenerationParams& p) {
    p.seed                  = r.seed;
    p.numSteps              = std::max(r.steps, 1);
    p.sampler               = sd::samplerFromId(r.sampler).value_or(Sampler::DpmPp2M);
    p.schedule              = sd::scheduleFromId(r.schedule).value_or(NoiseSchedule::Karras);
    p.guidanceScale         = r.cfg;
    p.negativeGuidanceScale = r.negativeCfg;
    p.cfgRescale            = r.cfgRescale;
    p.width                 = r.width;
    p.height                = r.height;
    p.hires.enabled         = r.hires.enabled;
    if (r.hires.enabled) {
        p.hires.mode     = r.hires.mode == "latent"   ? UpscaleMode::Latent
                         : r.hires.mode == "upscaler" ? UpscaleMode::Upscaler
                                                      : UpscaleMode::Pixel;
        p.hires.scale    = r.hires.scale;
        p.hires.strength = r.hires.strength;
        p.hires.steps    = r.hires.steps;
    }
    if (r.img2img.enabled) p.strength = r.img2img.strength;
    if (r.img2img.enabled && r.img2img.inpaint && r.img2img.fill == "surroundings")
        p.maskFill = MaskFill::Surroundings;
    if (r.control.enabled) {
        p.control.strength = r.control.strength;
        p.control.image    = controlnet::withDefaults(r.control.image);
    }
}

} // namespace headless
