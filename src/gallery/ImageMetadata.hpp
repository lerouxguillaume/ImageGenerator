#pragma once
#include "../outpaint/OutpaintPlan.hpp"
#include "../prompt/Prompt.hpp"
#include "../region/RegionPlan.hpp"
#include "../controlnet/ControlImageSpec.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

// Generation data saved inside each generated PNG: what produced the image, so
// it can be shown and reused later. Headless (no Qt, no OpenCV, no ONNX
// Runtime), covered by domain_tests.
//
// A generated file carries two text chunks, placed right after the PNG header:
//   "image_generator"  this app's own record, as JSON (kRecordKeyword);
//   "parameters"       the same settings as the text other tools read
//                      (kParametersKeyword).
// The file is the only record: there is no database or side file.
namespace gallery {

inline constexpr const char* kRecordKeyword     = "image_generator";
inline constexpr const char* kParametersKeyword = "parameters";
inline constexpr int         kRecordVersion     = 1;

// What only the caller of the pipeline knows. A run without it writes no
// generation data at all: the golden harness relies on that to keep its files
// byte-identical (docs/golden_harness.md).
struct GenerationSource {
    Prompt      prompt;      // as typed, before the model's quality boosters
    std::string modelId;     // stable model id (models::Entry::id)
    std::string modelName;   // display name at the time of the run
    bool operator==(const GenerationSource&) const = default;
};

struct RecordLora {
    std::string file;        // file name only, no directory
    float       scale = 1.0f;
};

// One image. Values are the ones the pipeline used, which can differ from the
// ones asked for (a size reverted to the model's own, a clamped hires scale,
// hires ignored on a model that cannot do it).
struct GenerationRecord {
    int version = kRecordVersion;

    // From the caller.
    Prompt      prompt;
    std::string modelId;
    std::string modelName;

    // From the pipeline.
    std::string modelType;          // "sd15" | "sdxl"
    std::string compiledPrompt;     // the strings given to the text encoders
    std::string compiledNegative;
    std::int64_t seed = 0;          // of this image (a batch uses seed + index)
    int   steps       = 0;
    // Ids of sampling/SdSampler.hpp. An image made before the choice existed has
    // neither key and reads as these defaults, which is what made it.
    std::string sampler  = "dpmpp_2m";
    std::string schedule = "karras";
    float cfg         = 0.0f;
    float negativeCfg = 0.0f;       // as set: 0 = same as cfg
    float cfgRescale  = 0.0f;
    int   width       = 0;          // size of the base pass, in pixels
    int   height      = 0;
    std::vector<RecordLora> loras;

    struct Hires {
        bool        enabled  = false;
        std::string mode;           // "pixel" | "latent" | "upscaler", as run
        float       scale    = 1.0f;   // as run (after the SDXL clamp)
        float       strength = 0.0f;
        int         steps    = 0;      // as set: 0 = same as `steps`
        int         width    = 0;      // size of the saved image
        int         height   = 0;
        std::string upscaler;       // "upscaler" mode: upscaler id (file stem)
        std::string upscalerName;   // and its display name at the time
        // Sharpen detail: the file the pass was given to. Empty when it ran
        // inside the generation.
        std::string source = {};
    } hires;

    struct Img2Img {
        bool        enabled  = false;
        std::string source;         // file name of the source image
        float       strength = 1.0f;
        bool        inpaint  = false;  // only a painted area was regenerated
        std::string fill;           // inpainting: "" = the area started from the source, "surroundings", "colour", "noise"
        int         feather  = -1;  // inpainting: the soft edge asked for, in pixels; -1 = the one of the size
        std::string fillColour;     // fill "colour": six hex digits
        std::string mask;           // inpainting: file name of the mask, when it came from a file
        outpaint::Sides extend;     // outpainting: pixels added on each side of the source, as run
    } img2img;

    // A prompt per region: the regions
    // as run, their texts as given (the prompt above is the main one), and the
    // weight of the main prompt alone. Empty: one prompt for the image.
    std::vector<region::Region> regions;
    float                       regionBase = 0.0f;

    // ControlNet: the image followed a control image.
    struct Control {
        bool        enabled  = false;
        std::string model;          // ControlNet id (folder name)
        std::string modelName;      // its display name at the time
        std::string source;         // file name of the image given
        // What was done to that image: nothing, or its edges (thresholds of 0
        // = made before they were recorded).
        controlnet::ImageSpec image;
        float       strength = 1.0f;
    } control;

    // Set on a file made by the Upscale button: the image is another one,
    // enlarged. Everything above is then the data of that source image, copied
    // as it was.
    struct Upscale {
        bool        enabled = false;
        std::string model;          // upscaler id (file stem)
        std::string modelName;      // its display name at the time
        int         scale   = 0;    // as applied: 2 with a x4 model shrunk by half
        std::string source;         // file name of the source image
        int         width   = 0;    // size of the saved image
        int         height  = 0;
    } upscale;

    // Set on a file made by the detailer: faces (and hands) of another image
    // redrawn one by one and laid back. Everything above is the data of that
    // source image, copied as it was.
    struct Detail {
        bool        enabled  = false;
        std::string source;         // file name of the source image
        std::string detector;       // detector id (folder name)
        float       strength = 0.0f;   // of each redraw
        int         faces    = 0;      // how many were redrawn
        int         hands    = 0;
    } detail;

    // Set on a file made by Recolour: a painted area of another image given a
    // new colour. Everything above is the data of that source image, copied as
    // it was.
    struct Recolour {
        bool        enabled = false;
        std::string source;         // file name of the source image
        std::string colour;         // six hex digits
    } recolour;

    // Set on a record read from another tool's "parameters" text
    // (recordFromParametersText): the file has no record of the app's. Not
    // written to JSON: an image made from it has the app's own record. The
    // model is then a name only (modelName; modelId and modelType empty), the
    // typed prompt empty (the compiled strings hold the text), a hires
    // upscaler a name only (hires.upscalerName), the source of an Edit unknown.
    struct OtherTool {
        bool        enabled = false;
        // The sampler as written when the app has none of that name; sampler
        // and schedule above are then the defaults. Empty when it has.
        std::string sampler;
    } otherTool;
};

// JSON text of a record. Never throws: bytes that are not UTF-8 (a file name in
// a legacy code page) are replaced.
std::string recordToJson(const GenerationRecord& record);

// Lenient read: a missing or wrong-typed field keeps its default. nullopt when
// the text is not a JSON object or carries no "version".
std::optional<GenerationRecord> recordFromJson(const std::string& json);

// The settings as the "parameters" text written by the common Stable Diffusion
// tools: prompt (LoRAs appended as <lora:name:strength>), "Negative prompt:"
// line, then "Steps: .., Sampler: .., CFG scale: .., Seed: .., Size: .., ...".
std::string recordToParametersText(const GenerationRecord& record);

// The record of a "parameters" text as A1111, Forge and the tools that follow
// them write it (and recordToParametersText above): the prompt lines, then
// the lines from "Negative prompt:", then one line of "Key: value" pairs
// separated by commas, a value with a comma in double quotes. Read: Steps
// (required), Sampler and Schedule type, CFG scale, Seed, Size, Model, CFG
// Rescale, Denoising strength, Hires upscale / steps / upscaler / resize, and
// the <lora:name:weight> tags of the prompt (taken out of it into `loras`,
// as name.safetensors). Any other key is left. otherTool.enabled is set.
// nullopt when the last line has no "Steps" with a whole number.
std::optional<GenerationRecord> recordFromParametersText(const std::string& text);

// Insert a text chunk right after the header chunk of an encoded PNG. Pure
// ASCII text goes in a tEXt chunk, anything else in an uncompressed iTXt chunk
// (UTF-8). Returns false and leaves `png` untouched when `png` is not a PNG or
// the keyword is not valid (1 to 79 printable ASCII characters).
bool insertPngText(std::vector<unsigned char>& png,
                   const std::string& keyword, const std::string& text);

// Text of the first tEXt / iTXt chunk with this keyword found before the image
// data. nullopt when there is none, when the chunk is damaged (bad CRC), when
// it is compressed, or when the bytes / file are not a readable PNG. Does not
// decode the picture.
std::optional<std::string> readPngText(const std::vector<unsigned char>& png,
                                       const std::string& keyword);
std::optional<std::string> readPngText(const std::filesystem::path& file,
                                       const std::string& keyword);

// Add both chunks of `record` to an encoded PNG. False when `png` is not a PNG
// (it is then left untouched).
[[nodiscard]] bool embedRecord(std::vector<unsigned char>& png, const GenerationRecord& record);

// The record of a file written by this app; nullopt for any other image.
// What relies on the image being the app's own (its history, Detail, the
// epoch sheet, Upscale and Recolour copying it) reads this one.
std::optional<GenerationRecord> readRecord(const std::filesystem::path& file);

// readRecord(), else the "parameters" text of another tool
// (recordFromParametersText, otherTool.enabled set). For what shows or reuses
// the settings: Info, Open in Create, info, --from-image.
std::optional<GenerationRecord> readAnyRecord(const std::filesystem::path& file);

// CRC-32 as PNG uses it (ISO 3309), exposed for the tests.
std::uint32_t crc32(const unsigned char* data, std::size_t size);

} // namespace gallery
