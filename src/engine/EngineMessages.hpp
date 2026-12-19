#pragma once
// The messages between the app and the engine (engine/protocol.md), as the app
// writes and reads them. The one place of their names and fields on this side;
// the engine's is engine/messages.py. No process and no thread here:
// domain_tests covers it.
#include "../failure/Failure.hpp"

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace engine {

// The version of engine/protocol.md this app speaks (PROTOCOL_VERSION in
// engine/__init__.py is the same number). An engine of another one is refused.
inline constexpr int kProtocolVersion = 7;

// ── What the app sends ───────────────────────────────────────────────────────

// 77 tokens of a prompt and the weight of each, as prompt_chunks cut them.
struct Chunk {
    std::vector<std::int64_t> ids;
    std::vector<float>        weights;
    // The same chunk for a second text encoder (SDXL), whose padding is
    // another id. Empty for a model with one encoder: the field is not sent.
    std::vector<std::int64_t> ids2;
};

struct JobImage {
    std::int64_t seed = 0;     // for the engine's log only: the noise is in the file
    std::string  noise;        // N(0,1), float32, 4 x height/8 x width/8 values
    std::string  output;       // where the engine writes 8-bit RGB, height x width x 3
    std::string  hiresNoise;   // the noise of the second pass, at its size; empty: a job without one
};

// An upscaler and the way an image is given to it, tile by tile, as the app
// cut it (engine::tilePlanOf). The path is UTF-8.
struct TilePlan {
    std::string model;         // the upscaler's .safetensors file
    int         scale  = 0;    // what the app takes the upscaler to enlarge by: another one is refused
    int         tileWidth  = 0;   // of every tile, in the image's pixels
    int         tileHeight = 0;
    std::vector<int> xs;       // where the tiles start, along each side
    std::vector<int> ys;
    // The weight of a tile's pixels at a side that touches a neighbour, from
    // its edge inwards, in the result's pixels; 1 past it.
    std::vector<float> ramp;
    bool        onCpu = false; // on the processor, whatever the engine's device
    bool operator==(const TilePlan&) const = default;
};

// A second pass at a larger size: what the first pass made is enlarged, then
// run again down a part of the pass's own noise levels.
struct JobHires {
    // kHiresLatent (the latent is enlarged) | kHiresPixel (the image it
    // decodes to) | kHiresUpscaler (that image, by an upscaler first)
    std::string mode;
    int         width  = 0;    // of the pass and of the image written, in pixels
    int         height = 0;
    // The enlargement, in what is enlarged (latent cells, or pixels): resized
    // to resizeWidth x resizeHeight, of which the pass keeps its own size from
    // (left, top). With an upscaler, the resize of its result.
    int resizeWidth  = 0;
    int resizeHeight = 0;
    int left = 0;
    int top  = 0;
    int steps     = 0;         // the noise levels of the pass
    int startStep = 0;         // where it starts down them
    std::optional<TilePlan> upscaler = {};   // kHiresUpscaler only: over the first pass's image
    bool operator==(const JobHires&) const = default;
};
inline constexpr std::string_view kHiresLatent   = "latent";
inline constexpr std::string_view kHiresPixel    = "pixel";
inline constexpr std::string_view kHiresUpscaler = "upscaler";

// A LoRA of the run: its file, whole path, and how strongly it is applied.
struct JobLora {
    std::string path;
    float       strength = 1.0f;
};

// A job with everything decided. The paths are UTF-8.
struct Job {
    std::string modelDir;
    int         width  = 0;
    int         height = 0;
    int         steps  = 0;
    std::string sampler;       // the app's ids (sd::samplerId, sd::scheduleId)
    std::string schedule;
    float       guidance         = 0.0f;
    float       negativeGuidance = 0.0f;   // resolved: never the "0 = the same" of GenerationParams
    float       cfgRescale       = 0.0f;
    int         cropTop  = 0;
    int         cropLeft = 0;
    std::vector<Chunk>    prompt;
    std::vector<Chunk>    negative;
    std::vector<JobLora>  loras;           // in the run's order; none: the plain model
    std::vector<JobImage> images;
    // An Edit: the image the run starts from, a file of 8-bit RGB at the job's
    // size (height x width x 3), and the step it starts at. Empty and 0: from
    // noise alone. Never a source with a start at 0, which reads nothing of it.
    std::string source;
    int         startStep = 0;
    std::optional<JobHires> hires;         // none: one pass; with it, each image has its hiresNoise
    // Each step comes with the image as the run sees it (Step::latent), for
    // the picture of the image forming: asked only by who shows it.
    bool preview = false;
};

// An image enlarged by an upscaler, tile by tile as the app cut it
// (engine::upscaleOf). The paths are UTF-8.
struct UpscaleRequest {
    std::string input;         // the image: 8-bit RGB, height x width x 3
    int         width  = 0;
    int         height = 0;
    std::string output;        // the result, the same form, the plan's scale times each side
    TilePlan    plan;
};

// One line each, without its end of line. ASCII only. They throw
// failure::Error when a text is not UTF-8 (a path the app read wrongly): no
// line is then sent.
std::string loadLine(std::int64_t id, const std::string& modelDir);
std::string releaseLine(std::int64_t id);
std::string cancelLine(std::int64_t id);
std::string jobLine(std::int64_t id, const Job& job);
std::string upscaleLine(std::int64_t id, const UpscaleRequest& request);

// ── What the engine sends ────────────────────────────────────────────────────

struct Ready {
    int                                protocol = 0;
    std::map<std::string, std::string> versions;     // python, torch, diffusers, ...
    std::string                        deviceKind;   // "cuda" | "cpu"
    std::string                        deviceName;
    std::string                        deviceRuntime;   // "CUDA 13.2"; may be empty
    int                                deviceMemoryMb = 0;
};

// In place of Ready; the engine then exits.
struct Fatal {
    std::string kind;       // kFatal...
    std::string message;
};
inline constexpr std::string_view kFatalEnvironment = "environment";
inline constexpr std::string_view kFatalDevice      = "device";
inline constexpr std::string_view kFatalInternal    = "internal";

struct Beat {};

struct Stage {
    std::int64_t id = 0;
    std::string  stage;     // kStage...
};
inline constexpr std::string_view kStageLoading      = "loading_model";
inline constexpr std::string_view kStageApplyingLoras = "applying_loras";   // only when the model's weights change
inline constexpr std::string_view kStageEncodingText = "encoding_text";
inline constexpr std::string_view kStageEncodingImage = "encoding_image";   // an Edit's source
inline constexpr std::string_view kStageDenoising    = "denoising";
inline constexpr std::string_view kStageHiresUpscaling = "hires_upscaling";   // the upscaler of a second pass
inline constexpr std::string_view kStageHiresDenoising = "hires_denoising";   // the second pass, its enlargement first
inline constexpr std::string_view kStageDecoding     = "decoding_image";

struct Step {
    std::int64_t id    = 0;
    int          image = 0;   // from 1
    int          step  = 0;   // from 1
    int          steps = 0;
    // For a job that asked for its preview: the clean image this step
    // estimated, 4 planes of latentWidth x latentHeight cells, as
    // preview::toFrame takes it. Empty otherwise.
    std::vector<float> latent       = {};
    int                latentWidth  = 0;
    int                latentHeight = 0;
};

// A tile of an upscale is done.
struct Tile {
    std::int64_t id    = 0;
    int          tile  = 0;   // from 1
    int          tiles = 0;
};

struct ImageWritten {
    std::int64_t id    = 0;
    int          image = 0;
    std::string  path;
    int          width  = 0;
    int          height = 0;
};

// An image that could not be made: a part gave values that are not numbers.
struct Skipped {
    std::int64_t id    = 0;
    int          image = 0;
    std::string  part;      // "unet" | "vae"
    std::string  message;
};

struct Done {
    std::int64_t id      = 0;
    bool         stopped = false;
    // A job's: how many images were written, how many skipped.
    int images  = 0;
    int skipped = 0;
    // A release's: what the engine still holds of the card and what the card
    // has, in MiB.
    int reservedMb = 0;
    int freeMb     = 0;
    int totalMb    = 0;
};

struct Failed {
    std::optional<std::int64_t> id;   // none: a line in which no id could be read
    std::string                 kind; // kFailure...
    std::string                 message;
};
inline constexpr std::string_view kFailureOutOfMemory = "out_of_memory";
inline constexpr std::string_view kFailureModelLoad   = "model_load";
inline constexpr std::string_view kFailureBadInput    = "bad_input";
inline constexpr std::string_view kFailureInternal    = "internal";

using Message = std::variant<Ready, Fatal, Beat, Stage, Step, Tile, ImageWritten, Skipped, Done, Failed>;

// One line of the engine. A failure for a line that is not a message of this
// protocol (not JSON, a type this app does not know, a field missing or of
// another type): its text is for the log. A field this app does not know is
// passed over: the version number is what says an engine cannot be read.
failure::Result<Message> parse(std::string_view line);

// The request a message is about; none for Ready, Fatal, Beat and a Failed
// without an id.
std::optional<std::int64_t> idOf(const Message& message);

// A `failed` in the app's own terms: the card full, something of the user's
// (a model that cannot be loaded, a request refused), or the rest. The
// engine's sentence is the user's text.
failure::Failure failureOf(const Failed& failed);

} // namespace engine
