#pragma once
#include <string>
#include <variant>

// How the control image of a ControlNet is made from the image the user gives,
// and what the CONTROLNET card holds. One description for the run, the PNG's
// generation data, config.json and the presets; their JSON is in
// ControlJson.hpp. No SFML, no OpenCV and no ONNX Runtime, so domain_tests
// covers it. docs/10_pipeline/controlnet.md
namespace controlnet {

// Default thresholds of the edge detection, as the usual canny preprocessors.
inline constexpr int kCannyLow  = 100;
inline constexpr int kCannyHigh = 200;

// ── What a run does to the image given ───────────────────────────────────────
// A new way to make a control image (a pose, a depth map) is one more
// alternative here, and one more case wherever an ImageSpec is visited.

// Nothing: the image is already a control image (edges, a depth map...).
struct AsGiven {
    bool operator==(const AsGiven&) const = default;
};

// A photo: its edges are detected (sd::cannyEdges). A gradient under `low` is
// never an edge, one over `high` always is. In a record read from a file, 0
// means the thresholds were not recorded.
struct CannyEdges {
    int low  = kCannyLow;
    int high = kCannyHigh;
    bool operator==(const CannyEdges&) const = default;
};

// A photo of people: their pose is detected and drawn as a skeleton
// (sd::detectPose, sd::drawPose). `detector` is the id of a pose detector
// (detect/DetectorCatalog.hpp); empty = the first one installed, which a run
// replaces by its id before anything is recorded.
struct PoseOf {
    std::string detector;
    bool        hands = false;   // the hands are drawn too
    bool operator==(const PoseOf&) const = default;
};

using ImageSpec = std::variant<AsGiven, CannyEdges, PoseOf>;

// The name the generation data stores: "" for AsGiven, "canny", "pose".
std::string recordName(const ImageSpec& spec);

// What the Info column says before the file name: "", "edges of " or
// "pose of ".
std::string sourcePhrase(const ImageSpec& spec);

// The same spec with what a record did not hold replaced by the defaults (the
// thresholds of an image made before they were recorded).
ImageSpec withDefaults(const ImageSpec& spec);

// ── What the CONTROLNET card holds ───────────────────────────────────────────

// The card's choice of how the image is read. Stored by name (methodName).
enum class ImageMethod {
    AsGiven,   // "none"
    Canny,     // "canny"
    Pose,      // "pose": with the first pose detector installed, body only
};

const char* methodName(ImageMethod method);
// false, with `out` untouched, for a name this version does not know.
bool methodFromName(const std::string& name, ImageMethod& out);

// The card without its on / off state: what config.json and a preset keep.
struct CardSettings {
    std::string id;                               // ControlNet (folder name)
    std::string image;                            // path of the image given
    ImageMethod method     = ImageMethod::Canny;
    float       edgeDetail = 0.4f;                // 0 to 1; Canny only, kept when another method is chosen
    float       strength   = 1.0f;                // 0 to 2
    bool operator==(const CardSettings&) const = default;
};

inline constexpr float kStrengthMax = 2.0f;

// The "Edge detail" slider (0 to 1) as the two thresholds of the edge
// detection: high = 300 - 250 x detail, low = high / 2 (0.4 gives 100 / 200,
// the defaults). More detail = lower thresholds = more lines.
CannyEdges cannyFromDetail(float detail);
// The slider position that gives these thresholds, 0 to 1.
float detailFromCanny(const CannyEdges& canny);

// What a run started from this card does to the image.
ImageSpec imageSpec(const CardSettings& card);

// The card set to what a record's image went through: the method, and the edge
// detail when the record holds the thresholds (an image made before they were
// recorded keeps the card's).
void applyImageSpec(const ImageSpec& spec, CardSettings& card);

// The values a card can hold: detail in 0 to 1, strength in 0 to kStrengthMax.
CardSettings clamped(CardSettings card);

} // namespace controlnet
