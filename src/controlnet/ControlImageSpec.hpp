#pragma once
#include <string>
#include <variant>
#include <vector>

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
// `crop`: an image of another shape than the run is cut to the run's shape,
// centred (cropToShape), in place of black bars. Set for a depth ControlNet
// (givenFor): the bars are "far away" to it, as for a photo's depth below
// (decided 2026-12-08). An image made before has none and keeps its bars.
struct AsGiven {
    bool crop = false;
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

// A photo: how near each part of it is, estimated and drawn in greys, white
// for the nearest (sd::detectDepth, sd::drawDepth). `detector` is the id of a
// depth detector; empty as for PoseOf.
// A photo of another shape than the run is cut to the run's shape, centred
// (cropToShape): black bars mean "far away" to a depth ControlNet, which drew
// them as flat bands (QA pass 17, J3; decided 2026-12-08). `bars` is the way
// of before, kept for an image made then and run again from its data.
struct DepthOf {
    std::string detector;
    bool        bars = false;
    bool operator==(const DepthOf&) const = default;
};

using ImageSpec = std::variant<AsGiven, CannyEdges, PoseOf, DepthOf>;

// The name the generation data stores: "" for AsGiven, "canny", "pose",
// "depth".
std::string recordName(const ImageSpec& spec);

// What the Info column says before the file name: "", "edges of ", "pose of "
// or "depth of ".
std::string sourcePhrase(const ImageSpec& spec);

// The id of the detector a spec names; "" when it names none or runs none.
std::string detectorOf(const ImageSpec& spec);

// The same spec with what a record did not hold replaced by the defaults (the
// thresholds of an image made before they were recorded).
ImageSpec withDefaults(const ImageSpec& spec);

// ── What the CONTROLNET card holds ───────────────────────────────────────────

// The card's choice of how the image is read. Stored by name (methodName).
enum class ImageMethod {
    AsGiven,   // "none"
    Canny,     // "canny"
    Pose,      // "pose": body only
    Depth,     // "depth"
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
    std::string detector;                         // Pose, Depth: the detector's id (of that task); empty = the first installed
    bool operator==(const CardSettings&) const = default;
};

// ── What a ControlNet reads, and what the card offers for it ─────────────────

// The kind of control image a ControlNet was trained on.
enum class Reads {
    Unknown,   // the name does not say: every method is offered
    Edges,     // white lines on black (canny)
    Pose,      // an OpenPose skeleton
    Depth,     // a depth map, white for the nearest
};

// Read from the ControlNet's folder name, whatever the case: "canny" is Edges,
// "pose" (so "openpose" too) is Pose, "depth" is Depth. controlnet.json does
// not record it.
Reads readsFromName(const std::string& id);

// A control image given as it is to a ControlNet that reads a pose or a depth
// map: what to say, in case it is a photo (the headless run cannot tell; in the
// window the card's button says what is done with the image). "" when there is
// nothing to say: edges, an unknown kind, or a method that makes the image.
std::string asGivenWarning(Reads reads, const ImageSpec& spec);

// The spec of a new run with a ControlNet of this kind: an image given as it is
// is cut to the run's shape for a depth ControlNet, and gets bars for the
// others (edges and a pose are drawn on black, which says nothing to them). A
// spec that makes the image is returned as it is. Not for a spec read from an
// image's generation data, which says how that image was made.
ImageSpec givenFor(Reads reads, ImageSpec spec);

// A run of few steps with a strong ControlNet comes out flat and grey (seen on
// SDXL with the Lightning 4-step LoRA: flat at 1.0, grey at 0.75, right at
// 0.5; docs/10_pipeline/controlnet.md). What the CONTROLNET card says then,
// "" otherwise: at kFewSteps steps or fewer and a strength above kFewStepsStrength.
inline constexpr int   kFewSteps         = 8;
inline constexpr float kFewStepsStrength = 0.5f;
std::string fewStepsNote(int steps, float strength);

// The choices the card's method button goes through for a ControlNet of this
// kind, in order. "Already a control image" is always the last. The photo
// method of another kind is not offered: its control image would be one the
// ControlNet was not trained on.
std::vector<ImageMethod> methodsFor(Reads reads);

// Which kinds of detector are installed.
struct DetectorsInstalled {
    bool pose  = false;
    bool depth = false;
};

// The method after a click on the button: the next of methodsFor(reads) after
// `current` (the first when `current` is not one of them). A method whose
// detector is not installed is skipped.
ImageMethod nextMethod(Reads reads, ImageMethod current, DetectorsInstalled installed);

// The method after the user chose another ControlNet: a photo method becomes
// the photo method of the new kind; "already a control image" and an unknown
// kind keep `current`.
ImageMethod methodForNet(Reads reads, ImageMethod current);

// ── An image of another shape than the run ───────────────────────────────────

// Where an image of srcW x srcH goes in a box of boxW x boxH so that it keeps
// its shape: as large as fits, centred, the rest of the box left black (bars
// on two sides). An image of the box's shape, to the pixel after rounding,
// takes the whole box. Sizes under 1 are read as 1.
struct Placement {
    int x = 0, y = 0, w = 0, h = 0;
    bool operator==(const Placement&) const = default;
};
Placement fitInside(int srcW, int srcH, int boxW, int boxH);

// The part of an image of srcW x srcH that has the shape of a box of boxW x
// boxH: as large as fits, centred, in the image's own pixels (what is outside
// is cut). An image of the box's shape (as fitInside reads it) is taken whole.
Placement cropToShape(int srcW, int srcH, int boxW, int boxH);

// The same for an image that keeps its own pixels (a control image given as it
// is): the canvas of the box's shape that holds it whole, and where it goes in
// it. An image of the box's shape (as fitInside reads it) is its own canvas.
struct Padding {
    int canvasW = 0, canvasH = 0, x = 0, y = 0;
    bool operator==(const Padding&) const = default;
};
Padding padToShape(int srcW, int srcH, int boxW, int boxH);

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
