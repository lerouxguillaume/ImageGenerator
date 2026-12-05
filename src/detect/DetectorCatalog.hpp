#pragma once
#include <array>
#include <filesystem>
#include <string>
#include <vector>

// Which detectors are installed and what each says about itself. A detector is
// a small model that reads an image and finds something in it (the joints of a
// person, for now); it is a folder with a detector.json and the .onnx files
// that file names. No SFML, no OpenCV and no ONNX Runtime, so domain_tests
// covers it. docs/10_pipeline/detection.md
namespace detect {

// What a detector finds.
enum class Task {
    Pose,   // the joints of the people in the image
};

// The output formats this version can read; a stage in another format makes
// its detector unusable.
inline constexpr const char* kFormatYolox = "yolox";   // object boxes (detect/YoloxDecode.hpp)
inline constexpr const char* kFormatSimcc = "simcc";   // keypoints (detect/SimccDecode.hpp)

// One model of a detector, and how an image is given to it.
struct StageInfo {
    std::string onnxFile;                  // full path
    std::string format;                    // kFormatYolox / kFormatSimcc
    int  inputW = 0;                       // the size of image the model reads
    int  inputH = 0;
    bool rgb    = true;                    // false: blue, green, red
    // value = (pixel - mean[c]) / scale[c], in the model's channel order.
    std::array<float, 3> mean{0.0f, 0.0f, 0.0f};
    std::array<float, 3> scale{1.0f, 1.0f, 1.0f};

    // yolox: the grey the input is filled with around the image, the class
    // kept, and the two thresholds.
    int   pad        = 114;
    int   classIndex = 0;
    float scoreMin   = 0.3f;
    float nms        = 0.45f;

    // simcc: bins per pixel, how much of the surroundings of a person's box is
    // shown, and the order of the points (detect/PoseLayout.hpp).
    float       split      = 2.0f;
    float       boxPadding = 1.25f;
    std::string layout;
};

struct DetectorInfo {
    std::string id;            // folder name; what settings and generation data store
    std::string dir;
    std::string name;          // shown to the user
    std::string description;   // one line: what it is good at
    Task        task = Task::Pose;
    // Pose, in two stages: where the people are, then the joints of each.
    StageInfo   person;
    StageInfo   keypoints;
    std::string source;        // where the files come from
    std::string license;
};

// Reads <dir>/detector.json. Unlike an upscaler's description nothing here has
// a default that can be guessed: a wrong size or colour order gives joints in
// the wrong places without any error. So it throws std::runtime_error, naming
// the folder and the reason, when the file is missing or is not a detector's,
// when a needed value is absent, of the wrong type or out of range, when a
// format or a layout is not known, or when a model file is not there.
DetectorInfo describe(const std::filesystem::path& dir);

struct Rejected {
    std::string id;       // folder name
    std::string reason;   // what describe() said
};
struct Catalog {
    std::vector<DetectorInfo> detectors;   // sorted by id
    std::vector<Rejected>     rejected;    // folders holding a detector.json that cannot be used
};

// The folders directly inside `dir`. Not recursive. A folder without a
// detector.json is not a detector and is left out silently; a missing or
// unreadable directory gives an empty catalog. Never throws.
Catalog scan(const std::filesystem::path& dir);

// The detector with this id for this task; with an empty id, or one that is not
// there, the first for the task; nullptr when there is none.
const DetectorInfo* select(const std::vector<DetectorInfo>& detectors, Task task, const std::string& id);

} // namespace detect
