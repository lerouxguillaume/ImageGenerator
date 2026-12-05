#pragma once
#include <array>
#include <vector>

// What a detector finds in an image, as values the rest of the app can use
// without knowing which model found them. Positions are fractions of the image
// (0 = left / top edge, 1 = right / bottom edge), so a result does not depend
// on the size it is later drawn at. Headless: no OpenCV, no ONNX Runtime.
// docs/10_pipeline/detection.md
namespace detect {

// A point with the model's confidence, 0 to 1.
struct Keypoint {
    float x     = 0.0f;
    float y     = 0.0f;
    float score = 0.0f;
    bool operator==(const Keypoint&) const = default;
};

// A point the model is not confident about is not drawn and not used.
inline constexpr float kVisibleScore = 0.3f;
inline bool visible(const Keypoint& k) { return k.score >= kVisibleScore; }

struct Box {
    float x0 = 0.0f, y0 = 0.0f, x1 = 0.0f, y1 = 0.0f;
    float score = 0.0f;
    bool operator==(const Box&) const = default;
};

// The same in pixels of some image: what the decoders work in before the
// result is turned into fractions.
struct PixelBox {
    float x0 = 0.0f, y0 = 0.0f, x1 = 0.0f, y1 = 0.0f;
    float score = 0.0f;
};
struct PixelPoint {
    float x = 0.0f, y = 0.0f, score = 0.0f;
};

// One person, in the layout the pose ControlNets were trained on (OpenPose).
inline constexpr std::size_t kBodyPoints = 18;
inline constexpr std::size_t kHandPoints = 21;
inline constexpr std::size_t kFacePoints = 68;
inline constexpr std::size_t kFootPoints = 6;

// Indices into Person::body.
enum BodyPoint : std::size_t {
    Nose, Neck,
    RightShoulder, RightElbow, RightWrist,
    LeftShoulder, LeftElbow, LeftWrist,
    RightHip, RightKnee, RightAnkle,
    LeftHip, LeftKnee, LeftAnkle,
    RightEye, LeftEye, RightEar, LeftEar,
};

struct Person {
    Box box;   // where the person was found; the whole image when none was
    std::array<Keypoint, kBodyPoints> body{};
    std::array<Keypoint, kHandPoints> leftHand{};    // wrist, then four points per finger from the thumb
    std::array<Keypoint, kHandPoints> rightHand{};
    std::array<Keypoint, kFacePoints> face{};
    std::array<Keypoint, kFootPoints> feet{};        // left: big toe, small toe, heel; then right
    bool operator==(const Person&) const = default;
};

struct Pose {
    std::vector<Person> people;
    // false: the detector found no person and the joints were looked for in
    // the whole image, as one person. Usual on drawn characters; right when
    // one figure fills the frame, wrong otherwise.
    bool personFound = true;
    bool operator==(const Pose&) const = default;
};

// How near each part of an image is, as a grid of its own size (the model's,
// not the image's): 1 = the nearest part of this image, 0 = the farthest. Row by
// row from the top left. Relative to the image: two maps cannot be compared.
struct DepthMap {
    int                width  = 0;
    int                height = 0;
    std::vector<float> nearness;   // width x height values, 0 to 1
    bool operator==(const DepthMap&) const = default;
};

} // namespace detect
