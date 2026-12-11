#include "PoseDetector.hpp"
#include "SmallModel.hpp"
#include "SdTiming.hpp"
#include "../../detect/ImageFit.hpp"
#include "../../detect/PoseLayout.hpp"
#include "../../detect/SimccDecode.hpp"
#include "../../detect/YoloxDecode.hpp"
#include "../../managers/Logger.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

namespace sd {

namespace {

PixelFormat pixelFormat(const detect::StageInfo& stage) { return {stage.rgb, stage.mean, stage.scale}; }

// Stage 1: the boxes of the people, in pixels of the image, best first.
std::vector<detect::PixelBox> findPeople(const cv::Mat& bgr, const detect::StageInfo& stage, SmallModel& model) {
    const detect::Letterbox fit = detect::letterbox(bgr.cols, bgr.rows, stage.inputW, stage.inputH);
    cv::Mat input(stage.inputH, stage.inputW, CV_8UC3, cv::Scalar(stage.pad, stage.pad, stage.pad));
    cv::Mat content;
    cv::resize(bgr, content, {fit.contentW, fit.contentH}, 0, 0, cv::INTER_LINEAR);
    content.copyTo(input(cv::Rect(0, 0, fit.contentW, fit.contentH)));

    std::vector<float> planes;
    imageToPlanes(input, {0, 0, stage.inputW, stage.inputH}, pixelFormat(stage), planes);
    const std::vector<SmallTensor> outputs = model.run(planes, {1, 3, stage.inputH, stage.inputW});
    const SmallTensor& out = outputs.front();
    if (out.shape.size() != 3 || out.shape[0] != 1)
        throw std::runtime_error("Detector: unexpected output shape of the person model (expected [1, rows, values])");

    detect::YoloxParams params;
    params.classIndex = stage.classIndex;
    params.nms        = stage.nms;
    params.scoreMin   = stage.scoreMin;
    params.candidateMin = std::min(params.candidateMin, stage.scoreMin);
    std::vector<detect::PixelBox> boxes = detect::decodeYolox(
        out.data.data(), static_cast<std::size_t>(out.shape[1]), static_cast<std::size_t>(out.shape[2]),
        stage.inputW, stage.inputH, params).orThrow();
    for (detect::PixelBox& box : boxes) box = detect::toImage(box, fit, bgr.cols, bgr.rows);
    // A box squeezed to nothing against the border is not a person.
    std::erase_if(boxes, [](const detect::PixelBox& b) { return !(b.x1 - b.x0 >= 2.0f) || !(b.y1 - b.y0 >= 2.0f); });
    return boxes;
}

// Stage 2: the joints of the person in `box`, positions in pixels of the image.
std::vector<detect::Keypoint> findJoints(const cv::Mat& bgr, const detect::PixelBox& box,
                                         const detect::StageInfo& stage, SmallModel& model) {
    const detect::Crop crop = detect::personCrop(box, stage.inputW, stage.inputH, stage.boxPadding);
    // Pixel (x, y) of the model's input reads the image at the place its
    // centre falls on; outside the image it reads black.
    const double sx = crop.width / stage.inputW, sy = crop.height / stage.inputH;
    const cv::Mat inputToImage = (cv::Mat_<double>(2, 3) << sx, 0.0, crop.left + 0.5 * sx - 0.5,
                                                            0.0, sy, crop.top + 0.5 * sy - 0.5);
    cv::Mat input;
    cv::warpAffine(bgr, input, inputToImage, {stage.inputW, stage.inputH},
                   cv::INTER_LINEAR | cv::WARP_INVERSE_MAP, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));

    std::vector<float> planes;
    imageToPlanes(input, {0, 0, stage.inputW, stage.inputH}, pixelFormat(stage), planes);
    const std::vector<SmallTensor> outputs = model.run(planes, {1, 3, stage.inputH, stage.inputW});
    if (outputs.size() < 2)
        throw std::runtime_error("Detector: the keypoint model has fewer than two outputs");
    const SmallTensor& xs = outputs[0];
    const SmallTensor& ys = outputs[1];
    if (xs.shape.size() != 3 || ys.shape.size() != 3 || xs.shape[0] != 1 || ys.shape[0] != 1
        || xs.shape[1] != ys.shape[1] || xs.shape[1] < 1)
        throw std::runtime_error("Detector: unexpected output shapes of the keypoint model");
    const std::vector<detect::PixelPoint> points = detect::decodeSimcc(
        xs.data.data(), static_cast<std::size_t>(xs.shape[2]), ys.data.data(),
        static_cast<std::size_t>(ys.shape[2]), static_cast<std::size_t>(xs.shape[1]), stage.split).orThrow();

    std::vector<detect::Keypoint> joints;
    joints.reserve(points.size());
    for (const detect::PixelPoint& p : points) {
        const detect::PixelPoint inImage = detect::toImage(p, crop, stage.inputW, stage.inputH);
        joints.push_back({inImage.x, inImage.y, inImage.score});
    }
    return joints;
}

template <std::size_t N>
void toFractions(std::array<detect::Keypoint, N>& points, float w, float h) {
    for (detect::Keypoint& k : points) { k.x /= w; k.y /= h; }
}

} // namespace

detect::Pose detectPose(const cv::Mat& bgr, const detect::DetectorInfo& detector, std::stop_token stopToken) {
    if (bgr.empty() || bgr.type() != CV_8UC3)
        throw std::runtime_error("Detector: the image is empty or not 8-bit colour");
    const detect::PoseModels& models = detect::poseModels(detector);
    detect::Pose stopped{{}, false};
    const float w = static_cast<float>(bgr.cols), h = static_cast<float>(bgr.rows);

    const auto t0 = Clock::now();
    Logger::info("=== detect pose === " + detector.name + " (" + detector.id + "), image "
                 + std::to_string(bgr.cols) + "x" + std::to_string(bgr.rows));

    std::vector<detect::PixelBox> boxes;
    {
        SmallModel people(models.person.onnxFile, SmallModelDevice::Cpu, "detector-person");
        if (stopToken.stop_requested()) return stopped;
        boxes = findPeople(bgr, models.person, people);
    }   // released before the next model is loaded
    detect::Pose pose;
    pose.personFound = !boxes.empty();
    if (boxes.empty()) boxes.push_back({0.0f, 0.0f, w, h, 0.0f});
    if (boxes.size() > kMaxPeople) boxes.resize(kMaxPeople);
    Logger::info(pose.personFound
                     ? "Detector: " + std::to_string(boxes.size()) + " person(s) found in " + fmtMs(t0)
                     : "Detector: no person found in " + fmtMs(t0) + ", the whole image is read as one");

    if (stopToken.stop_requested()) return stopped;
    SmallModel joints(models.keypoints.onnxFile, SmallModelDevice::Cpu, "detector-keypoints");
    for (const detect::PixelBox& box : boxes) {
        if (stopToken.stop_requested()) return stopped;
        detect::Person person =
            detect::personFromCocoWholeBody(findJoints(bgr, box, models.keypoints, joints)).orThrow();
        toFractions(person.body, w, h);
        toFractions(person.leftHand, w, h);
        toFractions(person.rightHand, w, h);
        toFractions(person.face, w, h);
        toFractions(person.feet, w, h);
        person.box = {box.x0 / w, box.y0 / h, box.x1 / w, box.y1 / h, box.score};
        pose.people.push_back(person);
    }
    Logger::info("Detector done in " + fmtMs(t0));
    return pose;
}

} // namespace sd
