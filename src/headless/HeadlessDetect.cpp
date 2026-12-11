#include "HeadlessDetect.hpp"

#include "CommandSettings.hpp"
#include "HeadlessArgs.hpp"
#include "../detect/DetectorCatalog.hpp"
#include "../detect/PoseDrawing.hpp"
#include "../detect/PoseJson.hpp"
#include "../managers/Logger.hpp"
#include "../sd/ort/ControlImage.hpp"
#include "../sd/ort/DepthDetector.hpp"
#include "../sd/ort/PoseDetector.hpp"

#include <cstddef>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

using namespace headless;

int runCanny(int argc, char** argv) {
    const char* in  = inputArg(argc, argv, "");
    const char* out = outputArg(argc, argv, "");
    if (!*in || !*out)
        throw std::invalid_argument("canny needs --in and --out");
    const cv::Mat photo = cv::imread(in, cv::IMREAD_COLOR);
    if (photo.empty()) throw std::invalid_argument(std::string("could not read ") + in);
    int w = photo.cols, h = photo.rows, low = sd::kCannyLow, high = sd::kCannyHigh;
    if (auto v = argValue(argc, argv, "--width"))  w    = intOf("--width", v, 1);
    if (auto v = argValue(argc, argv, "--height")) h    = intOf("--height", v, 1);
    if (auto v = argValue(argc, argv, "--canny-low"))  low  = intOf("--canny-low", v);
    if (auto v = argValue(argc, argv, "--canny-high")) high = intOf("--canny-high", v);
    if (!cv::imwrite(out, sd::cannyEdges(photo, w, h, low, high)))
        throw std::invalid_argument(std::string("could not write ") + out);
    std::cout << "canny OK: " << out << "\n";
    return 0;
}

int runDetect(int argc, char** argv) {
    const char* in  = inputArg(argc, argv, "");
    const char* out = outputArg(argc, argv, "");
    if (!*in || !*out)
        throw std::invalid_argument("detect needs --in and --out");
    const Settings settings = readSettings(argc, argv);
    Logger::info(settingsLine(settings));
    const std::string dir = folderOf(argc, argv, "--detectors-dir", settings.config.detectorDir).string();
    const char* id       = argValue(argc, argv, "--detector");
    const char* taskArg  = argValue(argc, argv, "--task");
    detect::Task task = detect::Task::Pose;
    if (taskArg) {
        if (std::string(taskArg) == detect::taskName(detect::Task::Depth)) task = detect::Task::Depth;
        else if (std::string(taskArg) != detect::taskName(detect::Task::Pose))
            throw std::invalid_argument(std::string("--task is pose or depth, not ") + taskArg);
    }
    const detect::Catalog catalog = detect::scan(dir);
    for (const detect::Rejected& r : catalog.rejected)
        std::cerr << "detector not usable: " << r.reason << "\n";
    // A detector named without a task: the task is the detector's.
    if (id && !taskArg)
        for (const detect::DetectorInfo& d : catalog.detectors)
            if (d.id == id) task = d.task;
    const std::string what = detect::taskName(task);
    const detect::DetectorInfo* detector = detect::select(catalog.detectors, task, id ? id : "");
    if (!detector) throw std::invalid_argument("no " + what + " detector in " + dir);
    if (id && detector->id != id) throw std::invalid_argument("no " + what + " detector named " + id);

    const cv::Mat image = cv::imread(in, cv::IMREAD_COLOR);
    if (image.empty()) throw std::invalid_argument(std::string("could not read ") + in);
    int w = image.cols, h = image.rows;
    if (auto v = argValue(argc, argv, "--width"))  w = intOf("--width", v, 1);
    if (auto v = argValue(argc, argv, "--height")) h = intOf("--height", v, 1);

    if (task == detect::Task::Depth) {
        const detect::DepthMap depth = sd::detectDepth(image, *detector);
        if (!cv::imwrite(out, sd::drawDepth(depth, w, h)))
            throw std::invalid_argument(std::string("could not write ") + out);
        std::cout << "detect OK: " << out << "  (" << detector->id << ", depth estimated at "
                  << depth.width << "x" << depth.height << ")\n";
        return 0;
    }

    const detect::Pose pose = sd::detectPose(image, *detector);
    detect::DrawOptions options;
    options.hands = hasFlag(argc, argv, "--hands");
    options.face  = hasFlag(argc, argv, "--face");
    if (!cv::imwrite(out, sd::drawPose(detect::layoutPose(pose, w, h, options), w, h)))
        throw std::invalid_argument(std::string("could not write ") + out);
    if (const char* jsonPath = argValue(argc, argv, "--json")) {
        std::ofstream file(jsonPath, std::ios::binary);
        file << detect::poseToJson(pose).dump(1) << "\n";
        if (!file) throw std::invalid_argument(std::string("could not write ") + jsonPath);
    }

    std::size_t seen = 0;
    for (const detect::Person& p : pose.people)
        for (const detect::Keypoint& k : p.body) seen += detect::visible(k) ? 1 : 0;
    std::cout << "detect OK: " << out << "  (" << detector->id << ", "
              << (pose.personFound ? std::to_string(pose.people.size()) + " person(s)"
                                   : std::string("no person found, whole image read as one"))
              << ", " << seen << " of " << pose.people.size() * detect::kBodyPoints << " body joints seen)\n";
    return 0;
}
