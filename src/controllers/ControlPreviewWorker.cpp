#include "ControlPreviewWorker.hpp"
#include "../managers/Logger.hpp"
#include "../sd/ort/ControlImage.hpp"

#include <filesystem>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

ControlPreviewWorker::ControlPreviewWorker() : thread_([this](std::stop_token stop) { run(stop); }) {}

ControlPreviewWorker::~ControlPreviewWorker() {
    thread_.request_stop();
    wake_.notify_all();
}

void ControlPreviewWorker::request(Request request) {
    {
        std::lock_guard lock(mutex_);
        waiting_ = std::move(request);
    }
    wake_.notify_all();
}

std::optional<ControlPreviewWorker::Result> ControlPreviewWorker::poll() {
    std::lock_guard lock(mutex_);
    std::optional<Result> out = std::move(finished_);
    finished_.reset();
    return out;
}

void ControlPreviewWorker::run(std::stop_token stop) {
    while (!stop.stop_requested()) {
        Request request;
        {
            std::unique_lock lock(mutex_);
            if (!wake_.wait(lock, stop, [this] { return waiting_.has_value(); })) return;
            // The wait above returns true only when waiting_ holds a request.
            request = std::move(*waiting_);   // NOLINT(bugprone-unchecked-optional-access)
            waiting_.reset();
        }
        Result result = make(request, stop);
        if (stop.stop_requested()) return;
        std::lock_guard lock(mutex_);
        finished_ = std::move(result);
    }
}

ControlPreviewWorker::Result ControlPreviewWorker::make(const Request& request, std::stop_token stop) {
    Result result;
    result.key = request.key;
    try {
        const cv::Mat image = cv::imread(request.imagePath, cv::IMREAD_COLOR);
        if (image.empty()) {
            result.unreadable = true;
            result.error      = "could not read the image";
            return result;
        }
        const int w = request.width, h = request.height;
        cv::Mat shown;
        // The run's own steps: the detector named, what it finds, the drawing.
        const controlnet::ImageSpec spec = sd::resolveControlSpec(request.spec, request.detectorDir);
        if (sd::needsDetector(spec)) {
            std::error_code ec;
            const auto changed = std::filesystem::last_write_time(request.imagePath, ec);
            const std::string detectedKey = request.imagePath + "|"
                + std::to_string(ec ? 0 : changed.time_since_epoch().count()) + "|"
                + std::to_string(image.cols) + "x" + std::to_string(image.rows) + "|"
                + controlnet::recordName(spec) + "|" + controlnet::detectorOf(spec);
            if (detectedKey != detectedKey_) {
                detectedKey_.clear();
                detected_ = sd::detectForControl(image, spec, {request.detectorDir, stop});
                if (stop.stop_requested()) return result;
                detectedKey_ = detectedKey;
            }
            shown = sd::drawControlImage(image, spec, detected_, w, h);
        } else {
            shown = sd::drawControlImage(image, spec, {}, w, h);
        }
        // An image given as it is keeps its own size in the run (each pass
        // stretches it): it is shown at the run's.
        if (shown.cols != w || shown.rows != h) cv::resize(shown, shown, {w, h}, 0, 0, cv::INTER_AREA);
        cv::Mat rgba;
        cv::cvtColor(shown, rgba, cv::COLOR_BGR2RGBA);
        result.width  = rgba.cols;
        result.height = rgba.rows;
        result.rgba.assign(rgba.data, rgba.data + rgba.total() * 4);
    } catch (const std::exception& e) {
        Logger::info(std::string("ControlNet preview: ") + e.what());
        result.error = e.what();
    }
    return result;
}
