#include "GuidePreview.hpp"

#include "../managers/Logger.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <filesystem>
#include <system_error>
#include <utility>

namespace window {

GuidePreview::GuidePreview(std::function<void(Result)> made)
    : made_(std::move(made)), thread_([this](const std::stop_token& stop) { run(stop); }) {}

GuidePreview::~GuidePreview() {
    thread_.request_stop();
    wake_.notify_all();
}

void GuidePreview::request(controlnet::PreviewRequest request, std::string detectorDir) {
    {
        const std::lock_guard lock(mutex_);
        waiting_ = Asked{std::move(request), std::move(detectorDir)};
    }
    wake_.notify_all();
}

void GuidePreview::run(const std::stop_token& stop) {
    while (!stop.stop_requested()) {
        std::optional<Asked> asked;
        {
            std::unique_lock lock(mutex_);
            if (!wake_.wait(lock, stop, [this] { return waiting_.has_value(); })) return;
            asked = std::exchange(waiting_, std::nullopt);
        }
        if (!asked) continue;
        Result result = make(*asked, stop);
        if (stop.stop_requested()) return;
        made_(std::move(result));
    }
}

GuidePreview::Result GuidePreview::make(const Asked& asked, const std::stop_token& stop) {
    const controlnet::PreviewRequest& what = asked.what;
    Result result;
    result.key = what.key;
    try {
        const cv::Mat image = cv::imread(what.image, cv::IMREAD_COLOR);
        if (image.empty()) {
            result.unreadable = true;
            result.error      = "could not read the image";
            return result;
        }
        // The run's own steps: the detector named, what it finds, the drawing.
        const controlnet::ImageSpec spec = sd::resolveControlSpec(what.spec, asked.detectorDir);
        cv::Mat shown;
        if (sd::needsDetector(spec)) {
            std::error_code ec;
            const auto changed = std::filesystem::last_write_time(what.image, ec);
            const std::string key = what.image + "|" + std::to_string(ec ? 0 : changed.time_since_epoch().count()) + "|"
                                    + std::to_string(image.cols) + "x" + std::to_string(image.rows) + "|"
                                    + controlnet::recordName(spec) + "|" + controlnet::detectorOf(spec);
            if (key != detectedKey_) {
                detectedKey_.clear();
                detected_ = sd::detectForControl(image, spec, {asked.detectorDir, stop});
                if (stop.stop_requested()) return result;
                detectedKey_ = key;
            }
            shown = sd::drawControlImage(image, spec, detected_, what.width, what.height);
        } else {
            shown = sd::drawControlImage(image, spec, {}, what.width, what.height);
        }
        // An image given as it is keeps its own size in the run (each pass
        // stretches it): it is shown at the run's.
        if (shown.cols != what.width || shown.rows != what.height)
            cv::resize(shown, shown, {what.width, what.height}, 0, 0, cv::INTER_AREA);
        cv::Mat rgb;
        cv::cvtColor(shown, rgb, cv::COLOR_BGR2RGB);
        result.picture = QImage(rgb.data, rgb.cols, rgb.rows, static_cast<qsizetype>(rgb.step),
                                QImage::Format_RGB888).copy();
    } catch (const std::exception& e) {
        Logger::info(std::string("Guide's preview: ") + e.what());
        result.error = e.what();
    }
    return result;
}

}  // namespace window
