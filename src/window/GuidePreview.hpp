#pragma once
// The picture of the guide as the model will read it, made off the window's
// thread: reading the file, finding its edges, its pose or its depth (a
// detector takes about a second) and drawing the control image, by the run's
// own steps. One thread, one preview at a time; a request made while another
// is being worked on replaces any that was waiting, so only the newest is made.
#include "../controlnet/ControlCardState.hpp"
#include "../sd/ort/ControlImage.hpp"

#include <QImage>

#include <condition_variable>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

namespace window {

class GuidePreview {
public:
    struct Result {
        std::string key;                  // the request's
        QImage      picture;              // null when there is none
        bool        unreadable = false;   // the file could not be read
        std::string error;                // why there is no picture, for the user
    };

    // `made` is called on the preview's thread.
    explicit GuidePreview(std::function<void(Result)> made);
    ~GuidePreview();
    GuidePreview(const GuidePreview&)            = delete;
    GuidePreview& operator=(const GuidePreview&) = delete;

    // Asks for a preview. Returns at once.
    void request(controlnet::PreviewRequest request, std::string detectorDir);

private:
    struct Asked {
        controlnet::PreviewRequest what;
        std::string                detectorDir;
    };

    void   run(const std::stop_token& stop);
    Result make(const Asked& asked, const std::stop_token& stop);

    std::function<void(Result)> made_;
    std::mutex                  mutex_;
    std::condition_variable_any wake_;
    std::optional<Asked>        waiting_;

    // What a detector last found (a pose, a depth map), kept so that another
    // size draws it again without running the detector. Only the preview's
    // thread touches it.
    std::string  detectedKey_;   // the file, its time of change and size, what was looked for, the detector
    sd::Detected detected_;

    std::jthread thread_;   // last: it starts in the constructor and uses the members above
};

}  // namespace window
