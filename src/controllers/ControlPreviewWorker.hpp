#pragma once
#include "../controlnet/ControlImageSpec.hpp"
#include "../sd/ControlImage.hpp"

#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

// The preview of the CONTROLNET card, made off the UI thread: reading the
// image, detecting its edges, its pose or its depth (a detector takes about a
// second) and drawing the control image. One thread, one preview at a time; a request made
// while another is being worked on replaces any that was waiting, so only the
// newest is made. docs/10_pipeline/controlnet.md, "The preview"
class ControlPreviewWorker {
public:
    struct Request {
        std::string           key;          // what the preview depends on; given back with the result
        std::string           imagePath;
        controlnet::ImageSpec spec;
        int                   width  = 0;   // the size of the run
        int                   height = 0;
        std::string           detectorDir;
    };
    struct Result {
        std::string               key;
        std::vector<std::uint8_t> rgba;     // width x height x 4; empty when it failed
        int                       width  = 0;
        int                       height = 0;
        bool                      unreadable = false;   // the image file could not be read
        std::string               error;                // why there is no preview, for the user
    };

    ControlPreviewWorker();
    ~ControlPreviewWorker();
    ControlPreviewWorker(const ControlPreviewWorker&)            = delete;
    ControlPreviewWorker& operator=(const ControlPreviewWorker&) = delete;

    // Asks for a preview. Returns at once.
    void request(Request request);
    // The newest finished preview, once; nullopt when there is none.
    std::optional<Result> poll();

private:
    void run(std::stop_token stop);
    Result make(const Request& request, std::stop_token stop);

    std::mutex                  mutex_;
    std::condition_variable_any wake_;
    std::optional<Request>      waiting_;
    std::optional<Result>       finished_;

    // What a detector last found (a pose, a depth map), kept so that another
    // size draws it again without running the detector. Only the worker thread
    // touches it.
    std::string  detectedKey_;   // image path, its time of change and size, what was looked for, detector
    sd::Detected detected_;

    std::jthread thread_;    // last: it starts in the constructor and uses the members above
};
