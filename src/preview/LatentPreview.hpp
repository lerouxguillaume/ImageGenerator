#pragma once
#include <cstdint>
#include <mutex>
#include <vector>
#include "../enum/enums.hpp"

// Live preview of a generation: at each denoising step, the image the model is
// heading for, as a small picture made from the latent without the VAE.
// Headless (no SFML, no OpenCV, no ONNX Runtime), so domain_tests covers it.
// docs/10_pipeline/live_preview.md
namespace preview {

// A small RGBA picture, one pixel per latent cell.
struct Frame {
    int                       w = 0;
    int                       h = 0;
    std::vector<std::uint8_t> rgba;   // w * h * 4
    bool empty() const { return rgba.empty(); }
};

// The latent of a step as a picture: each pixel is a fixed mix of the four
// channels of its cell (one matrix per model family), which gives the colours
// and the shapes of the image at an eighth of its size.
// `latent`: 4 planes of w * h values, as the UNet works on them (the clean
// image estimated at this step, not the noisy one). A latent of another size
// gives an empty frame.
Frame toFrame(const std::vector<float>& latent, int w, int h, ModelType type);

// Where the generation thread leaves the last frame and the window picks it
// up. One frame is kept: a frame not picked up in time is replaced.
class Slot {
public:
    void put(Frame frame) {
        std::lock_guard<std::mutex> lock(mutex_);
        frame_ = std::move(frame);
        ++serial_;
    }
    // No frame any more (a new image starts, the run is over).
    void clear() { put({}); }
    // Gives the frame when it is not the one of serial `seen`, and updates
    // `seen`. The frame given may be empty: there is none to show any more.
    bool take(Frame& out, unsigned& seen) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (serial_ == seen) return false;
        seen = serial_;
        out  = frame_;
        return true;
    }

private:
    std::mutex mutex_;
    Frame      frame_;
    unsigned   serial_ = 0;
};

} // namespace preview
