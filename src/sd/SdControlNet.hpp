#pragma once
// ControlNet at run time: a second network run next to the UNet at each step.
// It reads the control image (edges, depth, a pose) and gives one correction
// per skip connection of the UNet and one for its middle block; the UNet takes
// them through the inputs added at load (OnnxControlInputs.hpp).
#include "GenerationParams.hpp"
#include "SdTypes.hpp"
#include <memory>
#include <string>
#include <vector>
#include <opencv2/opencv.hpp>

namespace sd {

// What a run asks of a ControlNet, the same for every image and pass.
struct ControlSource {
    cv::Mat image;             // the control image as given (BGR), any size
    float   strength = 1.0f;   // multiplies the corrections; 0 = none
};

// Reads the control image. Throws std::runtime_error when it cannot be read.
// Call it before anything expensive.
cv::Mat readControlImage(const std::string& path);

// Refuses, before the model is loaded, a ControlNet this model cannot run:
// a folder that is not a ControlNet's, a ControlNet made for the other family.
// Throws std::runtime_error.
void checkControl(const ControlConfig& config, ModelType modelType);

// Makes the loaded model ready for a run with this ControlNet and returns what
// the run conditions with: the ControlNet's session is loaded into `ctx` (kept
// from the last run when it is the same folder) and checked against the UNet.
// Throws std::runtime_error when the model cannot take this ControlNet.
// `image` is what readControlImage() gave; with ControlPreprocess::Canny its
// edges at imageW x imageH (the size of the run) become the control image.
std::shared_ptr<const ControlSource> prepareControl(const ControlConfig& config, cv::Mat image,
                                                    int imageW, int imageH, GenerationContext& ctx);

// A run without ControlNet: the session of the last one is released.
void releaseControl(GenerationContext& ctx);

// The control image for a pass: the source stretched to the pass's size in
// pixels, as [1, 3, H, W] RGB in [0, 1]. Leaves `pass` as it is when the run has
// no ControlNet.
void setControlImage(PassGeometry& pass, const Conditioning& cond);

// The corrections for one UNet call, in the order of the UNet's control inputs:
// one per skip connection, then the middle block. The ControlNet takes the
// same latent, timestep and text as that UNet call, and on SDXL the same pooled
// text (`pooled_embed`; empty on SD 1.5) and time_ids (of `pass`).
std::vector<Ort::Value> runControlNet(const std::vector<float>& x_t,
                                      int t,
                                      const std::vector<float>& embed,
                                      const std::vector<int64_t>& embed_shape,
                                      const std::vector<float>& pooled_embed,
                                      const Conditioning& cond,
                                      const PassGeometry& pass,
                                      GenerationContext& ctx);

} // namespace sd
