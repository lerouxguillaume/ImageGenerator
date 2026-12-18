#pragma once
// What a run writes: an image file with its generation data, and the debug
// dumps. Only Pipeline's run and the text step use it.
#include "SdHires.hpp"
#include "../core/GenerationParams.hpp"
#include "../core/SdModelConfig.hpp"
#include "../../controlnet/ControlImageSpec.hpp"
#include "../../failure/Notes.hpp"
#include "../../gallery/ImageMetadata.hpp"
#include "../../outpaint/OutpaintPlan.hpp"
#include "../../region/RegionPlan.hpp"

#include <cstddef>
#include <cstdint>
#include <opencv2/core.hpp>
#include <optional>
#include <string>
#include <vector>

namespace sd {

// A NumPy .npy file (version 1.0): float32, little-endian, of the given shape
// (its values must multiply to the count). A failure is logged, never thrown.
void writeNpy(const std::string& path, const std::vector<float>& values, const std::vector<std::size_t>& shape);

// The generation data of one image, with the values this run uses. No source
// from the caller: no data (see GenerationParams::source).
// The hires pass as run, for the data of the image.
gallery::GenerationRecord::Hires recordOfHires(const GenerationParams& params, const HiresPlan& hires,
                                               bool vaeEncoderAvailable);

std::optional<gallery::GenerationRecord> buildRecord(const GenerationParams& params,
                                                     const ModelConfig&      cfg,
                                                     const std::string&      prompt,
                                                     const std::string&      neg_prompt,
                                                     int64_t                 imgSeed,
                                                     int                     num_steps,
                                                     const HiresPlan&        hires,
                                                     bool                    vaeEncoderAvailable,
                                                     bool                    img2imgOn,
                                                     bool                    inpaintOn,
                                                     const controlnet::ImageSpec& controlSpec,
                                                     const outpaint::Sides&  added,
                                                     const std::vector<region::Region>& regions,
                                                     float                   regionBase);

// An image skipped because its own output was not numbers (NonFiniteOutputError,
// or the engine's `skipped`). Reported once the rest of the batch has run.
struct SkippedImage { int index; int64_t seed; std::string reason; bool unet; };

// Skipped images still make the run a failure for the caller (error banner,
// non-zero headless exit), after the rest of the batch was generated.
[[noreturn]] void throwForSkipped(const std::vector<SkippedImage>& skipped, int num_images, bool unetChecked);

// The image as a PNG at `outPath`, with `record` in it when there is one. A
// failed save throws: an image that is not on disk is never a success. A
// record that could not be written is noted for the user, not thrown.
void saveImage(const cv::Mat& img, const std::string& outPath,
               const gallery::GenerationRecord* record, failure::Notes* notes);

} // namespace sd
