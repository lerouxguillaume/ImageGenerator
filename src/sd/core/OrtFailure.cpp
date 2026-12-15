#include "OrtFailure.hpp"

namespace sd {

OrtFailure classifyOrtFailure(std::string_view message) {
    const auto says = [&](std::string_view part) { return message.find(part) != std::string_view::npos; };

    // "Exiting due to terminate flag being set to true."
    if (says("terminate")) return OrtFailure::Terminated;
    // The arena ("Failed to allocate memory for requested buffer of size ..."),
    // CUDA ("CUDA failure 2: out of memory"), cuDNN ("CUDNN_STATUS_ALLOC_FAILED").
    if (says("Failed to allocate") || says("out of memory") || says("CUDA failure 2") || says("ALLOC_FAILED"))
        return OrtFailure::OutOfMemory;
    // Pixel-mode hires encodes the upscaled image again: "Got invalid
    // dimensions for input: image ...".
    if (says("invalid dimensions for input: image")) return OrtFailure::StaticEncoder;
    // "CUBLAS_STATUS_NOT_INITIALIZED", "CUDNN_STATUS_NOT_INITIALIZED".
    if (says("STATUS_NOT_INITIALIZED")) return OrtFailure::CannotStart;
    return OrtFailure::Other;
}

std::string ortFailureUserText(OrtFailure failure, OrtDuring during) {
    switch (failure) {
        case OrtFailure::OutOfMemory:
            // No retry and no step down: fail cleanly and name the cause.
            // An upscale works by tiles and a detail at the model's own size:
            // neither has a setting to lower, so the advice is the card.
            if (during == OrtDuring::Upscale)
                return "Out of GPU memory during the upscale. Close other programs that use "
                       "the card and try again.";
            if (during == OrtDuring::Detail)
                return "Out of GPU memory during the detail pass. Close other programs that "
                       "use the card and try again.";
            // The size was chosen for the card: there is none to lower.
            if (during == OrtDuring::Sharpen)
                return "Out of GPU memory while sharpening. Close other programs that "
                       "use the card and try again.";
            return "Out of GPU memory. If hires fix is on, lower the hires scale or turn "
                   "it off; otherwise reduce the image size or image count.";
        case OrtFailure::StaticEncoder:
            return "Pixel-mode hires needs a dynamic-shape VAE encoder, but this model's "
                   "encoder is static. Re-import the model to enable pixel hires, or switch "
                   "the hires upscale mode to latent.";
        case OrtFailure::CannotStart:
            // Seen on every run that followed an out-of-memory error, until the
            // app was restarted (QA pass 17): the sessions kept the whole card.
            // They are now dropped after such an error (runPipelineImpl), so
            // this should only show when another program holds the card.
            return "The graphics card is full and the run could not start. Close the app "
                   "and start it again; if it comes back, close other programs that use "
                   "the card.";
        case OrtFailure::Terminated:
        case OrtFailure::Other:
            break;
    }
    return {};
}

const char* ortFailureName(OrtFailure failure) {
    switch (failure) {
        case OrtFailure::Terminated:    return "terminated";
        case OrtFailure::OutOfMemory:   return "out of GPU memory";
        case OrtFailure::CannotStart:   return "the GPU libraries could not start";
        case OrtFailure::StaticEncoder: return "static VAE encoder";
        case OrtFailure::Other:         break;
    }
    return "other";
}

} // namespace sd
