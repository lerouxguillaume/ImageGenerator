#pragma once
#include <string>
#include <string_view>

// What an ONNX Runtime failure is, read from its message. This is the one
// place that knows the runtime's wordings: the pipeline and the UNet's run ask
// here. Headless, so the wordings have a domain test (testOrtFailure), which is
// run again, with the failures made again on the card, at each runtime upgrade
// (docs/build_system.md): a message reworded there turned an out-of-memory
// error into a raw one, and a cancel into a CPU fallback.
//
// The runtime's error code (Ort::Exception::GetOrtErrorCode) is not what
// decides: it has no value for a full card, which comes as a plain failure or
// a runtime exception like any other. It is logged with the message, so that a
// QA log shows which code each of these has.
namespace sd {

enum class OrtFailure {
    Terminated,      // the run was stopped through its RunOptions (a Cancel)
    OutOfMemory,     // the card is full
    CannotStart,     // cuBLAS / cuDNN could not open: no memory left for their handles
    StaticEncoder,   // a static-shape VAE encoder was given an image of another size
    Other,
};

OrtFailure classifyOrtFailure(std::string_view message);

// A full card, said either way: the loaded model is then given back.
inline bool cardIsFull(OrtFailure failure) {
    return failure == OrtFailure::OutOfMemory || failure == OrtFailure::CannotStart;
}

// What was running: the advice for a full card differs (a generation's speaks
// of hires and of the image count, which an upscale and a detail do not have).
enum class OrtDuring {
    Generation,
    Upscale,   // the Upscale button and command; not the upscaler of a hires pass
    Detail,    // a redraw of a face or a hand
    Sharpen,   // the second pass given to a finished image
};

// What the user is told, in place of the runtime's text (which names files and
// the machine). Empty for Terminated and Other: the first is not an error, the
// second is passed on as it is.
std::string ortFailureUserText(OrtFailure failure, OrtDuring during = OrtDuring::Generation);

// One word for the log.
const char* ortFailureName(OrtFailure failure);

} // namespace sd
