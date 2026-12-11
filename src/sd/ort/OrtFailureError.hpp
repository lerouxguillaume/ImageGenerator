#pragma once
// An ONNX Runtime failure as the error the user is told about. One place for
// the pipeline, the upscale and the detail: the log line, and the words of
// sd::ortFailureUserText for what was running.
#include "../core/OrtFailure.hpp"

#include <exception>
#include <onnxruntime_cxx_api.h>

namespace sd {

// An ONNX Runtime failure that is not a cancel, as the error the caller gets:
// what sd::classifyOrtFailure names is a failure::Error in the app's words
// (its detail the runtime's name and code; the runtime's own text is in the
// line logged here), anything else is passed on as it is. Call it from the
// catch block (it may return the current exception).
std::exception_ptr describeOrtFailure(const Ort::Exception& e, OrtDuring during = OrtDuring::Generation);

} // namespace sd
