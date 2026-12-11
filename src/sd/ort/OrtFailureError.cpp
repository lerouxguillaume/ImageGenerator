#include "OrtFailureError.hpp"
#include "../../failure/Failure.hpp"
#include "../../managers/Logger.hpp"

#include <string>

namespace sd {

std::exception_ptr describeOrtFailure(const Ort::Exception& e, OrtDuring during) {
    const OrtFailure  kind = classifyOrtFailure(e.what());
    const std::string text = ortFailureUserText(kind, during);
    // The code beside the message: see OrtFailure.hpp.
    Logger::error(std::string("ONNX Runtime failure during inference (") + ortFailureName(kind) + ", code "
                  + std::to_string(static_cast<int>(e.GetOrtErrorCode())) + "): " + e.what());
    if (text.empty()) return std::current_exception();
    return std::make_exception_ptr(failure::Error(
        {cardIsFull(kind) ? failure::Kind::CardFull : failure::Kind::Other, text,
         std::string("ONNX Runtime: ") + ortFailureName(kind) + ", code "
             + std::to_string(static_cast<int>(e.GetOrtErrorCode()))}));
}

} // namespace sd
