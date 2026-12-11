#pragma once
// Which float type each input of a model takes, read once from its session.
#include <onnxruntime_cxx_api.h>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace sd {

// The exports are float16 or float32, per model and sometimes per component:
// the type is never assumed, it is read here from the session and looked up by
// the input's name when a call is fed (OrtFeed). Holds the inputs and the
// initializers a caller may override (the UNet's ControlNet inputs are those).
class InputDtypes {
public:
    InputDtypes() = default;

    static InputDtypes of(Ort::Session& session, Ort::AllocatorWithDefaultOptions& allocator) {
        InputDtypes types;
        const size_t inputs = session.GetInputCount();
        for (size_t i = 0; i < inputs; ++i)
            types.types_[session.GetInputNameAllocated(i, allocator).get()] =
                session.GetInputTypeInfo(i).GetTensorTypeAndShapeInfo().GetElementType();
        const size_t overridable = session.GetOverridableInitializerCount();
        for (size_t i = 0; i < overridable; ++i)
            types.types_[session.GetOverridableInitializerNameAllocated(i, allocator).get()] =
                session.GetOverridableInitializerTypeInfo(i).GetTensorTypeAndShapeInfo().GetElementType();
        return types;
    }

    // True: the input takes float32; false: float16. An input the model does
    // not have is a mistake of the calling code; one of another type is a
    // model the app cannot feed.
    bool fp32(const std::string& name) const {
        const auto it = types_.find(name);
        if (it == types_.end())
            throw std::logic_error("OrtFeed: the model has no input named " + name);
        if (it->second == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)   return true;
        if (it->second == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) return false;
        throw std::runtime_error("The model's input " + name + " is neither float32 nor float16.");
    }

    // For the log line of a load.
    const char* label(const std::string& name) const { return fp32(name) ? "float32" : "float16"; }

private:
    std::unordered_map<std::string, ONNXTensorElementDataType> types_;
};

} // namespace sd
