#pragma once
// The inputs of one ONNX Runtime call, by name, and the floats of its outputs.
#include "InputDtypes.hpp"
#include "SdUtils.hpp"
#include <onnxruntime_cxx_api.h>
#include <deque>
#include <string>
#include <vector>

namespace sd {

// Inputs are given as float32 values and handed over in the type the model
// takes for that input (InputDtypes: read from the session, never passed by
// the caller). Built once per call and run on whichever session takes it: for
// the UNet, the GPU one, then the CPU copy if the GPU fails; an input added
// here needs nothing else to reach both.
// The feed keeps its own copy of the names and of the data: what add() was
// given can go before run().
class OrtFeed {
public:
    OrtFeed(const Ort::MemoryInfo& memory, const InputDtypes& dtypes) : memory_(memory), dtypes_(dtypes) {}

    void add(const std::string& name, const std::vector<float>& data, const std::vector<int64_t>& shape) {
        if (dtypes_.fp32(name)) {
            auto& floats = fp32_.emplace_back(data);
            values_.push_back(Ort::Value::CreateTensor<float>(
                memory_, floats.data(), floats.size(), shape.data(), shape.size()));
        } else {
            auto& half = fp16_.emplace_back(toFp16(data));
            values_.push_back(Ort::Value::CreateTensor<Ort::Float16_t>(
                memory_, half.data(), half.size(), shape.data(), shape.size()));
        }
        names_.push_back(name);
    }

    // A tensor another model gave (float32 or float16). Taken as it is when its
    // dtype is the one this input takes, converted otherwise.
    void add(const std::string& name, Ort::Value&& value) {
        const auto info  = value.GetTensorTypeAndShapeInfo();
        const bool isF32 = info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
        if (isF32 == dtypes_.fp32(name)) {
            names_.push_back(name);
            values_.push_back(std::move(value));
            return;
        }
        add(name, floatsOf(value), info.GetShape());
    }

    std::vector<Ort::Value> run(Ort::Session& session, const Ort::RunOptions& options,
                                const std::vector<const char*>& outputNames) {
        std::vector<const char*> names;
        names.reserve(names_.size());
        for (const std::string& name : names_) names.push_back(name.c_str());
        return session.Run(options, names.data(), values_.data(), values_.size(),
                           outputNames.data(), outputNames.size());
    }
    std::vector<Ort::Value> run(Ort::Session& session, const Ort::RunOptions& options,
                                const std::string& outputName) {
        return run(session, options, std::vector<const char*>{outputName.c_str()});
    }

    // The values of a float32 or float16 tensor, as float32.
    static std::vector<float> floatsOf(const Ort::Value& value) {
        const auto   info  = value.GetTensorTypeAndShapeInfo();
        const size_t count = info.GetElementCount();
        std::vector<float> floats(count);
        if (info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
            const auto* d = value.GetTensorData<Ort::Float16_t>();
            for (size_t i = 0; i < count; ++i) floats[i] = static_cast<float>(d[i]);
        } else {
            const float* d = value.GetTensorData<float>();
            std::copy(d, d + count, floats.begin());
        }
        return floats;
    }

private:
    const Ort::MemoryInfo&                  memory_;
    const InputDtypes&                      dtypes_;
    // deques: a string or a buffer never moves once a tensor or run() points to it
    std::deque<std::string>                 names_;
    std::vector<Ort::Value>                 values_;
    std::deque<std::vector<Ort::Float16_t>> fp16_;
    std::deque<std::vector<float>>          fp32_;
};

} // namespace sd
