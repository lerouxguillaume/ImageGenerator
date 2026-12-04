#pragma once
// The inputs of one ONNX Runtime call, by name.
#include "SdUtils.hpp"
#include <onnxruntime_cxx_api.h>
#include <deque>
#include <string>
#include <vector>

namespace sd {

// Inputs are given as float32 values and handed over in the dtype the model
// takes (converted to float16 here when it wants float16). Built once per call
// and run on whichever session takes it: for the UNet, the GPU one, then the
// CPU copy if the GPU fails; an input added here needs nothing else to reach
// both.
// The names and, when the model is float32, the data given to add() are not
// copied: they must outlive the feed.
class OrtFeed {
public:
    OrtFeed(const Ort::MemoryInfo& memory, bool fp32) : memory_(memory), fp32_(fp32) {}

    void add(const std::string& name, const std::vector<float>& data, const std::vector<int64_t>& shape) {
        names_.push_back(name.c_str());
        if (fp32_) {
            // ONNX Runtime takes a non-const pointer and does not write to an input.
            values_.push_back(Ort::Value::CreateTensor<float>(
                memory_, const_cast<float*>(data.data()), data.size(), shape.data(), shape.size()));
        } else {
            auto& half = fp16_.emplace_back(toFp16(data));
            values_.push_back(Ort::Value::CreateTensor<Ort::Float16_t>(
                memory_, half.data(), half.size(), shape.data(), shape.size()));
        }
    }

    // A tensor another model gave (float32 or float16). Taken as it is when its
    // dtype is the one this model takes, converted otherwise.
    void add(const std::string& name, Ort::Value&& value) {
        const auto info  = value.GetTensorTypeAndShapeInfo();
        const bool isF32 = info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
        if (isF32 == fp32_) {
            names_.push_back(name.c_str());
            values_.push_back(std::move(value));
            return;
        }
        const size_t count = info.GetElementCount();
        auto& floats = fp32Copies_.emplace_back(count);
        if (isF32) {
            const float* d = value.GetTensorData<float>();
            std::copy(d, d + count, floats.begin());
        } else {
            const auto* d = value.GetTensorData<Ort::Float16_t>();
            for (size_t i = 0; i < count; ++i) floats[i] = static_cast<float>(d[i]);
        }
        add(name, floats, info.GetShape());
    }

    std::vector<Ort::Value> run(Ort::Session& session, const Ort::RunOptions& options,
                                const std::vector<const char*>& outputNames) {
        return session.Run(options, names_.data(), values_.data(), values_.size(),
                           outputNames.data(), outputNames.size());
    }
    std::vector<Ort::Value> run(Ort::Session& session, const Ort::RunOptions& options,
                                const std::string& outputName) {
        return run(session, options, std::vector<const char*>{outputName.c_str()});
    }

private:
    const Ort::MemoryInfo&                  memory_;
    bool                                    fp32_;
    std::vector<const char*>                names_;
    std::vector<Ort::Value>                 values_;
    // deques: a buffer never moves once a tensor points to it
    std::deque<std::vector<Ort::Float16_t>> fp16_;
    std::deque<std::vector<float>>          fp32Copies_;
};

} // namespace sd
