#pragma once
// What an imported model's folder holds, as its model.json says ("format").
//
// kOnnx (1, or no such key): the ONNX graphs of before the engine. kEngine (2):
// one folder per part in diffusers' layout, which the engine reads
// (engine/convert/checkpoint.py writes it; MODEL_FORMAT there and in engine/model.py
// is this number).
// The app lists and imports the engine's format only: a model of the format of
// before is imported again from its file (roadmap_engine.md, "No backward
// compatibility").
namespace model_format {

inline constexpr int kOnnx   = 1;
inline constexpr int kEngine = 2;

}  // namespace model_format
