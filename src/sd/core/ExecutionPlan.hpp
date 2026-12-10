#pragma once
// Where each session of a model runs, decided once per load from what the
// build has and what loaded. The loader (sd/ort/SdLoader.cpp) makes its
// session options from it; nothing else chooses a device by `#if`.
// No ONNX Runtime here, and no USE_CUDA / USE_DML (the `domain` library never
// sees them): the build is a parameter, given by the runtime side.
#include "../../enum/enums.hpp"
#include <cstdint>
#include <string>

namespace sd {

// The execution provider the binary was built with.
enum class Build : std::uint8_t { Cpu, Cuda, DirectMl };

// Where one session runs.
enum class Device : std::uint8_t { Cpu, Cuda, DirectMl };

inline bool onGpu(Device d) { return d != Device::Cpu; }

struct ExecutionPlan {
    Device textEncoders = Device::Cpu;   // text_encoder and text_encoder_2
    Device unet         = Device::Cpu;
    Device vae          = Device::Cpu;   // decoder and encoder
    Device controlNet   = Device::Cpu;   // always the UNet's: it runs beside it, step by step
    // A second UNet session on the CPU, taken when the UNet fails on its
    // provider (SdUNet.cpp). Only when the UNet is on a provider that can fail
    // that way and has the room for a copy: DirectML. Not on CUDA (a second
    // multi-GB UNet does not fit), and never when the UNet is already on the
    // CPU (a copy of the same thing).
    bool cpuUnetCopy    = false;
    // The CUDA sessions share one memory pool, their CPU threads sleep instead
    // of spinning, and the UNet / VAE encoder are warmed up at the generation
    // size (on the CPU a full-size UNet forward costs a denoising step).
    bool cudaSessions   = false;

    bool operator==(const ExecutionPlan&) const = default;
};

// The plan of a load. `providerLoaded`: the build's provider was added to the
// session options (false on a Cpu build, or when it failed to start: then
// everything runs on the CPU).
//  - CUDA: everything on the card.
//  - DirectML: the UNet on DirectML, except SDXL's (Reshape nodes it cannot
//    run); the text encoders and the VAE on the CPU (operators DirectML
//    refused); a CPU copy of a UNet that is on DirectML.
ExecutionPlan planExecution(Build build, ModelType type, bool providerLoaded);

// The log's line of where each session runs, e.g.
// "text_encoder=CUDA  unet=CUDA  vae=CUDA  controlnet=CUDA", or "CPU" when
// everything is there, with the reason when the build's provider did not load.
std::string describe(const ExecutionPlan& plan, Build build, bool providerLoaded);

const char* deviceName(Device d);

} // namespace sd
