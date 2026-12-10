#include "ExecutionPlan.hpp"

namespace sd {

const char* deviceName(Device d) {
    switch (d) {
        case Device::Cuda:     return "CUDA";
        case Device::DirectMl: return "DML";
        case Device::Cpu:      break;
    }
    return "CPU";
}

ExecutionPlan planExecution(Build build, ModelType type, bool providerLoaded) {
    ExecutionPlan plan;   // everything on the CPU
    if (!providerLoaded) return plan;
    switch (build) {
        case Build::Cpu:
            break;
        case Build::Cuda:
            plan.textEncoders = plan.unet = plan.vae = Device::Cuda;
            plan.cudaSessions = true;
            break;
        case Build::DirectMl:
            plan.unet = type == ModelType::SDXL ? Device::Cpu : Device::DirectMl;
            break;
    }
    plan.controlNet  = plan.unet;
    plan.cpuUnetCopy = plan.unet == Device::DirectMl;
    return plan;
}

std::string describe(const ExecutionPlan& plan, Build build, bool providerLoaded) {
    if (build != Build::Cpu && !providerLoaded)
        return std::string("CPU (the ") + (build == Build::Cuda ? "CUDA" : "DirectML")
               + " provider did not load)";
    if (!onGpu(plan.textEncoders) && !onGpu(plan.unet) && !onGpu(plan.vae)
        && !onGpu(plan.controlNet))
        return "CPU";
    std::string line = std::string("text_encoder=") + deviceName(plan.textEncoders)
                     + "  unet=" + deviceName(plan.unet)
                     + "  vae=" + deviceName(plan.vae)
                     + "  controlnet=" + deviceName(plan.controlNet);
    if (plan.cpuUnetCopy) line += "  (a CPU copy of the unet)";
    return line;
}

} // namespace sd
