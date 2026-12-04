#pragma once
#include "GpuMemory.hpp"

#include <condition_variable>
#include <mutex>
#include <thread>

// Reads the memory of the graphics card from NVIDIA's management library
// (libnvidia-ml / nvml.dll, installed with the driver). The library is loaded
// at run time: the app builds and starts the same without it, and then reports
// "not detected". docs/00_overview/gpu_memory.md
namespace gpu {

// One reading, now. Loads the library on the first call. Never throws; a card
// that cannot be read gives `detected == false`. Safe from any thread.
GpuMemory readGpuMemory();

// Keeps a recent reading at hand for the window: a small thread reads once per
// second, so the thread that draws never waits on the driver.
class GpuMemoryMonitor {
public:
    GpuMemoryMonitor();    // takes a first reading, then starts the thread
    ~GpuMemoryMonitor();   // stops it

    GpuMemoryMonitor(const GpuMemoryMonitor&)            = delete;
    GpuMemoryMonitor& operator=(const GpuMemoryMonitor&) = delete;

    // The last reading (at most about a second old).
    GpuMemory latest() const;

private:
    mutable std::mutex          mutex_;
    std::condition_variable_any wake_;
    GpuMemory                   latest_;
    std::jthread                thread_;   // last member: started when the rest exists
};

} // namespace gpu
