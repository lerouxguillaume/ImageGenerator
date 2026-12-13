#include "GpuMemoryMonitor.hpp"
#include "../managers/Logger.hpp"

#include <chrono>
#include <utility>

#if defined(_WIN32)
#  include <windows.h>
#else
#  include <dlfcn.h>
#endif

namespace gpu {

namespace {

// The few entry points of NVML that are used, declared here so that no NVIDIA
// header or import library is needed to build.
struct NvmlMemory {              // nvmlMemory_t
    unsigned long long total;    // bytes
    unsigned long long free;
    unsigned long long used;
};
using NvmlDevice = void*;        // nvmlDevice_t
#if defined(_WIN32)
#  define NVML_CALL __cdecl
#else
#  define NVML_CALL
#endif

struct Nvml {
    int (NVML_CALL *init)()                                          = nullptr;
    int (NVML_CALL *handleByIndex)(unsigned int, NvmlDevice*)        = nullptr;
    int (NVML_CALL *deviceName)(NvmlDevice, char*, unsigned int)     = nullptr;
    int (NVML_CALL *memoryInfo)(NvmlDevice, NvmlMemory*)             = nullptr;
    NvmlDevice  device = nullptr;
    std::string name;
    bool        ready  = false;
    std::string why;             // when not ready
};

void* openLibrary(std::string& tried) {
#if defined(_WIN32)
    // System32 since the DCH drivers; the NVSMI folder with older ones.
    for (const char* path : {"nvml.dll",
                             "C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvml.dll"}) {
        tried += std::string(tried.empty() ? "" : ", ") + path;
        if (HMODULE h = LoadLibraryA(path)) return h;
    }
#else
    // The second path is where WSL2 puts the driver's libraries.
    for (const char* path : {"libnvidia-ml.so.1", "/usr/lib/wsl/lib/libnvidia-ml.so.1"}) {
        tried += std::string(tried.empty() ? "" : ", ") + path;
        if (void* h = dlopen(path, RTLD_NOW | RTLD_LOCAL)) return h;
    }
#endif
    return nullptr;
}

void* symbol(void* lib, const char* name) {
#if defined(_WIN32)
    return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(lib), name));
#else
    return dlsym(lib, name);
#endif
}

// Loaded once and kept for the life of the process (never unloaded: a reading
// can be in flight on another thread at exit).
Nvml& nvml() {
    static Nvml n = [] {
        Nvml v;
        std::string tried;
        void* lib = openLibrary(tried);
        if (!lib) { v.why = "NVIDIA management library not found (" + tried + ")"; return v; }

        v.init          = reinterpret_cast<decltype(v.init)>(symbol(lib, "nvmlInit_v2"));
        v.handleByIndex = reinterpret_cast<decltype(v.handleByIndex)>(symbol(lib, "nvmlDeviceGetHandleByIndex_v2"));
        v.deviceName    = reinterpret_cast<decltype(v.deviceName)>(symbol(lib, "nvmlDeviceGetName"));
        v.memoryInfo    = reinterpret_cast<decltype(v.memoryInfo)>(symbol(lib, "nvmlDeviceGetMemoryInfo"));
        if (!v.init || !v.handleByIndex || !v.deviceName || !v.memoryInfo) {
            v.why = "NVIDIA management library: an entry point is missing";
            return v;
        }
        if (const int rc = v.init(); rc != 0) {
            v.why = "NVIDIA management library: init failed (code " + std::to_string(rc) + ")";
            return v;
        }
        // The first card. The app runs its models on CUDA device 0; on a machine
        // with several cards the two orders can differ (not handled).
        if (const int rc = v.handleByIndex(0, &v.device); rc != 0) {
            v.why = "NVIDIA management library: no card (code " + std::to_string(rc) + ")";
            return v;
        }
        char name[96] = {};
        if (v.deviceName(v.device, name, sizeof name) == 0) v.name = name;
        v.ready = true;
        return v;
    }();
    return n;
}

} // namespace

GpuMemory readGpuMemory() {
    GpuMemory m;
    try {
        Nvml& n = nvml();
        static std::once_flag logged;
        std::call_once(logged, [&] {
            if (!n.ready) Logger::info("GPU memory: not detected: " + n.why);
        });
        if (!n.ready) return m;

        NvmlMemory raw{};
        if (n.memoryInfo(n.device, &raw) != 0) return m;
        m.detected = true;
        m.name     = n.name;
        m.totalMb  = static_cast<std::int64_t>(raw.total >> 20);
        m.usedMb   = static_cast<std::int64_t>(raw.used >> 20);
    } catch (...) {
        // The driver's library failed in a call: read as "not detected".
        m = GpuMemory{};
    }
    return m;
}

GpuMemoryMonitor::GpuMemoryMonitor(std::function<void()> onChange)
    : latest_(readGpuMemory()),
      onChange_(std::move(onChange)),
      thread_([this](std::stop_token stop) {
          std::unique_lock lock(mutex_);
          while (!stop.stop_requested()) {
              // Sleeps a second, or until the destructor asks to stop.
              wake_.wait_for(lock, stop, std::chrono::seconds(1), [] { return false; });
              if (stop.stop_requested()) break;
              lock.unlock();
              GpuMemory now = readGpuMemory();
              lock.lock();
              if (now == latest_) continue;
              latest_ = std::move(now);
              if (!onChange_) continue;
              lock.unlock();   // the listener may read latest()
              onChange_();
              lock.lock();
          }
      }) {
    Logger::info("GPU memory: " + describe(latest()));
}

GpuMemoryMonitor::~GpuMemoryMonitor() {
    thread_.request_stop();   // wakes the wait; the jthread joins when destroyed
}

GpuMemory GpuMemoryMonitor::latest() const {
    std::lock_guard lock(mutex_);
    return latest_;
}

} // namespace gpu
