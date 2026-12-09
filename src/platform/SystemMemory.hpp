#pragma once
#include <cstdint>
#include <string_view>

namespace platform {

// The system memory a new program can still take, in MiB: what Linux calls
// "available" (free, plus what the system would give back), the available
// physical memory on Windows. -1 when it cannot be read.
std::int64_t availableSystemMemoryMb();

// The `MemAvailable` line of Linux's /proc/meminfo, in MiB; -1 without one.
std::int64_t memAvailableMbFromMeminfo(std::string_view meminfo);

} // namespace platform
