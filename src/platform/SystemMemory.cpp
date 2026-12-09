#include "SystemMemory.hpp"

#include <charconv>

#ifdef _WIN32
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <fstream>
#  include <iterator>
#  include <string>
#endif

namespace platform {

std::int64_t memAvailableMbFromMeminfo(std::string_view meminfo) {
    constexpr std::string_view key = "MemAvailable:";
    std::size_t at = 0;
    while (at < meminfo.size()) {
        const std::size_t end  = meminfo.find('\n', at);
        std::string_view  line = meminfo.substr(at, end == std::string_view::npos ? end : end - at);
        at = end == std::string_view::npos ? meminfo.size() : end + 1;
        if (!line.starts_with(key)) continue;
        line.remove_prefix(key.size());
        while (!line.empty() && (line.front() == ' ' || line.front() == '\t')) line.remove_prefix(1);
        std::int64_t kb = 0;
        const auto [ptr, ec] = std::from_chars(line.data(), line.data() + line.size(), kb);
        if (ec != std::errc{} || ptr == line.data() || kb < 0) return -1;
        return kb / 1024;
    }
    return -1;
}

std::int64_t availableSystemMemoryMb() {
#ifdef _WIN32
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (!GlobalMemoryStatusEx(&status)) return -1;
    return static_cast<std::int64_t>(status.ullAvailPhys / (1024ull * 1024ull));
#else
    std::ifstream f("/proc/meminfo");
    if (!f) return -1;
    const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return memAvailableMbFromMeminfo(text);
#endif
}

} // namespace platform
