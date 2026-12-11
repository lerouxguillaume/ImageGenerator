#include "ExecutablePath.hpp"

#include <cstdlib>

#include <string>
#include <system_error>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <climits>
#include <mach-o/dyld.h>
#endif

namespace platform {

namespace {

std::filesystem::path workingDir() {
    std::error_code ec;
    std::filesystem::path dir = std::filesystem::current_path(ec);
    return ec ? std::filesystem::path(".") : dir;
}

std::filesystem::path askTheOs() {
#if defined(_WIN32)
    // Wide, and longer than MAX_PATH: a long path or one with characters
    // outside the system code page is read whole.
    std::wstring buffer(32768, L'\0');
    const DWORD len = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
    if (len == 0 || len >= buffer.size()) return workingDir();
    buffer.resize(len);
    return std::filesystem::path(buffer).parent_path();
#elif defined(__APPLE__)
    char buffer[PATH_MAX];
    uint32_t size = sizeof(buffer);
    if (_NSGetExecutablePath(buffer, &size) != 0) return workingDir();
    return std::filesystem::path(buffer).parent_path();
#else
    std::error_code ec;
    const std::filesystem::path exe = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (ec || exe.empty()) return workingDir();
    return exe.parent_path();
#endif
}

} // namespace

const std::filesystem::path& executableDir() {
    static const std::filesystem::path dir = askTheOs();
    return dir;
}

std::filesystem::path localDataDir() {
#ifdef _WIN32
    const char* base = std::getenv("LOCALAPPDATA");
    if (base && *base) return std::filesystem::path(base) / "ImageGenerator";
#endif
    return executableDir();
}

std::string systemPath(const std::string& path) {
    return std::filesystem::path(path).make_preferred().string();
}

std::string absoluteFrom(const std::string& configured, const std::filesystem::path& base) {
    if (configured.empty()) return {};
    const std::filesystem::path path(configured);
    if (path.is_absolute()) return systemPath(configured);
    return systemPath((base / path).lexically_normal().string());
}

std::string dialogStartFolder(const std::string& configured, const std::filesystem::path& base) {
    if (configured.empty()) return {};
    std::filesystem::path folder(absoluteFrom(configured, base));
    std::error_code ec;
    for (std::filesystem::path at = folder; !at.empty(); at = at.parent_path()) {
        if (std::filesystem::is_directory(at, ec)) { folder = at; break; }
        if (at == at.parent_path()) break;   // the root: nothing above
    }
    return folder.make_preferred().string();
}

std::string appPath(const std::string& configured) {
    return absoluteFrom(configured, executableDir());
}

} // namespace platform
