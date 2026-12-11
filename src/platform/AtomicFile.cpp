#include "AtomicFile.hpp"

#include <fstream>
#include <ios>
#include <system_error>

namespace platform {

std::filesystem::path temporaryPath(const std::filesystem::path& path) {
    std::filesystem::path tmp = path;
    tmp += ".tmp";
    return tmp;
}

bool writeFileAtomic(const std::filesystem::path& path, std::string_view bytes) {
    const std::filesystem::path tmp = temporaryPath(path);
    bool written = false;
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        out.flush();
        written = static_cast<bool>(out);
    }
    std::error_code ec;
    if (written) {
        std::filesystem::rename(tmp, path, ec);
        if (ec && std::filesystem::is_regular_file(path)) {
            // Some shared folders refuse a rename over an existing file
            // (see JsonFileIO::atomicWrite).
            std::error_code removeEc;
            std::filesystem::remove(path, removeEc);
            ec.clear();
            std::filesystem::rename(tmp, path, ec);
        }
        if (!ec) return true;
    }
    std::error_code removeEc;
    std::filesystem::remove(tmp, removeEc);
    return false;
}

} // namespace platform
