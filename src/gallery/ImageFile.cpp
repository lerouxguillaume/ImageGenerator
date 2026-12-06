#include "ImageFile.hpp"

#include <fstream>
#include <ios>
#include <stdexcept>
#include <string>
#include <system_error>

namespace gallery {

std::filesystem::path temporaryImagePath(const std::filesystem::path& path) {
    std::filesystem::path tmp = path;
    tmp += ".tmp";
    return tmp;
}

void writeImageFile(const std::filesystem::path& path, const unsigned char* data, std::size_t size) {
    const std::filesystem::path tmp = temporaryImagePath(path);
    bool written = false;
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size));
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
        if (!ec) return;
    }
    std::error_code removeEc;
    std::filesystem::remove(tmp, removeEc);
    throw std::runtime_error("Could not write the image file (check the output "
                             "directory and free disk space): " + path.string());
}

} // namespace gallery
