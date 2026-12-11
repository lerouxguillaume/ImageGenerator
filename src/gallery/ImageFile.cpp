#include "ImageFile.hpp"
#include "../platform/AtomicFile.hpp"

#include <stdexcept>
#include <string>
#include <string_view>

namespace gallery {

std::filesystem::path temporaryImagePath(const std::filesystem::path& path) {
    return platform::temporaryPath(path);
}

void writeImageFile(const std::filesystem::path& path, const unsigned char* data, std::size_t size) {
    if (platform::writeFileAtomic(path, std::string_view(reinterpret_cast<const char*>(data), size)))
        return;
    throw std::runtime_error("Could not write the image file (check the output "
                             "directory and free disk space): " + path.string());
}

} // namespace gallery
