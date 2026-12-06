#include "Theme.h"
#include "../managers/Logger.hpp"
#include <filesystem>
#include <stdexcept>

Theme& Theme::instance() {
    static Theme instance;
    return instance;
}

Theme::Theme() {
    if (!loadSystemFont(font_))
        throw std::runtime_error("Failed to load any font. Please install fonts on your system.");
    Logger::info("Theme: UI font loaded from a system font path");
}

// The UI font comes straight from the system font folders (no font is bundled).
// A candidate is only handed to SFML when the file exists: SFML prints "Failed
// to load font" for each miss, which filled the Windows console with the Linux
// paths on every start.
bool Theme::loadSystemFont(sf::Font& font) {
    // DejaVu Sans first on Linux: Ubuntu and Noto Sans lack the arrow of the
    // compiled-prompt line and two marks of the import dialog's checklist.
    static const char* const kCandidates[] = {
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/ttf-dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/tahoma.ttf",
    };
    std::error_code ec;
    for (const char* path : kCandidates)
        if (std::filesystem::is_regular_file(path, ec) && font.loadFromFile(path)) return true;

    // Last resort: any .ttf under the Linux font folder.
    const std::filesystem::path dir = "/usr/share/fonts/truetype";
    if (!std::filesystem::is_directory(dir, ec)) return false;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(
             dir, std::filesystem::directory_options::skip_permission_denied, ec)) {
        if (ec) return false;
        if (entry.is_regular_file() && entry.path().extension() == ".ttf"
            && font.loadFromFile(entry.path().string()))
            return true;
    }
    return false;
}

sf::Font& Theme::getFont() {
    return font_;
}
