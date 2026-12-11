#pragma once
// An image saved without its generation data: never a reason to lose the
// image, so the four writers (a generation, an upscale, a detail, a recolour)
// go on and say it here. The reason goes to the log, the user is told which
// file through the run's notes (failure/Notes.hpp).
#include "../failure/Notes.hpp"
#include "../managers/Logger.hpp"

#include <filesystem>
#include <string>

namespace gallery {

// The reason when the PNG is not laid out as embedRecord expects.
inline constexpr const char* kUnexpectedPngLayout = "unexpected PNG layout";

// The user's sentence for one file.
inline std::string recordNotWrittenText(const std::string& imagePath) {
    return std::filesystem::path(imagePath).filename().string()
           + " was saved without its generation data (the log has the reason).";
}

inline void recordNotWritten(const std::string& imagePath, const std::string& reason, failure::Notes* notes) {
    Logger::warn("Generation data not written (" + reason + "): " + imagePath);
    if (notes) notes->add(recordNotWrittenText(imagePath));
}

} // namespace gallery
