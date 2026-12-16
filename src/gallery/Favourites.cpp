#include "Favourites.hpp"

#include "../platform/JsonFileIO.hpp"

#include <exception>
#include <fstream>
#include <system_error>

namespace gallery {

using nlohmann::json;

Favourites readFavourites(const std::filesystem::path& outputDir) {
    Favourites                  out;
    const std::filesystem::path file = outputDir / kFavouritesFile;
    std::error_code             ec;
    const bool                  there = std::filesystem::exists(file, ec);
    if (ec) out.error = ec.message();
    if (ec || !there) return out;
    std::ifstream in(file, std::ios::binary);
    const json    read = in ? json::parse(in, nullptr, /*allow_exceptions=*/false) : json();
    const auto    list = read.is_object() ? read.find("favourites") : read.end();
    if (!read.is_object() || list == read.end() || !list->is_array()) {
        out.error = std::string(kFavouritesFile) + " of the output folder could not be read";
        return out;
    }
    for (const json& name : *list)
        if (name.is_string()) out.names.insert(name.get<std::string>());
    return out;
}

Favourites setFavourite(const std::filesystem::path& outputDir, const std::string& name, bool favourite) {
    Favourites now = readFavourites(outputDir);
    if (!now.error.empty() || now.names.contains(name) == favourite) return now;
    std::set<std::string> names = now.names;
    if (favourite) names.insert(name);
    else names.erase(name);
    try {
        JsonFileIO::atomicWrite(outputDir / kFavouritesFile, {{"version", 1}, {"favourites", names}}, 2);
        now.names = std::move(names);
    } catch (const std::exception& e) {
        now.error = e.what();
    }
    return now;
}

}  // namespace gallery
