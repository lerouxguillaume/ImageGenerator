#include "FavouriteImages.hpp"

#include "Notices.hpp"
#include "Session.hpp"
#include "../gallery/OutputGallery.hpp"
#include "../managers/Logger.hpp"
#include "../platform/ExecutablePath.hpp"

#include <utility>

namespace window {

FavouriteImages::FavouriteImages(Session& session, Notices& notices, QObject* parent)
    : QObject(parent), session_(session), notices_(notices) {
    readAgain();
}

std::filesystem::path FavouriteImages::folder() const {
    return gallery::absoluteOutputDir(session_.settings.get().outputDir, platform::executableDir());
}

void FavouriteImages::readAgain() {
    gallery::Favourites read = gallery::readFavourites(folder());
    if (!read.error.empty() && read.error != held_.error) Logger::warn("Favourites: " + read.error);
    take(std::move(read));
}

bool FavouriteImages::toggle(const std::string& name) {
    const bool          favourite = !has(name);
    gallery::Favourites now       = gallery::setFavourite(folder(), name, favourite);
    const std::string   why       = now.error;
    take(std::move(now));
    if (!why.empty()) {
        Logger::error("Favourites: " + name + " not changed: " + why);
        notices_.post(notice::Kind::Error, "Favourite not saved", why);
        return false;
    }
    Logger::info("Favourites: " + name + (favourite ? " added" : " removed"));
    return true;
}

void FavouriteImages::take(gallery::Favourites read) {
    const bool same = read.names == held_.names;
    held_           = std::move(read);
    if (!same) emit changed();
}

}  // namespace window
