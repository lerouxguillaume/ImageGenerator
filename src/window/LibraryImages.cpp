#include "LibraryImages.hpp"

#include "FavouriteImages.hpp"
#include "LibraryThumbs.hpp"
#include "Session.hpp"
#include "../gallery/ThumbCache.hpp"
#include "../library/View.hpp"
#include "../managers/Logger.hpp"
#include "../platform/ExecutablePath.hpp"

#include <QMetaObject>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <system_error>
#include <utility>

namespace window {
namespace {

constexpr std::chrono::seconds kLookEvery{1};

std::optional<std::filesystem::file_time_type> dateOf(const std::filesystem::path& folder) {
    std::error_code ec;
    const auto      date = std::filesystem::last_write_time(folder, ec);
    return ec ? std::nullopt : std::optional(date);
}

// At the first read of a folder: where its thumbnails go is made, and those of
// images that are gone are removed.
void readyThumbs(const std::filesystem::path& folder, const std::vector<gallery::ImageEntry>& images) {
    const std::filesystem::path cache = gallery::thumbCacheDir(platform::localDataDir(), folder);
    std::error_code             ec;
    std::filesystem::create_directories(cache, ec);
    if (ec) Logger::warn("Library: no folder for the thumbnails: " + cache.string() + ": " + ec.message());
    if (const int removed = gallery::pruneThumbs(cache, images); removed > 0)
        Logger::info("Library: " + std::to_string(removed) + " thumbnails of images that are gone removed");
}

}  // namespace

LibraryImages::LibraryImages(Session& session, FavouriteImages& favourites, QObject* parent)
    : QAbstractListModel(parent), session_(session), favourites_(favourites) {
    connect(&favourites_, &FavouriteImages::changed, this, [this] {
        if (count() > 0) emit dataChanged(index(0), index(count() - 1), {Favourite});
    });
    reader_.setMaxThreadCount(1);
    timer_.setInterval(kLookEvery);
    connect(&timer_, &QTimer::timeout, this, &LibraryImages::look);
}

void LibraryImages::setShown(bool shown) {
    if (shown == timer_.isActive()) return;
    if (!shown) {
        timer_.stop();
        return;
    }
    timer_.start();
    look();
}

std::filesystem::path LibraryImages::folderOfSettings() const {
    return gallery::absoluteOutputDir(session_.settings.get().outputDir, platform::executableDir());
}

std::filesystem::path LibraryImages::folder() const { return seen_.read ? seen_.folder : folderOfSettings(); }

void LibraryImages::removed(const std::string& name) {
    stale_        = true;
    const int row = library::rowOf(name, images_);
    if (row < 0) return;
    beginRemoveRows({}, row, row);
    images_.erase(images_.begin() + row);
    endRemoveRows();
    emit changed();
}

void LibraryImages::restored(const std::string& file) {
    stale_ = true;
    const std::filesystem::path path(file);
    std::error_code             ec;
    const auto                  date = std::filesystem::last_write_time(path, ec);
    const std::string           name = path.filename().string();
    if (ec || !seen_.read || library::rowOf(name, images_) >= 0) return;
    const gallery::ImageEntry image{(seen_.folder / name).string(), name, date};
    const auto at  = std::lower_bound(images_.begin(), images_.end(), image, gallery::listedBefore);
    const int  row = static_cast<int>(at - images_.begin());
    beginInsertRows({}, row, row);
    images_.insert(at, image);
    endInsertRows();
    emit changed();
}

void LibraryImages::look() {
    if (looking_) return;
    looking_ = true;
    stale_   = false;
    const std::filesystem::path folder = folderOfSettings();
    reader_.start([this, folder, seen = seen_] {
        const auto begin = std::chrono::steady_clock::now();
        // Before the read: a file that lands during it is seen at the next look.
        library::Seen                    now{true, folder, dateOf(folder)};
        const bool                       due = library::due(seen, folder, now.changed);
        std::vector<gallery::ImageEntry> fresh;
        if (due) {
            // A file that goes during the read must not end the thread.
            try {
                fresh = gallery::scan(folder);
            } catch (const std::exception& e) {
                Logger::warn("Library: the folder could not be read, tried again: " + std::string(e.what()));
                QMetaObject::invokeMethod(this, [this] { looking_ = false; }, Qt::QueuedConnection);
                return;
            }
            if (!seen.read || seen.folder != folder) {
                readyThumbs(folder, fresh);
                const auto took = std::chrono::steady_clock::now() - begin;
                Logger::info("Library: " + library::countText(fresh.size()) + " in " + folder.string() + ", read in "
                             + std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(took).count())
                             + " ms");
            }
        }
        QMetaObject::invokeMethod(
            this,
            [this, due, now = std::move(now), fresh = std::move(fresh)] {
                looking_ = false;
                if (stale_) look();
                else if (due) take(now, fresh);
            },
            Qt::QueuedConnection);
    });
}

void LibraryImages::take(const library::Seen& seen, const std::vector<gallery::ImageEntry>& fresh) {
    seen_ = seen;
    // Their file is in the folder: one written elsewhere changes its date.
    favourites_.readAgain();
    for (const library::Step& step : library::stepsBetween(images_, fresh)) {
        const int  last = step.at + step.count - 1;
        const auto at   = images_.begin() + step.at;
        if (step.came) {
            beginInsertRows({}, step.at, last);
            images_.insert(at, fresh.begin() + step.at, fresh.begin() + last + 1);
            endInsertRows();
        } else {
            beginRemoveRows({}, step.at, last);
            images_.erase(at, at + step.count);
            endRemoveRows();
        }
    }
    emit changed();
}

int LibraryImages::rowCount(const QModelIndex& parent) const { return parent.isValid() ? 0 : count(); }

QVariant LibraryImages::data(const QModelIndex& index, int role) const {
    if (!index.isValid() || index.row() < 0 || index.row() >= count()) return {};
    const gallery::ImageEntry& image = images_[static_cast<std::size_t>(index.row())];
    switch (role) {
        case Name:  return QString::fromStdString(image.filename);
        case Thumb: return LibraryThumbs::urlOf(image);
        case Favourite: return favourites_.has(image.filename);
        default:    return {};
    }
}

QHash<int, QByteArray> LibraryImages::roleNames() const { return {{Name, "name"}, {Thumb, "thumb"}, {Favourite, "favourite"}}; }

}  // namespace window
