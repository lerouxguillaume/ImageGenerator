#include "TrashImages.hpp"

#include "LibraryThumbs.hpp"
#include "Session.hpp"
#include "../gallery/OutputGallery.hpp"
#include "../gallery/ThumbCache.hpp"
#include "../library/ImageList.hpp"
#include "../managers/Logger.hpp"
#include "../platform/ExecutablePath.hpp"

#include <QMetaObject>

#include <chrono>
#include <cstddef>
#include <system_error>
#include <utility>

namespace window {

TrashImages::TrashImages(Session& session, QObject* parent) : QAbstractListModel(parent), session_(session) {
    reader_.setMaxThreadCount(1);
    readAgain();
}

void TrashImages::readAgain() {
    again_ = reading_;
    if (reading_) return;
    reading_ = true;
    const std::filesystem::path folder =
        gallery::absoluteOutputDir(session_.settings.get().outputDir, platform::executableDir());
    reader_.start([this, folder, first = folder != folder_] {
        if (first) {
            if (const int removed = gallery::emptyTrash(folder); removed > 0)
                Logger::info("Trash: " + std::to_string(removed) + " image(s) deleted more than 30 days ago removed");
        }
        std::vector<gallery::InTrash> fresh = gallery::inTrash(folder);
        if (first && !fresh.empty()) {
            // Their thumbnails, apart from those of the folder.
            const std::filesystem::path cache =
                gallery::thumbCacheDir(platform::localDataDir(), gallery::trashDir(folder));
            std::error_code ec;
            std::filesystem::create_directories(cache, ec);
            std::vector<gallery::ImageEntry> images;
            images.reserve(fresh.size());
            for (const gallery::InTrash& one : fresh) images.push_back(one.image);
            gallery::pruneThumbs(cache, images);
        }
        QMetaObject::invokeMethod(
            this,
            [this, folder, fresh = std::move(fresh)]() mutable {
                reading_ = false;
                take(folder, std::move(fresh));
                if (again_) readAgain();
            },
            Qt::QueuedConnection);
    });
}

void TrashImages::take(const std::filesystem::path& folder, std::vector<gallery::InTrash> fresh) {
    folder_ = folder;
    names_.clear();
    std::vector<gallery::ImageEntry> images;
    for (gallery::InTrash& one : fresh) {
        names_.insert_or_assign(one.image.filename, std::move(one.name));
        images.push_back(std::move(one.image));
    }
    for (const library::Step& step : library::stepsBetween(images_, images)) {
        const int  last = step.at + step.count - 1;
        const auto at   = images_.begin() + step.at;
        if (step.came) {
            beginInsertRows({}, step.at, last);
            images_.insert(at, images.begin() + step.at, images.begin() + last + 1);
            endInsertRows();
        } else {
            beginRemoveRows({}, step.at, last);
            images_.erase(at, at + step.count);
            endRemoveRows();
        }
    }
    selection_.follow(images_);
    view_.follow(images_);
    emit changed();
}

void TrashImages::setOpen(bool open) {
    if (open == open_) return;
    open_ = open;
    selection_.clear();
    view_ = library::View();
    ticked();
    // How long ago is told again.
    if (count() > 0) emit dataChanged(index(0), index(count() - 1), {When});
    emit openChanged();
}

void TrashImages::ticked() {
    if (count() > 0) emit dataChanged(index(0), index(count() - 1), {Selected});
    emit changed();
}

bool TrashImages::select(const std::string& file) {
    if (!selection_.toggle(file, images_)) return false;
    view_.select(file, images_);
    ticked();
    return true;
}

bool TrashImages::selectTo(const std::string& file) {
    if (!selection_.extendTo(file, view_.name(), images_)) return false;
    ticked();
    return true;
}

void TrashImages::selectAll() {
    selection_.all(images_);
    ticked();
}

void TrashImages::selectNone() {
    selection_.clear();
    ticked();
}

void TrashImages::move(const QString& key, int columns) {
    if (view_.move(key.toStdString(), columns, images_)) emit changed();
}

QString TrashImages::fileAt(int row) const {
    return row >= 0 && row < count() ? QString::fromStdString(images_[static_cast<std::size_t>(row)].filename)
                                     : QString();
}

std::vector<gallery::Trashed> TrashImages::selectedImages() const {
    std::vector<gallery::Trashed> out;
    for (const gallery::ImageEntry& image : images_)
        if (selection_.has(image.filename)) out.push_back({names_.at(image.filename), image.path});
    return out;
}

QString TrashImages::countText() const {
    return QString::fromStdString(library::countText(images_.size()));
}

QString TrashImages::keptText() const {
    return QStringLiteral("%1 days").arg(std::chrono::duration_cast<std::chrono::days>(gallery::kTrashKept).count());
}

int TrashImages::rowCount(const QModelIndex& parent) const { return parent.isValid() ? 0 : count(); }

QVariant TrashImages::data(const QModelIndex& index, int role) const {
    if (!index.isValid() || index.row() < 0 || index.row() >= count()) return {};
    const gallery::ImageEntry& image = images_[static_cast<std::size_t>(index.row())];
    switch (role) {
        case File:     return QString::fromStdString(image.filename);
        case Name:     return QString::fromStdString(names_.at(image.filename));
        case Thumb:    return LibraryThumbs::urlOf(image);
        case Selected: return selection_.has(image.filename);
        case When:
            return QString::fromStdString(library::agoText(std::chrono::duration_cast<std::chrono::seconds>(
                std::filesystem::file_time_type::clock::now() - image.modified)));
        default: return {};
    }
}

QHash<int, QByteArray> TrashImages::roleNames() const {
    return {{File, "file"}, {Name, "name"}, {Thumb, "thumb"}, {When, "when"}, {Selected, "selected"}};
}

}  // namespace window
