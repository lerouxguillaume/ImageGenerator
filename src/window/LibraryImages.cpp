#include "LibraryImages.hpp"

#include "FavouriteImages.hpp"
#include "LibraryThumbs.hpp"
#include "Session.hpp"
#include "../gallery/ImageMetadata.hpp"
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
#include <set>
#include <string>
#include <system_error>
#include <utility>

namespace window {
namespace {

constexpr std::chrono::seconds kLookEvery{1};
// How long the files' data is read before what was found is shown.
constexpr std::chrono::milliseconds kReadFor{250};

library::Facts readFacts(const gallery::ImageEntry& image) {
    // A file nothing can be read of is an image without data.
    try {
        return library::factsOf(image.filename, gallery::readAnyRecord(image.path));
    } catch (const std::exception& e) {
        Logger::warn("Library: the data of " + image.filename + " could not be read: " + e.what());
        return library::factsOf(image.filename, std::nullopt);
    }
}

QStringList namesOf(const std::vector<library::Choice>& choices, const QString& any) {
    QStringList out{any};
    for (const library::Choice& choice : choices) out.push_back(QString::fromStdString(choice.maker.name));
    return out;
}

QStringList notesOf(const std::vector<library::Choice>& choices) {
    QStringList out{QString()};
    for (const library::Choice& choice : choices)
        out.push_back(QString::fromStdString(library::countText(static_cast<std::size_t>(choice.count))));
    return out;
}

// In the menu, whose first row is "any".
int rowOfKey(const std::vector<library::Choice>& choices, const std::string& key) {
    for (std::size_t i = 0; i < choices.size(); ++i)
        if (choices[i].maker.key == key) return static_cast<int>(i) + 1;
    return 0;
}

QString keyAt(const std::vector<library::Choice>& choices, int row) {
    return row >= 1 && static_cast<std::size_t>(row) <= choices.size()
               ? QString::fromStdString(choices[static_cast<std::size_t>(row) - 1].maker.key)
               : QString::fromLatin1(LibraryImages::kAny);
}

// None: no row of that key.
std::optional<library::Maker> makerOf(const std::vector<library::Choice>& choices, const QString& key) {
    if (key == QLatin1String(LibraryImages::kAny)) return library::Maker{};
    const int row = rowOfKey(choices, key.toStdString());
    return row > 0 ? std::optional(choices[static_cast<std::size_t>(row) - 1].maker) : std::nullopt;
}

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
        if (!filter_.favourites()) return;
        sift();
        emit changed();
    });
    facts_.setMaxThreadCount(1);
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

void LibraryImages::removed(const std::vector<std::string>& names) {
    stale_ = true;
    const std::set<std::string> gone(names.begin(), names.end());
    if (std::erase_if(all_, [&gone](const gallery::ImageEntry& image) { return gone.contains(image.filename); }) == 0)
        return;
    sift();
    listChoices();
    emit changed();
}

void LibraryImages::restored(const std::vector<std::string>& files) {
    stale_ = true;
    if (!seen_.read) return;
    for (const std::string& file : files) {
        const std::filesystem::path path(file);
        std::error_code             ec;
        // Undo puts an image back in the folder it was deleted from, which
        // is not this one when Settings changed the folder since.
        if (!std::filesystem::equivalent(path.parent_path(), seen_.folder, ec)) continue;
        const auto                  date = std::filesystem::last_write_time(path, ec);
        const std::string           name = path.filename().string();
        if (ec || library::rowOf(name, all_) >= 0) continue;
        const gallery::ImageEntry image{(seen_.folder / name).string(), name, date};
        all_.insert(std::lower_bound(all_.begin(), all_.end(), image, gallery::listedBefore), image);
    }
    sift();
    listChoices();
    emit changed();
    readMore();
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
    all_ = fresh;
    index_.keepOnly(all_);
    sift();
    listChoices();
    emit folderRead();
    emit changed();
    readMore();
}

void LibraryImages::ticked() {
    if (count() > 0) emit dataChanged(index(0), index(count() - 1), {Selected});
    emit selectionChanged();
}

bool LibraryImages::select(const std::string& name) {
    if (!selection_.toggle(name, images_)) return false;
    ticked();
    return true;
}

bool LibraryImages::selectTo(const std::string& name, const std::string& marked) {
    if (!selection_.extendTo(name, marked, images_)) return false;
    ticked();
    return true;
}

void LibraryImages::selectAll() {
    selection_.all(images_);
    ticked();
}

void LibraryImages::selectNone() {
    selection_.clear();
    ticked();
}

std::vector<std::string> LibraryImages::selectedFiles() const {
    std::vector<std::string> out = selection_.inOrder(images_);
    for (std::string& name : out) name = (seen_.folder / name).string();
    return out;
}

void LibraryImages::sift() {
    const std::vector<gallery::ImageEntry> fresh =
        library::shownOf(all_, index_, filter_, favourites_.names(), held_);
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
    // What is no longer shown is no longer ticked.
    if (selection_.follow(images_)) emit selectionChanged();
}

void LibraryImages::listChoices() {
    std::vector<library::Choice> models = library::modelsOf(all_, index_, filter_.model());
    std::vector<library::Choice> loras  = library::lorasOf(all_, index_, filter_.lora());
    // Said only when they are others: a menu that is open is made again.
    if (models == models_ && loras == loras_) return;
    models_ = std::move(models);
    loras_  = std::move(loras);
    emit choicesChanged();
}

void LibraryImages::readMore() {
    if (reading_) return;
    std::vector<gallery::ImageEntry> missing = index_.missing(all_);
    left_                                    = static_cast<int>(missing.size());
    if (missing.empty()) {
        if (read_ == 0) return;
        const auto took = std::chrono::steady_clock::now() - readBegan_;
        Logger::info("Library: the data of " + library::countText(static_cast<std::size_t>(read_)) + " read in "
                     + std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(took).count()) + " ms");
        read_ = 0;
        return;
    }
    if (read_ == 0) readBegan_ = std::chrono::steady_clock::now();
    reading_ = true;
    facts_.start([this, missing = std::move(missing)] {
        const auto                                               until = std::chrono::steady_clock::now() + kReadFor;
        std::vector<std::pair<gallery::ImageEntry, library::Facts>> found;
        for (const gallery::ImageEntry& image : missing) {
            found.emplace_back(image, readFacts(image));
            if (std::chrono::steady_clock::now() >= until) break;
        }
        QMetaObject::invokeMethod(
            this,
            [this, found = std::move(found)]() mutable {
                reading_ = false;
                read_ += static_cast<int>(found.size());
                for (auto& [image, facts] : found) index_.put(image, std::move(facts));
                // The folder may have changed meanwhile.
                index_.keepOnly(all_);
                sift();
                listChoices();
                // Before it is said: what is said tells how many are left.
                readMore();
                emit changed();
            },
            Qt::QueuedConnection);
    });
}

void LibraryImages::asked() {
    sift();
    listChoices();
    emit filterChanged();
    emit choicesChanged();   // the row that is chosen
    emit changed();
}

void LibraryImages::search(const QString& typed) {
    if (typed == searched()) return;
    filter_.search(typed.toStdString());
    asked();
}

QString LibraryImages::modelAt(int row) const { return keyAt(models_, row); }
QString LibraryImages::loraAt(int row) const { return keyAt(loras_, row); }

bool LibraryImages::chooseModel(const QString& key) {
    const std::optional<library::Maker> model = makerOf(models_, key);
    if (!model) return false;
    filter_.setModel(*model);
    asked();
    return true;
}

bool LibraryImages::chooseLora(const QString& key) {
    const std::optional<library::Maker> lora = makerOf(loras_, key);
    if (!lora) return false;
    filter_.setLora(*lora);
    asked();
    return true;
}

void LibraryImages::switchFavourites() {
    filter_.setFavourites(!filter_.favourites());
    asked();
}

void LibraryImages::switchOtherTools() {
    filter_.setOtherTools(!filter_.otherTools());
    asked();
}

void LibraryImages::clearFilters() {
    filter_ = {};
    asked();
}

void LibraryImages::hold(const std::string& name) {
    if (name == held_) return;
    held_             = name;
    const int  before = count();
    const bool there  = name.empty() || library::rowOf(name, images_) >= 0;
    sift();
    if (count() != before || !there) emit changed();
}

QString LibraryImages::countText() const {
    return QString::fromStdString(library::countText(images_.size(), all_.size(), filter_.on()));
}

QString LibraryImages::readingText() const {
    // Not before the first part is in: a folder read at once says nothing.
    return read_ > 0 && reading_ ? QStringLiteral("Reading %1 of %2").arg(total() - left_).arg(total()) : QString();
}

QStringList LibraryImages::models() const { return namesOf(models_, QStringLiteral("Any model")); }
QStringList LibraryImages::modelNotes() const { return notesOf(models_); }
int         LibraryImages::modelRow() const { return rowOfKey(models_, filter_.model().key); }
QStringList LibraryImages::loras() const { return namesOf(loras_, QStringLiteral("Any LoRA")); }
QStringList LibraryImages::loraNotes() const { return notesOf(loras_); }
int         LibraryImages::loraRow() const { return rowOfKey(loras_, filter_.lora().key); }

int LibraryImages::rowCount(const QModelIndex& parent) const { return parent.isValid() ? 0 : count(); }

QVariant LibraryImages::data(const QModelIndex& index, int role) const {
    if (!index.isValid() || index.row() < 0 || index.row() >= count()) return {};
    const gallery::ImageEntry& image = images_[static_cast<std::size_t>(index.row())];
    switch (role) {
        case Name:  return QString::fromStdString(image.filename);
        case Thumb: return LibraryThumbs::urlOf(image);
        case Favourite: return favourites_.has(image.filename);
        case Selected: return selection_.has(image.filename);
        default:    return {};
    }
}

QHash<int, QByteArray> LibraryImages::roleNames() const { return {{Name, "name"}, {Thumb, "thumb"}, {Favourite, "favourite"}, {Selected, "selected"}}; }

}  // namespace window
