#include "LibraryView.hpp"

#include "FavouriteImages.hpp"
#include "LibraryImages.hpp"
#include "LibraryThumbs.hpp"
#include "Session.hpp"
#include "ShownImage.hpp"
#include "../gallery/RecordHistory.hpp"
#include "../gallery/RecordSummary.hpp"

#include <QVariantMap>

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <optional>
#include <utility>
#include <vector>

namespace window {
namespace {

// The window's word for it, as in Fine-tune; the commands keep "CFG".
QString labelOf(const std::string& label) {
    return label == "CFG" ? QStringLiteral("GUIDANCE") : QString::fromStdString(label);
}

}  // namespace

LibraryView::LibraryView(Session& session, LibraryImages& images, FavouriteImages& favourites, QObject* parent)
    : QObject(parent), session_(session), images_(images), favourites_(favourites) {
    // Its data is not read again for it.
    connect(&favourites_, &FavouriteImages::changed, this, &LibraryView::changed);
    connect(&images_, &LibraryImages::changed, this, [this] { follow(false); });
    connect(&images_, &LibraryImages::folderRead, this, [this] { follow(true); });
    // The marked image is hidden by what is asked now: no other is marked in
    // its place, as one is when it is deleted.
    connect(&images_, &LibraryImages::filterChanged, this, [this] {
        if (view_.large()) return;
        const bool there = library::rowOf(view_.name(), images_.images()) >= 0;
        view_.select(there ? view_.name() : std::string(), images_.images());
    });
}

bool LibraryView::open(const QString& name) {
    if (library::rowOf(name.toStdString(), images_.all()) < 0) return false;
    openNew(name.toStdString());
    return true;
}

void LibraryView::openNew(const std::string& name) {
    view_.open(name, images_.images());
    tell(true);
}

void LibraryView::selectNew(const std::string& name) {
    view_.close();
    if (images_.filtered() && library::rowOf(name, images_.images()) < 0) images_.clearFilters();
    view_.select(name, images_.images());
    tell(true);
}

void LibraryView::close() {
    if (!view_.large()) return;
    view_.close();
    tell(true);
}

bool LibraryView::step(int way) {
    if (!view_.step(way < 0 ? gallery::Step::Previous : gallery::Step::Next, 0, images_.images())) return false;
    tell(true);
    return true;
}

void LibraryView::restored(const std::vector<std::string>& names) {
    // Several came from the grid: an image that is open stays.
    if (names.empty() || (names.size() > 1 && view_.large())) return;
    view_.select(names.back(), images_.images());
    tell(true);
}

void LibraryView::move(const QString& key, int columns) {
    using gallery::Step;
    const std::pair<const char*, Step> keys[] = {{"left", Step::Previous}, {"right", Step::Next},
                                                 {"up", Step::RowUp},      {"down", Step::RowDown},
                                                 {"home", Step::First},    {"end", Step::Last}};
    for (const auto& [name, step] : keys) {
        if (key != QLatin1String(name)) continue;
        // With nothing marked yet, any key marks the newest.
        if (view_.step(view_.row() < 0 ? Step::First : step, columns, images_.images())) tell(true);
        return;
    }
}

QString LibraryView::nameAt(int row) const {
    const auto& images = images_.images();
    return row >= 0 && static_cast<std::size_t>(row) < images.size()
               ? QString::fromStdString(images[static_cast<std::size_t>(row)].filename)
               : QString();
}

std::string LibraryView::file() const {
    return view_.large() ? (std::filesystem::path(images_.folder()) / view_.name()).string() : std::string();
}

QString LibraryView::whyNotOpen() const {
    return view_.large() ? QString() : QStringLiteral("Open an image of the Library first.");
}

QString LibraryView::whyNotMarked() const {
    return view_.row() >= 0 ? QString() : QStringLiteral("Choose an image of the Library first.");
}

QString LibraryView::whyNotDelete() const {
    return view_.large() || images_.selected() > 0 ? QString()
                                                   : QStringLiteral("Open an image of the Library, or select some, first.");
}

QString LibraryView::whyNotSheet() const {
    return view_.large() ? QStringLiteral("Go back to all images first.")
                         : QString::fromStdString(library::whyNoSheet(static_cast<std::size_t>(images_.selected())));
}

bool LibraryView::favourite() const { return favourites_.has(view_.name()); }

QString LibraryView::whyNotStep(int way) const {
    if (const QString none = whyNotOpen(); !none.isEmpty()) return none;
    if (way < 0) return view_.row() > 0 ? QString() : QStringLiteral("It is the newest image.");
    return view_.row() >= 0 && view_.row() + 1 < images_.count() ? QString()
                                                                 : QStringLiteral("It is the oldest image.");
}

QString LibraryView::whyNotCreate() const {
    if (const QString none = whyNotOpen(); !none.isEmpty()) return none;
    return rows_.isEmpty() ? QStringLiteral("This file has no generation data.") : QString();
}

QString LibraryView::position() const {
    return view_.row() >= 0 ? QStringLiteral("%1 of %2").arg(view_.row() + 1).arg(images_.count()) : QString();
}

void LibraryView::follow(bool read) {
    // One asked for before the list had it is brought in sight once it has.
    const bool found = view_.row() < 0 && !view_.name().empty();
    view_.follow(images_.images(), read);
    tell(found && view_.row() >= 0);
}

// Of the open image only, and again when the list changes: what it was made
// from may have gone.
void LibraryView::read() {
    const std::string file = this->file();
    const QUrl        image = file.empty() ? QUrl() : QUrl::fromLocalFile(QString::fromStdString(file));
    if (image != image_) {
        image_                     = image;
        const imagesize::Size size = file.empty() ? imagesize::Size{} : ShownImage::sizeOf(image.toLocalFile());
        sizeText_ = size.w > 0 ? QStringLiteral("%1 × %2").arg(size.w).arg(size.h) : QString();
    }
    rows_.clear();
    steps_.clear();
    if (file.empty()) return;

    const std::filesystem::path path(file);
    if (const std::optional<gallery::GenerationRecord> record = gallery::readAnyRecord(path)) {
        const auto& models    = session_.models.list();
        const bool  installed = std::any_of(models.begin(), models.end(),
                                            [&](const models::Entry& m) { return m.id == record->modelId; });
        for (const gallery::InfoRow& row : gallery::summarize(*record, installed))
            rows_.push_back(QVariantMap{{"label", labelOf(row.label)},
                                        {"value", QString::fromStdString(row.value)},
                                        {"block", row.block}});
    }
    const std::vector<gallery::HistoryStep> steps = gallery::history(path);
    if (steps.size() < 2) return;
    for (auto step = steps.rbegin(); step != steps.rend(); ++step) {
        const int row  = library::rowOf(step->file, images_.all());
        QString   what = QString::fromStdString(step->what);
        if (!what.isEmpty()) what[0] = what[0].toUpper();
        steps_.push_back(QVariantMap{
            {"file", QString::fromStdString(step->file)},
            {"what", what},
            {"thumb", row >= 0 ? LibraryThumbs::urlOf(images_.all()[static_cast<std::size_t>(row)]) : QString()},
            {"here", step->file == view_.name()}});
    }
}

void LibraryView::tell(bool chosen) {
    // The open one has its row whatever is asked. The list says so when that
    // changes it, and follow() is then done within this.
    images_.hold(view_.large() ? view_.name() : std::string());
    read();
    emit changed();
    if (wasLarge_ != view_.large()) {
        wasLarge_ = view_.large();
        emit largeSwitched();
    }
    if (chosen) emit this->chosen();
}

}  // namespace window
