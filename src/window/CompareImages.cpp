#include "CompareImages.hpp"

#include "FavouriteImages.hpp"
#include "LibraryImages.hpp"
#include "LibraryView.hpp"
#include "Session.hpp"
#include "ShownImage.hpp"
#include "../gallery/ImageMetadata.hpp"
#include "../gallery/RecordSummary.hpp"
#include "../library/Compare.hpp"

#include <QUrl>

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <optional>
#include <utility>

namespace window {
namespace {

QVariantList partsOf(const std::vector<library::Part>& parts) {
    QVariantList out;
    for (const library::Part& part : parts)
        out.push_back(QVariantMap{{"text", QString::fromStdString(part.text)}, {"lit", part.lit}});
    return out;
}

std::string nameOf(const std::string& file) { return std::filesystem::path(file).filename().string(); }

}  // namespace

CompareImages::CompareImages(Session& session, LibraryImages& images, FavouriteImages& favourites, QObject* parent)
    : QObject(parent), session_(session), images_(images), favourites_(favourites) {
    connect(&favourites_, &FavouriteImages::changed, this, &CompareImages::heartsChanged);
    connect(&images_, &LibraryImages::selectionChanged, this, [this] {
        if (!isOpen()) return;
        std::vector<std::string> now = images_.selectedFiles();
        std::reverse(now.begin(), now.end());
        const bool fewer = now.size() < files_.size()
                           && std::all_of(now.begin(), now.end(), [this](const std::string& file) {
                                  return std::find(files_.begin(), files_.end(), file) != files_.end();
                              });
        if (fewer && library::whyNoCompare(now.size()).empty()) read(std::move(now));
        else if (now != files_) close();
    });
}

bool CompareImages::openSelected() {
    std::vector<std::string> files = images_.selectedFiles();
    if (!library::whyNoCompare(files.size()).empty()) return false;
    // The list has the newest first; before and after are read the other way.
    std::reverse(files.begin(), files.end());
    zoom_.reset();
    if (turned_) turn();
    read(std::move(files));
    emit zoomed();
    emit openChanged();
    return true;
}

void CompareImages::read(std::vector<std::string> files) {
    files_ = std::move(files);
    sizes_.clear();
    sides_.clear();
    rows_.clear();

    std::vector<std::optional<library::InfoRows>> data;
    for (const std::string& file : files_) {
        const QString         path = QString::fromStdString(file);
        const imagesize::Size size = ShownImage::sizeOf(path);
        sizes_.push_back({static_cast<double>(size.w), static_cast<double>(size.h)});
        data.push_back(recordRows(session_, file));
        sides_.push_back(QVariantMap{
            {"name", QString::fromStdString(nameOf(file))},
            {"size", size.w > 0 ? QStringLiteral("%1 × %2").arg(size.w).arg(size.h) : QString()},
            {"image", QUrl::fromLocalFile(path)},
            {"data", data.back().has_value()}});
    }
    for (const library::ComparedRow& row : library::compare(data)) {
        // Each a list in the list: push_back would join them.
        QVariantList sides;
        for (const std::vector<library::Part>& parts : row.sides) sides.append(QVariant(partsOf(parts)));
        rows_.push_back(QVariantMap{{"label", labelOf(row.label)}, {"block", row.block}, {"sides", sides}});
    }
    emit changed();
    emit heartsChanged();
}

void CompareImages::turn() {
    turned_ = !turned_;
    emit turnedChanged();
}

void CompareImages::close() {
    if (!isOpen()) return;
    files_.clear();
    sizes_.clear();
    sides_.clear();
    rows_.clear();
    emit changed();
    emit heartsChanged();
    emit openChanged();
}

std::vector<std::string> CompareImages::without(const std::string& name) const {
    std::vector<std::string> others;
    for (const std::string& file : files_)
        if (nameOf(file) != name) others.push_back(nameOf(file));
    return others.size() < files_.size() ? others : std::vector<std::string>();
}

QString CompareImages::whyNotOpen() const {
    if (isOpen()) return QStringLiteral("They are shown side by side.");
    return QString::fromStdString(library::whyNoCompare(static_cast<std::size_t>(images_.selected())));
}

QVariantList CompareImages::hearts() const {
    QVariantList out;
    for (const std::string& file : files_)
        if (favourites_.has(nameOf(file))) out.push_back(QString::fromStdString(nameOf(file)));
    return out;
}

zoom::Size CompareImages::pictureOf(int side) const {
    return side >= 0 && static_cast<std::size_t>(side) < sizes_.size() ? sizes_[static_cast<std::size_t>(side)]
                                                                       : zoom::Size{};
}

QRectF CompareImages::place(int side, qreal w, qreal h, qreal, QPointF) const {
    const zoom::Rect at = zoom_.of(pictureOf(side), {w, h});
    return {at.x, at.y, at.w, at.h};
}

void CompareImages::wheel(qreal steps, int side, qreal x, qreal y, qreal w, qreal h) {
    zoom_.wheel(steps, x, y, pictureOf(side), {w, h});
    emit zoomed();
}

void CompareImages::drag(qreal dx, qreal dy, int side, qreal w, qreal h) {
    zoom_.drag(dx, dy, pictureOf(side), {w, h});
    emit zoomed();
}

void CompareImages::toggle(int side, qreal x, qreal y, qreal w, qreal h, qreal density) {
    double full = 0.0;
    for (const zoom::Size& picture : sizes_) full = std::max(full, zoom::fullFactor(picture, {w, h}, density));
    zoom_.toggle(x, y, pictureOf(side), {w, h}, full);
    emit zoomed();
}

}  // namespace window
