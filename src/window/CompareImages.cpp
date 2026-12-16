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
        if (now != files_) close();
    });
}

bool CompareImages::openSelected() {
    std::vector<std::string> files = images_.selectedFiles();
    if (files.size() != 2) return false;
    // The list has the newest first; before and after are read the other way.
    std::reverse(files.begin(), files.end());
    files_ = std::move(files);
    sizes_.clear();
    sides_.clear();
    rows_.clear();
    zoom_.reset();

    std::vector<std::optional<std::vector<gallery::InfoRow>>> data;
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
    const library::Comparison compared = library::compare(data[0], data[1]);
    for (const library::Difference& row : compared.rows)
        rows_.push_back(QVariantMap{{"label", labelOf(row.label)},
                                    {"block", row.block},
                                    {"left", partsOf(row.left)},
                                    {"right", partsOf(row.right)}});
    same_ = QString::fromStdString(compared.same);
    emit changed();
    emit heartsChanged();
    emit zoomed();
    emit openChanged();
    return true;
}

void CompareImages::close() {
    if (!isOpen()) return;
    files_.clear();
    sizes_.clear();
    sides_.clear();
    rows_.clear();
    same_.clear();
    emit changed();
    emit heartsChanged();
    emit openChanged();
}

std::string CompareImages::otherThan(const std::string& name) const {
    if (!isOpen()) return {};
    if (nameOf(files_[0]) == name) return nameOf(files_[1]);
    return nameOf(files_[1]) == name ? nameOf(files_[0]) : std::string();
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
    zoom_.toggle(x, y, pictureOf(side), {w, h},
                 std::max(zoom::fullFactor(pictureOf(0), {w, h}, density),
                          zoom::fullFactor(pictureOf(1), {w, h}, density)));
    emit zoomed();
}

}  // namespace window
