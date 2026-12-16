#include "ShownImage.hpp"

#include "../managers/Logger.hpp"

#include <QDir>
#include <QImageIOHandler>
#include <QImageReader>
#include <QSize>
#include <QString>

#include <cstddef>
#include <filesystem>
#include <system_error>
#include <utility>

namespace window {

imagesize::Size ShownImage::sizeOf(const QString& path) {
    if (path.isEmpty()) return {};   // no image is shown: Qt would warn of it
    QImageReader reader(path);
    QSize        size = reader.size();
    if (!reader.canRead() || !size.isValid()) return {};
    // A photo taken on its side is read upright, by the page and by a run.
    if (reader.transformation() & QImageIOHandler::TransformationRotate90) size.transpose();
    return {size.width(), size.height()};
}

ShownImage::ShownImage(Raise raise, QObject* parent) : QObject(parent), raise_(std::move(raise)) {}

void ShownImage::change(const std::function<void(create::ImageStrip&)>& change) {
    change(strip_);
    const auto urlOf = [](const std::string& file) {
        return file.empty() ? QUrl() : QUrl::fromLocalFile(QString::fromStdString(file));
    };
    const QUrl image = urlOf(strip_.shown());
    if (image != image_) size_ = sizeOf(image.toLocalFile());
    image_  = image;
    source_ = urlOf(strip_.source());
    QStringList tiles;
    for (const std::string& file : strip_.files()) tiles.push_back(urlOf(file).toString(QUrl::FullyEncoded));
    const bool others = tiles != tiles_;
    tiles_            = tiles;
    if (others) emit tilesChanged();
    emit changed();
}

QString ShownImage::sizeText() const {
    return size_.w > 0 ? QStringLiteral("%1 × %2").arg(size_.w).arg(size_.h) : QString();
}

QString ShownImage::fileOfTile(int tile) const {
    const auto& files = strip_.files();
    return tile >= 0 && static_cast<std::size_t>(tile) < files.size()
               ? QString::fromStdString(files[static_cast<std::size_t>(tile)])
               : QString();
}

QString ShownImage::fileOf(const QUrl& dropped) const {
    const QString path = dropped.toLocalFile();
    return path.isEmpty() ? dropped.toString() : QDir::toNativeSeparators(path);
}

bool ShownImage::drop(const QUrl& file) {
    const QString path = file.toLocalFile();
    if (path.isEmpty()) {
        Logger::warn("Dropped on the window, not a file: " + file.toString().toStdString());
        raise_(notice::Kind::Error, "Not shown", "What was dropped is not a file.");
        return false;
    }
    const imagesize::Size size = sizeOf(path);
    if (size.w <= 0) {
        Logger::warn("Dropped file is not an image the window reads: " + path.toStdString());
        raise_(notice::Kind::Error, "Not shown", "This file is not an image the app reads (PNG, JPEG...).");
        return false;
    }
    Logger::info("Dropped image: " + path.toStdString() + " (" + std::to_string(size.w) + "x"
                 + std::to_string(size.h) + ")");
    // One of the strip dropped on it is that one, however its path is written.
    std::string shown = path.toStdString();
    for (const std::string& known : strip_.files()) {
        std::error_code ec;
        if (std::filesystem::equivalent(std::filesystem::path(known), std::filesystem::path(shown), ec)) shown = known;
    }
    change([&shown](create::ImageStrip& strip) { strip.showOther(shown); });
    return true;
}

}  // namespace window
