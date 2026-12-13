#include "ShownImage.hpp"

#include "../managers/Logger.hpp"

#include <QDir>
#include <QImageReader>
#include <QSize>
#include <QString>

#include <utility>

namespace window {

ShownImage::ShownImage(Raise raise, QObject* parent) : QObject(parent), raise_(std::move(raise)) {}

void ShownImage::show(const std::string& path) {
    image_ = QUrl::fromLocalFile(QString::fromStdString(path));
    emit changed();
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
    // The header alone is read: enough to know it is an image, and its size.
    QImageReader reader(path);
    const QSize  size = reader.size();
    if (!reader.canRead() || !size.isValid()) {
        Logger::warn("Dropped file is not an image the window reads: " + path.toStdString());
        raise_(notice::Kind::Error, "Not shown", "This file is not an image the app reads (PNG, JPEG...).");
        return false;
    }
    Logger::info("Dropped image: " + path.toStdString() + " (" + std::to_string(size.width()) + "x"
                 + std::to_string(size.height()) + ")");
    image_ = file;
    emit changed();
    return true;
}

}  // namespace window
