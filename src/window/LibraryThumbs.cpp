#include "LibraryThumbs.hpp"

#include "../gallery/ThumbCache.hpp"
#include "../gallery/ThumbFile.hpp"
#include "../platform/ExecutablePath.hpp"

#include <QByteArray>
#include <QImageReader>
#include <QQuickTextureFactory>
#include <Qt>

#include <filesystem>
#include <utility>

namespace window {
namespace {

// Two: a screen of new images is made in a moment, and a run keeps the rest
// of the processor.
constexpr int kThreads = 2;

// The image itself, small: when the cache cannot be written, or the file is of
// a kind only Qt reads.
QImage smallOf(const QString& file) {
    QImageReader reader(file);
    reader.setAutoTransform(true);
    if (const QSize size = reader.size(); size.isValid()
        && (size.width() > gallery::kThumbSide || size.height() > gallery::kThumbSide))
        reader.setScaledSize(size.scaled(gallery::kThumbSide, gallery::kThumbSide, Qt::KeepAspectRatio));
    return reader.read();
}

}  // namespace

LibraryThumbs::LibraryThumbs() { pool_.setMaxThreadCount(kThreads); }

// The path goes in letters and digits: a URL would read some of a file's
// characters (#, ?, %) as its own.
QString LibraryThumbs::urlOf(const gallery::ImageEntry& image) {
    return QStringLiteral("image://%1/%2/%3")
        .arg(QLatin1String(kName))
        .arg(static_cast<qlonglong>(image.modified.time_since_epoch().count()))
        .arg(QString::fromLatin1(QByteArray::fromStdString(image.path).toHex()));
}

QQuickImageResponse* LibraryThumbs::requestImageResponse(const QString& id, const QSize&) {
    const std::string file     = QByteArray::fromHex(id.section(QLatin1Char('/'), 1).toLatin1()).toStdString();
    const auto        unwanted = std::make_shared<std::atomic<bool>>(false);
    auto*             response = new ThumbResponse(unwanted);
    auto*             maker    = new ThumbMaker(file, unwanted);
    QObject::connect(maker, &ThumbMaker::made, response, &ThumbResponse::take, Qt::QueuedConnection);
    pool_.start(maker);
    return response;
}

void ThumbMaker::run() {
    QImage picture;
    if (!*unwanted_) {
        const std::filesystem::path image(file_);
        const std::string thumb = gallery::ensureThumb(
            image, gallery::thumbCacheDir(platform::localDataDir(), image.parent_path()));
        if (!thumb.empty()) picture = QImage(QString::fromStdString(thumb));
        if (picture.isNull()) picture = smallOf(QString::fromStdString(file_));
    }
    emit made(picture);
}

void ThumbResponse::take(const QImage& picture) {
    picture_ = picture;
    emit finished();
}

QQuickTextureFactory* ThumbResponse::textureFactory() const {
    return QQuickTextureFactory::textureFactoryForImage(picture_);
}

// Not a warning of Qt's in the log for one that was not wanted any more.
QString ThumbResponse::errorString() const {
    return picture_.isNull() && !*unwanted_ ? QStringLiteral("The image could not be read.") : QString();
}

}  // namespace window
