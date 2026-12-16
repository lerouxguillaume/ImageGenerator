#pragma once
// The thumbnails of the Library, given to its tiles as they come in sight
// (image://thumbs/...): from the cache on disk, made there when it is missing
// or of an image of before (gallery::ensureThumb). On threads of their own, so
// that neither the window nor Create's image waits for them; one scrolled out
// of sight before its turn is not made.
#include "../gallery/OutputGallery.hpp"

#include <QImage>
#include <QObject>
#include <QQuickAsyncImageProvider>
#include <QQuickImageResponse>
#include <QRunnable>
#include <QSize>
#include <QString>
#include <QThreadPool>

#include <atomic>
#include <memory>
#include <string>

namespace window {

class LibraryThumbs : public QQuickAsyncImageProvider {
public:
    static constexpr const char* kName = "thumbs";

    LibraryThumbs();

    // With the file's date: a file written again has another URL, so its
    // picture of before is not the one shown.
    static QString urlOf(const gallery::ImageEntry& image);

    QQuickImageResponse* requestImageResponse(const QString& id, const QSize& requestedSize) override;

private:
    QThreadPool pool_;
};

// One of them, on the pool.
class ThumbMaker : public QObject, public QRunnable {
    Q_OBJECT

public:
    ThumbMaker(std::string file, std::shared_ptr<std::atomic<bool>> unwanted)
        : file_(std::move(file)), unwanted_(std::move(unwanted)) {}

    void run() override;

signals:
    // Always, with a null image when there is none.
    void made(const QImage& picture);

private:
    std::string                        file_;
    std::shared_ptr<std::atomic<bool>> unwanted_;
};

class ThumbResponse : public QQuickImageResponse {
    Q_OBJECT

public:
    explicit ThumbResponse(std::shared_ptr<std::atomic<bool>> unwanted) : unwanted_(std::move(unwanted)) {}

    void                 take(const QImage& picture);
    void                 cancel() override { *unwanted_ = true; }
    QQuickTextureFactory* textureFactory() const override;
    QString              errorString() const override;

private:
    QImage                             picture_;
    std::shared_ptr<std::atomic<bool>> unwanted_;
};

}  // namespace window
