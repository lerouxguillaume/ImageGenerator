#pragma once
// The strip of the images made since the app was opened and the image Create
// shows, for the pages: a thin adapter over create::ImageStrip, which has the
// rules, and the way in of a file dropped on the window. What a dropped file
// is for (a source to redraw, a guide) is the tools' to say: it is shown, and
// the log says its path.
#include "../create/ImageStrip.hpp"
#include "../notice/NoticeList.hpp"
#include "../size/ImageSize.hpp"

#include <QObject>
#include <QStringList>
#include <QUrl>
#include <QtQml/qqmlregistration.h>

#include <functional>
#include <string>

namespace window {

class ShownImage : public QObject {
    Q_OBJECT
    QML_ELEMENT
    QML_UNCREATABLE("made by the window")

    // Empty when none is shown.
    Q_PROPERTY(QUrl image READ image NOTIFY changed)
    // Its file's name, and its size ("512 × 768"); "" when none is shown.
    Q_PROPERTY(QString name READ name NOTIFY changed)
    Q_PROPERTY(QString sizeText READ sizeText NOTIFY changed)
    // Its width over its height; 0 when none is shown.
    Q_PROPERTY(double shape READ shape NOTIFY changed)
    // The strip, the newest first, as URLs; which of them is shown, -1 for
    // none of them.
    Q_PROPERTY(QStringList tiles READ tiles NOTIFY tilesChanged)
    Q_PROPERTY(int tile READ tile NOTIFY changed)
    // A run goes on; and it is what is looked at, in place of the image.
    Q_PROPERTY(bool running READ running NOTIFY changed)
    Q_PROPERTY(bool watching READ watching NOTIFY changed)
    // The image the run is made from; empty for a generation.
    Q_PROPERTY(QUrl source READ source NOTIFY changed)

public:
    using Raise = std::function<void(notice::Kind, const std::string& title, const std::string& text)>;

    explicit ShownImage(Raise raise, QObject* parent = nullptr);

    // The strip, changed by `change` and then told to the pages.
    void change(const std::function<void(create::ImageStrip&)>& change);
    const create::ImageStrip& strip() const { return strip_; }

    // What was dropped on the image area (the command create.image): it is
    // shown when it is an image; anything else is said in a notice and
    // changes nothing. False then.
    bool drop(const QUrl& file);

    // What a drop gave, as create.image is asked for it: the file's path as
    // the system writes it, so the log's line reads as one typed does
    // (--debug-drop); what is not a file stays as it came, and is refused.
    Q_INVOKABLE QString fileOf(const QUrl& dropped) const;
    // The file of a tile, which create.show is asked with.
    Q_INVOKABLE QString fileOfTile(int tile) const;

    // Of any image, from its header alone; {0, 0}: none the window reads.
    static imagesize::Size sizeOf(const QString& path);
    // As it is seen: a photo's orientation applied. 0 x 0: none, or not read.
    imagesize::Size size() const { return size_; }

    QUrl        image() const { return image_; }
    double      shape() const { return size_.h > 0 ? static_cast<double>(size_.w) / size_.h : 0.0; }
    QString     name() const { return image_.fileName(); }
    QString     sizeText() const;
    QUrl        source() const { return source_; }
    QStringList tiles() const { return tiles_; }
    int         tile() const { return strip_.shownIndex(); }
    bool        running() const { return strip_.running(); }
    bool        watching() const { return strip_.watching(); }

signals:
    void changed();
    void tilesChanged();

private:
    Raise              raise_;
    create::ImageStrip strip_;
    QUrl               image_;
    imagesize::Size    size_;
    QUrl               source_;
    QStringList        tiles_;
};

}  // namespace window
