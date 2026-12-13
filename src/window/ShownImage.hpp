#pragma once
// The image Create shows: the last one a job wrote, or one dropped on the
// window. What a dropped file is for (a source to redraw, a guide) comes with
// the tools that use one; today it is shown, and the log says its path.
#include "../notice/NoticeList.hpp"

#include <QObject>
#include <QUrl>
#include <QtQml/qqmlregistration.h>

#include <functional>
#include <string>

namespace window {

class ShownImage : public QObject {
    Q_OBJECT
    QML_ELEMENT
    QML_UNCREATABLE("made by the window")

    // Empty before the first image.
    Q_PROPERTY(QUrl image READ image NOTIFY changed)

public:
    using Raise = std::function<void(notice::Kind, const std::string& title, const std::string& text)>;

    explicit ShownImage(Raise raise, QObject* parent = nullptr);

    // A file the app wrote.
    void show(const std::string& path);

    // What was dropped on the image area (the command create.image): it is
    // shown when it is an image; anything else is said in a notice and
    // changes nothing. False then.
    bool drop(const QUrl& file);

    QUrl image() const { return image_; }

signals:
    void changed();

private:
    Raise raise_;
    QUrl  image_;
};

}  // namespace window
