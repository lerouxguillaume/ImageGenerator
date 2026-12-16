#pragma once
// Two to four images of the Library side by side, for their page: those that
// are selected, the oldest at the left, the zoom they share, and their settings,
// which are in the place of the images once these are turned over, all at once.
// A thin adapter over library::compare and zoom::Zoom. It is open for as long
// as they are what is selected: without one that was deleted it goes on with
// the others, while there are two.
#include "../zoom/ImageZoom.hpp"

#include <QObject>
#include <QPointF>
#include <QRectF>
#include <QString>
#include <QVariantList>
#include <QVariantMap>
#include <QtQml/qqmlregistration.h>

#include <string>
#include <vector>

namespace window {

class FavouriteImages;
class LibraryImages;
class Session;

class CompareImages : public QObject {
    Q_OBJECT
    QML_ELEMENT
    QML_UNCREATABLE("made by the window")

    Q_PROPERTY(bool open READ isOpen NOTIFY openChanged)
    // Each a map: name, size ("512 × 512"), image (its URL), data (its file
    // has some). Empty when it is not open.
    Q_PROPERTY(QVariantList sides READ sides NOTIFY changed)
    // The files' names of those that are favourites.
    Q_PROPERTY(QVariantList hearts READ hearts NOTIFY heartsChanged)
    // Their settings, each a map: label, block, sides, which has for each image
    // a list of maps: text, lit. An empty list: that image does not have it.
    Q_PROPERTY(QVariantList rows READ rows NOTIFY changed)
    // The settings are shown, and not the images.
    Q_PROPERTY(bool turned READ isTurned NOTIFY turnedChanged)
    // Both change together; a page gives them back to place().
    Q_PROPERTY(qreal factor READ factor NOTIFY zoomed)
    Q_PROPERTY(QPointF at READ at NOTIFY zoomed)

public:
    CompareImages(Session& session, LibraryImages& images, FavouriteImages& favourites, QObject* parent = nullptr);

    // False: not two to four are selected.
    bool openSelected();
    void close();
    void turn();
    // The names of the others; none when it is not one of them.
    std::vector<std::string> without(const std::string& name) const;
    QString     whyNotOpen() const;

    // Where that side's image is drawn in a pane of that size. `factor` and
    // `at` are the zoom's, given so that a page's binding follows them.
    Q_INVOKABLE QRectF place(int side, qreal w, qreal h, qreal factor, QPointF at) const;
    // The mouse on that side's pane.
    Q_INVOKABLE void wheel(qreal steps, int side, qreal x, qreal y, qreal w, qreal h);
    Q_INVOKABLE void drag(qreal dx, qreal dy, int side, qreal w, qreal h);
    // `density`: the pixels of the screen for one of the page. 100% is the
    // one of the largest image.
    Q_INVOKABLE void toggle(int side, qreal x, qreal y, qreal w, qreal h, qreal density);

    bool         isOpen() const { return !files_.empty(); }
    QVariantList sides() const { return sides_; }
    QVariantList hearts() const;
    QVariantList rows() const { return rows_; }
    bool         isTurned() const { return turned_; }
    qreal        factor() const { return zoom_.factor(); }
    QPointF      at() const { return {zoom_.x(), zoom_.y()}; }

signals:
    void openChanged();
    void changed();
    void heartsChanged();
    void zoomed();
    void turnedChanged();

private:
    void       read(std::vector<std::string> files);
    zoom::Size pictureOf(int side) const;

    Session&                 session_;
    LibraryImages&           images_;
    FavouriteImages&         favourites_;
    std::vector<std::string> files_;   // their paths, the oldest first; none when it is not open
    std::vector<zoom::Size>  sizes_;
    QVariantList             sides_;
    QVariantList             rows_;
    bool                     turned_ = false;
    zoom::Zoom               zoom_;
};

}  // namespace window
