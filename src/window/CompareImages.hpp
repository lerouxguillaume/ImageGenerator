#pragma once
// Two images of the Library side by side, for their page: the two that are
// selected, the older one at the left, what differs between them and the zoom
// they share. A thin adapter over library::compare and zoom::Zoom. It is open
// for as long as these two are what is selected: one deleted, or hidden by a
// filter, closes it.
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
    // What differs, each a map: label, block, left and right, which are lists
    // of maps: text, lit. An empty list: that side does not have it.
    Q_PROPERTY(QVariantList rows READ rows NOTIFY changed)
    Q_PROPERTY(QString same READ same NOTIFY changed)
    // Both change together; a page gives them back to place().
    Q_PROPERTY(qreal factor READ factor NOTIFY zoomed)
    Q_PROPERTY(QPointF at READ at NOTIFY zoomed)

public:
    CompareImages(Session& session, LibraryImages& images, FavouriteImages& favourites, QObject* parent = nullptr);

    // False: two are not selected.
    bool openSelected();
    void close();
    // The other of the two; "" when it is not one of them.
    std::string otherThan(const std::string& name) const;
    QString     whyNotOpen() const;

    // Where that side's image is drawn in a pane of that size. `factor` and
    // `at` are the zoom's, given so that a page's binding follows them.
    Q_INVOKABLE QRectF place(int side, qreal w, qreal h, qreal factor, QPointF at) const;
    // The mouse on that side's pane.
    Q_INVOKABLE void wheel(qreal steps, int side, qreal x, qreal y, qreal w, qreal h);
    Q_INVOKABLE void drag(qreal dx, qreal dy, int side, qreal w, qreal h);
    // `density`: the pixels of the screen for one of the page. 100% is the
    // one of the larger image.
    Q_INVOKABLE void toggle(int side, qreal x, qreal y, qreal w, qreal h, qreal density);

    bool         isOpen() const { return !files_.empty(); }
    QVariantList sides() const { return sides_; }
    QVariantList hearts() const;
    QVariantList rows() const { return rows_; }
    QString      same() const { return same_; }
    qreal        factor() const { return zoom_.factor(); }
    QPointF      at() const { return {zoom_.x(), zoom_.y()}; }

signals:
    void openChanged();
    void changed();
    void heartsChanged();
    void zoomed();

private:
    zoom::Size pictureOf(int side) const;

    Session&                 session_;
    LibraryImages&           images_;
    FavouriteImages&         favourites_;
    std::vector<std::string> files_;   // their paths, the left one first; none when it is not open
    std::vector<zoom::Size>  sizes_;
    QVariantList             sides_;
    QVariantList             rows_;
    QString                  same_;
    zoom::Zoom               zoom_;
};

}  // namespace window
