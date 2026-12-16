#pragma once
// The images of the output folder, as the Library lists them, the newest
// first: a thin adapter over library::ImageList, which has the rules. While
// the Library is shown the folder is looked at each second, on a thread of its
// own (a shared folder can be slow); hidden, it is not looked at.
// The thumbnails are LibraryThumbs'.
#include "../library/ImageList.hpp"

#include <QAbstractListModel>
#include <QByteArray>
#include <QHash>
#include <QString>
#include <QThreadPool>
#include <QTimer>
#include <QVariant>
#include <QtQml/qqmlregistration.h>

#include <vector>

namespace window {

class Session;

class LibraryImages : public QAbstractListModel {
    Q_OBJECT
    QML_ELEMENT
    QML_UNCREATABLE("made by the window")

    // The folder was read: before that no count is said.
    Q_PROPERTY(bool ready READ ready NOTIFY changed)
    Q_PROPERTY(int count READ count NOTIFY changed)
    Q_PROPERTY(QString countText READ countText NOTIFY changed)

public:
    // What a tile reads: the file's name, its thumbnail's URL.
    enum Role { Name = Qt::UserRole + 1, Thumb };

    explicit LibraryImages(Session& session, QObject* parent = nullptr);

    // The Library is the screen shown, or no longer.
    void setShown(bool shown);

    bool    ready() const { return seen_.read; }
    int     count() const { return static_cast<int>(images_.size()); }
    QString countText() const { return QString::fromStdString(library::countText(images_.size())); }

    int                    rowCount(const QModelIndex& parent = {}) const override;
    QVariant               data(const QModelIndex& index, int role) const override;
    QHash<int, QByteArray> roleNames() const override;

signals:
    void changed();

private:
    void look();
    void take(const library::Seen& seen, const std::vector<gallery::ImageEntry>& fresh);

    Session&                         session_;
    QTimer                           timer_;
    library::Seen                    seen_;
    std::vector<gallery::ImageEntry> images_;
    bool                             looking_ = false;
    QThreadPool                      reader_;   // last: its end waits for a read that goes on
};

}  // namespace window
