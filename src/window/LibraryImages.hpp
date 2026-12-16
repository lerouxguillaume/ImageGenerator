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

#include <filesystem>
#include <string>
#include <vector>

namespace window {

class FavouriteImages;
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
    // What a tile reads: the file's name, its thumbnail's URL, its heart.
    enum Role { Name = Qt::UserRole + 1, Thumb, Favourite };

    LibraryImages(Session& session, FavouriteImages& favourites, QObject* parent = nullptr);

    // The Library is the screen shown, or no longer.
    void setShown(bool shown);

    // The folder listed, and its images. Before the first read, the one of the
    // settings and none.
    std::filesystem::path                   folder() const;
    const std::vector<gallery::ImageEntry>& images() const { return images_; }

    // An image was deleted, or is back: seen at once, without the folder's
    // next read. By its file's name; by its path.
    void removed(const std::string& name);
    void restored(const std::string& file);

    bool    ready() const { return seen_.read; }
    int     count() const { return static_cast<int>(images_.size()); }
    QString countText() const { return QString::fromStdString(library::countText(images_.size())); }

    int                    rowCount(const QModelIndex& parent = {}) const override;
    QVariant               data(const QModelIndex& index, int role) const override;
    QHash<int, QByteArray> roleNames() const override;

signals:
    void changed();

private:
    std::filesystem::path folderOfSettings() const;
    void look();
    void take(const library::Seen& seen, const std::vector<gallery::ImageEntry>& fresh);

    Session&                         session_;
    FavouriteImages&                 favourites_;
    QTimer                           timer_;
    library::Seen                    seen_;
    std::vector<gallery::ImageEntry> images_;
    bool                             looking_ = false;
    bool                             stale_   = false;   // what is being read is of before a delete or an undo
    QThreadPool                      reader_;   // last: its end waits for a read that goes on
};

}  // namespace window
