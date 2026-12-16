#pragma once
// The images in the trash of the output folder, for the Library's page of
// them: the last deleted first, which are ticked, the one the keys are on. A
// thin adapter over gallery::inTrash, library::Selection and library::View.
// The trash is read on a thread of its own: at the start, when the folder or
// what is in the trash changes. The first read of a folder removes for good
// what was deleted more than gallery::kTrashKept ago.
#include "../gallery/Trash.hpp"
#include "../library/Selection.hpp"
#include "../library/View.hpp"

#include <QAbstractListModel>
#include <QByteArray>
#include <QHash>
#include <QString>
#include <QThreadPool>
#include <QVariant>
#include <QtQml/qqmlregistration.h>

#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace window {

class Session;

class TrashImages : public QAbstractListModel {
    Q_OBJECT
    QML_ELEMENT
    QML_UNCREATABLE("made by the window")

    // Its page is the one the Library shows.
    Q_PROPERTY(bool open READ isOpen NOTIFY openChanged)
    Q_PROPERTY(int count READ count NOTIFY changed)
    Q_PROPERTY(QString countText READ countText NOTIFY changed)
    // How long an image stays there ("30 days").
    Q_PROPERTY(QString keptText READ keptText CONSTANT)
    Q_PROPERTY(int selected READ selected NOTIFY changed)
    Q_PROPERTY(QString selectedText READ selectedText NOTIFY changed)
    // The row the keys are on, -1 for none.
    Q_PROPERTY(int row READ row NOTIFY changed)

public:
    // What a tile reads: its file's name in the trash, by which the commands
    // are asked, the one it had, its thumbnail's URL, how long ago it was
    // deleted, whether it is ticked.
    enum Role { File = Qt::UserRole + 1, Name, Thumb, When, Selected };

    explicit TrashImages(Session& session, QObject* parent = nullptr);

    void setOpen(bool open);
    void readAgain();

    // As LibraryImages' and LibraryView's.
    bool select(const std::string& file);
    bool selectTo(const std::string& file);
    void selectAll();
    void selectNone();
    Q_INVOKABLE void move(const QString& key, int columns);
    Q_INVOKABLE QString fileAt(int row) const;

    std::vector<gallery::Trashed> selectedImages() const;

    bool    isOpen() const { return open_; }
    int     count() const { return static_cast<int>(images_.size()); }
    QString countText() const;
    QString keptText() const;
    int     selected() const { return static_cast<int>(selection_.count()); }
    QString selectedText() const { return QString::fromStdString(library::selectedText(selection_.count())); }
    int     row() const { return view_.row(); }

    int                    rowCount(const QModelIndex& parent = {}) const override;
    QVariant               data(const QModelIndex& index, int role) const override;
    QHash<int, QByteArray> roleNames() const override;

signals:
    void changed();
    void openChanged();

private:
    void take(const std::filesystem::path& folder, std::vector<gallery::InTrash> fresh);
    void ticked();

    Session&                           session_;
    bool                               open_ = false;
    std::vector<gallery::ImageEntry>   images_;
    std::map<std::string, std::string> names_;   // by the name in the trash
    library::Selection                 selection_;
    library::View                      view_;
    std::filesystem::path              folder_;   // read last
    bool                               reading_ = false;
    bool                               again_   = false;   // asked for during a read
    QThreadPool                        reader_;   // last: its end waits for a read that goes on
};

}  // namespace window
