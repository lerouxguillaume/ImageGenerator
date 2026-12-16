#pragma once
// The images of the output folder, as the Library lists them, the newest
// first, those its search and its filters leave: a thin adapter over
// library::ImageList and library::Filter, which have the rules. While
// the Library is shown the folder is looked at each second, on a thread of its
// own (a shared folder can be slow); hidden, it is not looked at.
// What the filters go by is in the files: each is read once, a few at a time,
// on a thread of its own, and the images come in as they are found.
// The thumbnails are LibraryThumbs'.
#include "../library/Filter.hpp"
#include "../library/ImageList.hpp"
#include "../library/Selection.hpp"

#include <QAbstractListModel>
#include <QByteArray>
#include <QHash>
#include <QString>
#include <QStringList>
#include <QThreadPool>
#include <QTimer>
#include <QVariant>
#include <QtQml/qqmlregistration.h>

#include <chrono>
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
    // How many are shown, and how many the folder has.
    Q_PROPERTY(int count READ count NOTIFY changed)
    Q_PROPERTY(int total READ total NOTIFY changed)
    Q_PROPERTY(QString countText READ countText NOTIFY changed)
    // "Reading 120 of 305" while the files are read; "" once they are.
    Q_PROPERTY(QString readingText READ readingText NOTIFY changed)

    // What is asked: something, the text searched as typed, one model or LoRA
    // by its name ("" for any) and its row of the lists, the two switches.
    Q_PROPERTY(bool filtered READ filtered NOTIFY filterChanged)
    Q_PROPERTY(QString searched READ searched NOTIFY filterChanged)
    Q_PROPERTY(QString model READ model NOTIFY filterChanged)
    Q_PROPERTY(QString lora READ lora NOTIFY filterChanged)
    Q_PROPERTY(bool favouritesOnly READ favouritesOnly NOTIFY filterChanged)
    Q_PROPERTY(bool otherToolsOnly READ otherToolsOnly NOTIFY filterChanged)
    // The rows of the two menus, "Any model" and "Any LoRA" first, and under
    // each its count of images; the row that is chosen.
    Q_PROPERTY(QStringList models READ models NOTIFY choicesChanged)
    Q_PROPERTY(QStringList modelNotes READ modelNotes NOTIFY choicesChanged)
    Q_PROPERTY(int modelRow READ modelRow NOTIFY choicesChanged)
    Q_PROPERTY(QStringList loras READ loras NOTIFY choicesChanged)
    Q_PROPERTY(QStringList loraNotes READ loraNotes NOTIFY choicesChanged)
    Q_PROPERTY(int loraRow READ loraRow NOTIFY choicesChanged)
    // The images that are ticked: how many, "3 selected".
    Q_PROPERTY(int selected READ selected NOTIFY selectionChanged)
    Q_PROPERTY(QString selectedText READ selectedText NOTIFY selectionChanged)

public:
    // What a tile reads: the file's name, its thumbnail's URL, its heart,
    // whether it is ticked.
    enum Role { Name = Qt::UserRole + 1, Thumb, Favourite, Selected };

    LibraryImages(Session& session, FavouriteImages& favourites, QObject* parent = nullptr);

    // The Library is the screen shown, or no longer.
    void setShown(bool shown);

    // The folder listed, and its images. Before the first read, the one of the
    // settings and none.
    std::filesystem::path                   folder() const;
    const std::vector<gallery::ImageEntry>& images() const { return images_; }
    // Those the filters hide too.
    const std::vector<gallery::ImageEntry>& all() const { return all_; }

    // The search, as it is typed.
    Q_INVOKABLE void search(const QString& typed);
    // What library.model and library.lora take: the key of a row of the menu,
    // kAny for the first. False: no image was made with it.
    static constexpr const char* kAny = "any";
    Q_INVOKABLE QString modelAt(int row) const;
    Q_INVOKABLE QString loraAt(int row) const;
    bool chooseModel(const QString& key);
    bool chooseLora(const QString& key);
    void switchFavourites();
    void switchOtherTools();
    void clearFilters();
    // The keyboard is to go to the search field.
    void askSearch() { emit searchAsked(); }

    // The image that is open stays in the list whatever is asked (shownOf);
    // "" for none.
    void hold(const std::string& name);

    // The ticks (library::Selection); false: no image of that name is shown.
    // `marked`: the image the keys are on, where a first range starts.
    bool select(const std::string& name);
    bool selectTo(const std::string& name, const std::string& marked);
    void selectAll();
    void selectNone();
    // Their paths, in the order of the list.
    std::vector<std::string> selectedFiles() const;

    // Images were deleted, or are back: seen at once, without the folder's
    // next read. By their files' names; by their paths.
    void removed(const std::vector<std::string>& names);
    void restored(const std::vector<std::string>& files);

    bool    ready() const { return seen_.read; }
    int     count() const { return static_cast<int>(images_.size()); }
    int     total() const { return static_cast<int>(all_.size()); }
    QString countText() const;
    int     selected() const { return static_cast<int>(selection_.count()); }
    QString selectedText() const { return QString::fromStdString(library::selectedText(selection_.count())); }
    QString readingText() const;

    bool    filtered() const { return filter_.on(); }
    QString searched() const { return QString::fromStdString(filter_.typed()); }
    QString model() const { return QString::fromStdString(filter_.model().name); }
    QString lora() const { return QString::fromStdString(filter_.lora().name); }
    bool    favouritesOnly() const { return filter_.favourites(); }
    bool    otherToolsOnly() const { return filter_.otherTools(); }

    QStringList models() const;
    QStringList modelNotes() const;
    int         modelRow() const;
    QStringList loras() const;
    QStringList loraNotes() const;
    int         loraRow() const;

    int                    rowCount(const QModelIndex& parent = {}) const override;
    QVariant               data(const QModelIndex& index, int role) const override;
    QHash<int, QByteArray> roleNames() const override;

signals:
    void changed();
    // The folder was read; `changed` comes after.
    void folderRead();
    void selectionChanged();
    // What is asked is another; the list is already the new one, and
    // `changed` comes after.
    void filterChanged();
    void choicesChanged();
    void searchAsked();

private:
    std::filesystem::path folderOfSettings() const;
    void look();
    void take(const library::Seen& seen, const std::vector<gallery::ImageEntry>& fresh);
    // The list made again from all_; the menus; after a change of the filter.
    void sift();
    void listChoices();
    void ticked();
    void asked();
    // The next files whose data is not known are read.
    void readMore();

    Session&                         session_;
    FavouriteImages&                 favourites_;
    QTimer                           timer_;
    library::Seen                    seen_;
    std::vector<gallery::ImageEntry> all_;
    std::vector<gallery::ImageEntry> images_;    // those shown
    std::string                      held_;
    library::Index                   index_;
    library::Filter                  filter_;
    library::Selection               selection_;
    std::vector<library::Choice>     models_;
    std::vector<library::Choice>     loras_;
    bool                             reading_ = false;
    int                              read_    = 0;   // since the last time none was left to read
    int                              left_    = 0;   // to read, when the last part began
    std::chrono::steady_clock::time_point readBegan_;
    bool                             looking_ = false;
    bool                             stale_   = false;   // what is being read is of before a delete or an undo
    QThreadPool                      facts_;
    QThreadPool                      reader_;   // the two last: their end waits for a read that goes on
};

}  // namespace window
