#pragma once
// The dataset open on the Train screen and its images, as the Images step
// shows them: a thin adapter over src/train (TrainDataset, TrainScreen), which
// have the rules. Opening a folder writes nothing into it; what is written
// there are copies (addIncoming, addImage) and the ticks (setLeftOut, in
// dataset.json); nothing here deletes an image. The datasets opened last are
// the settings' `trainDatasets`; the first opens again with the screen.
// The folder is read when the screen is shown, after each change made here,
// and when the window comes back to the front (files added by hand). The
// thumbnails are LibraryThumbs', kept in the app's data folder, not in the
// dataset.
#include "../notice/NoticeList.hpp"
#include "../train/TrainDataset.hpp"

#include <QAbstractListModel>
#include <QList>
#include <QString>
#include <QStringList>
#include <QUrl>
#include <QtQml/qqmlregistration.h>

#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace window {

class Session;

class DatasetImages : public QAbstractListModel {
    Q_OBJECT
    QML_ELEMENT
    QML_UNCREATABLE("made by the window")

    // A dataset is open: its name (its folder's), its folder, the line that
    // counts its images (train::countsLine) and whether some are not used.
    Q_PROPERTY(bool open READ isOpen NOTIFY changed)
    Q_PROPERTY(QString name READ name NOTIFY changed)
    Q_PROPERTY(QString folder READ folder NOTIFY changed)
    Q_PROPERTY(QString countsText READ countsText NOTIFY changed)
    Q_PROPERTY(bool countsWarn READ countsWarn NOTIFY changed)
    Q_PROPERTY(int count READ count NOTIFY changed)
    // The datasets opened last, newest first: their names and folders; the
    // row of the one open, -1 for none.
    Q_PROPERTY(QStringList recentNames READ recentNames NOTIFY recentChanged)
    Q_PROPERTY(QStringList recentFolders READ recentFolders NOTIFY recentChanged)
    Q_PROPERTY(int recentRow READ recentRow NOTIFY recentChanged)
    // Where "New dataset" makes its folder, as a line for the menu; "" when
    // none was opened (the chooser asks where).
    Q_PROPERTY(QString newWhere READ newWhere NOTIFY recentChanged)
    // A system chooser to open, and where: "" none, "open" (a dataset's
    // folder), "where" (the folder a new dataset goes in), "library" (the
    // dataset the Library's selection goes into), "files" (images to add).
    Q_PROPERTY(QString choosing READ choosing NOTIFY choosingChanged)
    Q_PROPERTY(QUrl chooserStart READ chooserStart NOTIFY choosingChanged)
    // The step of Train shown (Step).
    Q_PROPERTY(int step READ step NOTIFY stepChanged)

public:
    // What a tile reads: the file's name, its thumbnail's URL, the start of
    // its caption or "Needs a caption", its mark (train::ImageMark: 0 used,
    // 1 left out, 2 no caption).
    enum Role { Name = Qt::UserRole + 1, Thumb, Caption, Mark };

    // The steps of Train's header.
    enum Step { Images = 0, Captions = 1, Train = 2, Pick = 3 };
    Q_ENUM(Step)

    using Raise    = std::function<void(notice::Kind, const std::string& title, const std::string& text,
                                        const notice::Action& action)>;
    // The paths of the images selected in the Library.
    using Selected = std::function<std::vector<std::string>()>;

    DatasetImages(Session& session, Raise raise, Selected selected, QObject* parent = nullptr);

    // The Train screen is shown, or no longer; the window came to the front.
    void setShown(bool shown);
    void readAgain();
    // Reads the open folder again now (a caption was written).
    void read();

    // The dataset open, and its folder (absolute); empty: none.
    const train::Dataset& dataset() const { return dataset_; }
    std::filesystem::path folderPath() const;

    int  step() const { return step_; }
    void setStep(Step step);

    // A folder opened as the dataset (train.dataset; a chooser's): false, and
    // a notice saying why, when it cannot be; the one open stays.
    bool openFolder(const QString& folder);
    // The chooser of a dataset's folder.
    void chooseFolder();
    // A new dataset of that name (train.newdataset), beside the one opened
    // last; none opened: the chooser asks where first. False, and why, when
    // it cannot be made.
    bool newDataset(const QString& name);
    QString whyNotNew(const QString& name) const;
    // The open dataset's folder in the system's file manager.
    bool showFolder();
    // The chooser of images to add (train.add).
    bool chooseFiles();
    // Files given from outside (the chooser, a drop): the paths, one a line.
    bool addFiles(const QString& paths);
    // An image taken out of the training, or back in (train.leaveout).
    bool switchLeftOut(const QString& name);
    // The Library's selection copied into the dataset of that folder, which
    // is then the one open (library.todataset); "" : the chooser asks which.
    bool addSelected(const QString& folder);

    QString whyNotOpen() const;

    // The chooser closed: the folder chosen, or an empty URL; the files.
    Q_INVOKABLE void chosenFolder(const QUrl& folder);
    Q_INVOKABLE void chosenFiles(const QList<QUrl>& files);
    // The folder of a row of recentFolders; "" past them.
    Q_INVOKABLE QString recentFolderAt(int row) const;
    // A drop's URLs, as addFiles takes them.
    Q_INVOKABLE QString pathsOf(const QList<QUrl>& urls) const;

    bool        isOpen() const { return !open_.empty(); }
    QString     name() const;
    QString     folder() const;
    QString     countsText() const;
    bool        countsWarn() const;
    int         count() const { return static_cast<int>(dataset_.images.size()); }
    QStringList recentNames() const;
    QStringList recentFolders() const;
    int         recentRow() const;
    QString     newWhere() const;
    QString     choosing() const { return choosing_; }
    QUrl        chooserStart() const;

    int                    rowCount(const QModelIndex& parent = {}) const override;
    QVariant               data(const QModelIndex& index, int role) const override;
    QHash<int, QByteArray> roleNames() const override;

signals:
    void changed();
    // Another folder is about to be opened: what is written of the open one
    // is written now.
    void leaving();
    void stepChanged();
    void recentChanged();
    void choosingChanged();

private:
    // Opens `folder` (as typed or chosen) and puts it first in the list.
    bool open(const std::string& folder);
    void setChoosing(const QString& what);
    // The images copied into `folder` and that it is now open; a notice.
    void added(const std::string& folder, std::size_t count, int failed, const std::string& firstError);
    std::filesystem::path outputDir() const;

    Session&       session_;
    Raise          raise_;
    Selected       selected_;
    std::string    open_;      // as config.json holds it; "" none
    train::Dataset dataset_;
    bool           shown_    = false;
    bool           tried_    = false;   // the last dataset was tried at the first show
    int            step_     = Images;
    QString        choosing_;
    QString        newName_;            // waiting for "where"
    std::string    filesFrom_;          // the folder the images came from last
};

}  // namespace window
