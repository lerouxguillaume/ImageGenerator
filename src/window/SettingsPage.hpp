#pragma once
// The Settings page: the five folders of the app (settings::kFolders), the
// Python packages of the import (light or CUDA, pyenv::switchRow), and what
// this computer is. A thin adapter: whether a folder can be taken is
// settings::whyNotFolder's, the row of the packages pyenv::switchRow's, and a
// change is written by settings::Store. A folder takes effect at once, with
// no Save: the lists are read again (folderChanged) and the Library reads the
// new image folder when it is shown.
#include "../config/SettingsFolders.hpp"
#include "../gpu/GpuMemory.hpp"
#include "../import/PythonEnvSwitch.hpp"
#include "../notice/NoticeList.hpp"

#include <QObject>
#include <QString>
#include <QTimer>
#include <QUrl>
#include <QVariantList>
#include <QtQml/qqmlregistration.h>

#include <array>
#include <functional>
#include <optional>
#include <string>

namespace window {

class Session;

class SettingsPage : public QObject {
    Q_OBJECT
    QML_ELEMENT
    QML_UNCREATABLE("made by the window")

    // The folders in the page's order; each a map: id, label, note, text
    // (what the field shows: the folder in use, or one typed that was not
    // taken), why (why that one was not, "" when nothing was refused).
    Q_PROPERTY(QVariantList folders READ folders NOTIFY foldersChanged)
    Q_PROPERTY(int folderCount READ folderCount CONSTANT)
    // The folder whose chooser is open (its id), "" when none; and where it
    // opens.
    Q_PROPERTY(QString choosing READ choosing NOTIFY choosingChanged)
    Q_PROPERTY(QUrl chooserStart READ chooserStart NOTIFY choosingChanged)

    // The row of the Python packages: shown on Windows with an NVIDIA card
    // only (pyenv::cudaStateOffered); its state, a second line, and the
    // labels of its two buttons ("" for none).
    Q_PROPERTY(bool pythonShown READ pythonShown NOTIFY pythonChanged)
    Q_PROPERTY(QString pythonText READ pythonText NOTIFY pythonChanged)
    Q_PROPERTY(QString pythonNote READ pythonNote NOTIFY pythonChanged)
    Q_PROPERTY(QString pythonPrimary READ pythonPrimary NOTIFY pythonChanged)
    Q_PROPERTY(QString pythonSecondary READ pythonSecondary NOTIFY pythonChanged)

    // This computer: the graphics card, and the build (as --version says it).
    Q_PROPERTY(QString card READ card NOTIFY cardChanged)
    Q_PROPERTY(QString build READ build CONSTANT)

public:
    using Raise    = std::function<void(notice::Kind, const std::string& title, const std::string& text)>;
    using Reading  = std::function<gpu::GpuMemory()>;
    // A job of the frame: its title and what it is doing; an empty title
    // when it is over (Activity::setTask).
    using Task     = std::function<void(const QString& title, const QString& note)>;

    SettingsPage(Session& session, Raise raise, Reading reading, Task task, QObject* parent = nullptr);

    // The page is shown: what the disk and the card say is read again.
    void setShown(bool shown);
    // The card's reading changed.
    void readCard();

    // A folder typed into its field (`id`: settings::kFolders' id), or chosen
    // in the chooser. False: not taken, and the row says why.
    Q_INVOKABLE bool setFolder(const QString& id, const QString& typed);
    // The chooser closed: the folder chosen, or an empty URL.
    Q_INVOKABLE void chosen(const QUrl& folder);

    // The commands (settings.choose, settings.open): a folder by its id.
    bool choose(const QString& id);
    bool open(const QString& id);
    // A folder opened in the system's file manager (Explorer); a notice when
    // it is not there or the system did not open it. The Models page's too.
    static bool openFolder(const std::string& where, const Raise& raise);
    // settings.python, settings.pythonother: the row's first or second button.
    bool pythonButton(bool first);
    QString whyNotPython(bool first) const;
    // A change of the packages is running.
    bool pythonRunning() const { return python_.isRunning(); }

    QVariantList folders() const;
    int          folderCount() const { return static_cast<int>(std::size(settings::kFolders)); }
    QString      choosing() const { return choosing_; }
    QUrl         chooserStart() const;
    bool         pythonShown() const { return pythonShown_; }
    QString      pythonText() const { return QString::fromStdString(row_.text); }
    QString      pythonNote() const { return QString::fromStdString(row_.note); }
    QString      pythonPrimary() const { return QString::fromStdString(row_.primary); }
    QString      pythonSecondary() const { return QString::fromStdString(row_.secondary); }
    QString      card() const { return card_; }
    QString      build() const { return build_; }

signals:
    void foldersChanged();
    void choosingChanged();
    void pythonChanged();
    void cardChanged();
    // A folder in use is another one: who reads it reads it again.
    void folderChanged(settings::Folder folder);

private:
    struct Refused {
        std::string typed;
        std::string why;
    };
    // The row of the packages as the switch and the files say it now; the
    // switch's end is told.
    void syncPython();
    void startPython(pyenv::State wanted);

    Session& session_;
    Raise    raise_;
    Reading  reading_;
    Task     task_;
    // A folder typed and not taken, by the place of its folder in kFolders.
    std::array<std::optional<Refused>, std::size(settings::kFolders)> refused_;
    QString  choosing_;
    QString  card_;
    QString  build_;

    bool             pythonShown_ = false;
    pyenv::Asking    asking_      = pyenv::Asking::None;   // the change a first click asked about
    pyenv::SwitchRow row_;
    PythonEnvSwitch::State wasState_ = PythonEnvSwitch::State::Idle;
    QTimer           pythonTimer_;           // while a change runs: pip's line and its end
    // Last: its thread is stopped (a change cancelled) before the rest goes.
    PythonEnvSwitch  python_;
};

}  // namespace window
