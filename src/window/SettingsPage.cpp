#include "SettingsPage.hpp"

#include "Session.hpp"
#include "../managers/Logger.hpp"
#include "../platform/ExecutablePath.hpp"
#include "../sd/ort/SdPipeline.hpp"

#include <QDesktopServices>
#include <QDir>
#include <QVariantMap>

#include <chrono>
#include <cstddef>
#include <filesystem>
#include <system_error>

namespace window {

namespace {

// The place of a folder in settings::kFolders.
std::size_t placeOf(settings::Folder folder) {
    for (std::size_t i = 0; i < std::size(settings::kFolders); ++i)
        if (settings::kFolders[i].folder == folder) return i;
    return 0;
}

QString text(std::string_view s) { return QString::fromUtf8(s.data(), static_cast<qsizetype>(s.size())); }

}  // namespace

SettingsPage::SettingsPage(Session& session, Raise raise, Reading reading, Task task, QObject* parent)
    : QObject(parent)
    , session_(session)
    , raise_(std::move(raise))
    , reading_(std::move(reading))
    , task_(std::move(task))
    , python_(platform::localDataDir(), platform::executableDir() / "scripts" / "requirements_import.txt") {
    std::string build = Logger::buildLine();
    while (!build.empty() && build.back() == '\n') build.pop_back();
    build_ = QString::fromStdString(build);
    // pip's last line, and the end of the change.
    pythonTimer_.setInterval(std::chrono::milliseconds(250));
    connect(&pythonTimer_, &QTimer::timeout, this, &SettingsPage::syncPython);
}

void SettingsPage::setShown(bool shown) {
    if (!shown) return;
    readCard();
    // The image engine runs on these packages: stopped while they change,
    // started after.
    python_.setChangeGuard(
        [this](const std::function<void()>& change) { session_.pipeline.withEngineStopped(change); });
    python_.refresh();   // what the environment's files say now
    syncPython();
}

void SettingsPage::readCard() {
    const gpu::GpuMemory now = reading_();
    const QString        line = QString::fromStdString(gpu::cardLine(now));
    const bool           shown = pyenv::cudaStateOffered(now.detected);
    if (line != card_) {
        card_ = line;
        emit cardChanged();
    }
    if (shown != pythonShown_) {
        pythonShown_ = shown;
        emit pythonChanged();
    }
}

QVariantList SettingsPage::folders() const {
    QVariantList list;
    const AppConfig& config = session_.settings.get();
    for (std::size_t i = 0; i < std::size(settings::kFolders); ++i) {
        const settings::FolderSpec& spec    = settings::kFolders[i];
        const auto&                 refused = refused_[i];
        list.push_back(QVariantMap{
            {"id", text(spec.id)},
            {"label", text(spec.label)},
            {"note", text(spec.note)},
            {"text", QString::fromStdString(refused ? refused->typed : settings::valueOf(config, spec.folder))},
            {"why", QString::fromStdString(refused ? refused->why : std::string())},
            // What Escape puts back: the folder in use.
            {"inUse", QString::fromStdString(settings::valueOf(config, spec.folder))}});
    }
    return list;
}

bool SettingsPage::setFolder(const QString& id, const QString& typed) {
    const std::optional<settings::Folder> folder = settings::folderOf(id.toStdString());
    if (!folder) return false;
    auto&             refused = refused_[placeOf(*folder)];
    const std::string wanted  = settings::tidied(typed.toStdString());
    const std::string label(settings::specOf(*folder).label);
    // The one in use, typed again: what was refused before is let go.
    if (wanted == settings::valueOf(session_.settings.get(), *folder)) {
        if (refused) {
            refused.reset();
            emit foldersChanged();
        }
        return true;
    }
    if (const std::string why = settings::whyNotFolder(wanted, platform::executableDir()); !why.empty()) {
        Logger::info("Settings: folder of " + label + " not taken: \"" + wanted + "\": " + why);
        refused = Refused{typed.toStdString(), why};
        emit foldersChanged();
        return false;
    }
    refused.reset();
    session_.settings.change([&](AppConfig& config) { settings::valueOf(config, *folder) = wanted; });
    Logger::info("Settings: folder of " + label + " is now " + wanted + " ("
                 + platform::appPath(wanted) + ")");
    emit foldersChanged();
    emit folderChanged(*folder);
    return true;
}

bool SettingsPage::choose(const QString& id) {
    if (!settings::folderOf(id.toStdString())) return false;
    if (choosing_ == id) return true;
    choosing_ = id;
    emit choosingChanged();
    return true;
}

QUrl SettingsPage::chooserStart() const {
    const std::optional<settings::Folder> folder = settings::folderOf(choosing_.toStdString());
    if (!folder) return {};
    const std::string start =
        platform::dialogStartFolder(settings::valueOf(session_.settings.get(), *folder), platform::executableDir());
    return start.empty() ? QUrl() : QUrl::fromLocalFile(QString::fromStdString(start));
}

void SettingsPage::chosen(const QUrl& folder) {
    const QString id = choosing_;
    choosing_.clear();
    emit choosingChanged();
    if (folder.isEmpty() || !folder.isLocalFile()) return;
    // With the system's separators, as the chooser shows it.
    setFolder(id, QDir::toNativeSeparators(folder.toLocalFile()));
}

bool SettingsPage::open(const QString& id) {
    const std::optional<settings::Folder> folder = settings::folderOf(id.toStdString());
    if (!folder) return false;
    return openFolder(platform::appPath(settings::valueOf(session_.settings.get(), *folder)), raise_);
}

bool SettingsPage::openFolder(const std::string& where, const Raise& raise) {
    std::error_code ec;
    if (!std::filesystem::is_directory(where, ec)) {
        raise(notice::Kind::Error, "Folder not opened", "There is no folder at " + where + " yet.");
        return false;
    }
    if (!QDesktopServices::openUrl(QUrl::fromLocalFile(QString::fromStdString(where)))) {
        Logger::error("Window: the system did not open " + where);
        raise(notice::Kind::Error, "Folder not opened", "The system did not open " + where + ".");
        return false;
    }
    return true;
}

QString SettingsPage::whyNotPython(bool first) const {
    if (!pythonShown_) return QStringLiteral("Only on Windows with an NVIDIA card.");
    const std::string& label = first ? row_.primary : row_.secondary;
    return label.empty() ? QStringLiteral("Not offered now.") : QString();
}

bool SettingsPage::pythonButton(bool first) {
    if (!whyNotPython(first).isEmpty()) return false;
    switch (first ? row_.primaryAction : row_.secondaryAction) {
        case pyenv::RowAction::AskCuda: asking_ = pyenv::Asking::Cuda; break;
        case pyenv::RowAction::AskLight: asking_ = pyenv::Asking::Light; break;
        case pyenv::RowAction::Dismiss: asking_ = pyenv::Asking::None; break;
        case pyenv::RowAction::ToCuda:
            asking_ = pyenv::Asking::None;
            Logger::info("Settings: Python packages, change to CUDA asked");
            startPython(pyenv::State::Cuda);
            break;
        case pyenv::RowAction::ToLight:
            asking_ = pyenv::Asking::None;
            Logger::info("Settings: Python packages, change to light asked");
            startPython(pyenv::State::Light);
            break;
        case pyenv::RowAction::Cancel:
            Logger::info("Settings: Python packages, change cancelled");
            python_.cancel();
            break;
        case pyenv::RowAction::None: return false;
    }
    syncPython();
    return true;
}

void SettingsPage::startPython(pyenv::State wanted) {
    // Refused at once: an import has the packages.
    if (!python_.start(wanted) && python_.state() == PythonEnvSwitch::State::Refused)
        raise_(notice::Kind::Error, "Python packages not changed", python_.lastLine());
}

void SettingsPage::syncPython() {
    using S             = PythonEnvSwitch::State;
    const S        now  = python_.state();
    const bool     runs = now == S::Running;
    const QString  task = python_.target() == pyenv::State::Cuda ? QStringLiteral("CUDA packages for the import")
                                                                 : QStringLiteral("Light packages for the import");
    if (runs && !pythonTimer_.isActive()) pythonTimer_.start();
    if (!runs) pythonTimer_.stop();
    if (runs) task_(task, QString::fromStdString(python_.lastLine()));
    // The end of a change: Activity lets it go, a notice says how it went.
    if (wasState_ == S::Running && !runs) {
        task_(QString(), QString());
        switch (now) {
            case S::Done:
                raise_(notice::Kind::Done, task.toStdString() + " installed", "");
                break;
            case S::Cancelled:
                raise_(notice::Kind::Done, task.toStdString() + ": cancelled", "The next import finishes the change.");
                break;
            case S::Failed:
            case S::Refused:
                raise_(notice::Kind::Error, task.toStdString() + ": not installed", python_.lastLine());
                break;
            case S::Idle:
            case S::Running: break;
        }
    }
    wasState_ = now;

    const pyenv::SwitchRow row =
        pyenv::switchRow(now, python_.target(), python_.lastLine(), python_.situation(), asking_);
    if (row != row_) {
        row_ = row;
        emit pythonChanged();
    }
}

}  // namespace window
