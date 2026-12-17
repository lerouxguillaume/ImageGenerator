#include "DatasetImages.hpp"

#include "LibraryThumbs.hpp"
#include "Session.hpp"
#include "SettingsPage.hpp"
#include "../managers/Logger.hpp"
#include "../platform/ExecutablePath.hpp"
#include "../train/TrainScreen.hpp"

#include <QDir>

#include <chrono>
#include <system_error>
#include <utility>

namespace fs = std::filesystem;

namespace window {
namespace {

std::string pathOf(const QUrl& url) { return QDir::toNativeSeparators(url.toLocalFile()).toStdString(); }

QUrl folderUrl(const std::string& folder) {
    return folder.empty() ? QUrl() : QUrl::fromLocalFile(QString::fromStdString(folder));
}

}  // namespace

DatasetImages::DatasetImages(Session& session, Raise raise, Selected selected, QObject* parent)
    : QAbstractListModel(parent), session_(session), raise_(std::move(raise)), selected_(std::move(selected)) {}

fs::path DatasetImages::outputDir() const { return platform::appPath(session_.settings.get().outputDir); }

void DatasetImages::setShown(bool shown) {
    shown_ = shown;
    if (!shown) return;
    if (!isOpen() && !tried_) {
        tried_ = true;
        // The dataset of the last session. One that is gone is not an error to
        // show at each opening: its row stays in the menu and says so when picked.
        const std::vector<std::string>& recent = session_.settings.get().trainDatasets;
        if (!recent.empty()
            && train::openRefusal(platform::appPath(recent.front()), outputDir()).empty())
            open(recent.front());
        return;
    }
    read();
}

void DatasetImages::readAgain() {
    if (shown_) read();
}

bool DatasetImages::open(const std::string& folder) {
    const std::string refusal = train::openRefusal(platform::appPath(folder), outputDir());
    if (!refusal.empty()) {
        Logger::info("Train: folder not opened (" + folder + "): " + refusal);
        raise_(notice::Kind::Error, "Dataset not opened", refusal, {});
        return false;
    }
    emit leaving();
    setStep(Images);
    open_ = folder;
    beginResetModel();
    dataset_ = train::readDataset(platform::appPath(open_));
    endResetModel();
    emit changed();
    Logger::info("Train: dataset opened: " + folder + " (" + train::countsLine(dataset_) + ")");
    const std::vector<std::string> recent = train::withRecent(session_.settings.get().trainDatasets, folder);
    if (recent != session_.settings.get().trainDatasets)
        session_.settings.change([&recent](AppConfig& config) { config.trainDatasets = recent; });
    emit recentChanged();
    return true;
}

fs::path DatasetImages::folderPath() const { return isOpen() ? fs::path(platform::appPath(open_)) : fs::path(); }

void DatasetImages::setStep(Step step) {
    if (step_ == step) return;
    step_ = step;
    emit stepChanged();
}

// A whole reset when the names changed, a change of rows when only captions
// or ticks did.
void DatasetImages::read() {
    if (!isOpen()) return;
    const auto      began = std::chrono::steady_clock::now();
    train::Dataset  fresh = train::readDataset(platform::appPath(open_));
    const long long ms    = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - began).count();
    if (ms >= 100) Logger::info("Train: the dataset was read in " + std::to_string(ms) + " ms");
    bool sameNames = fresh.images.size() == dataset_.images.size();
    for (std::size_t i = 0; sameNames && i < fresh.images.size(); ++i)
        sameNames = fresh.images[i].name == dataset_.images[i].name;
    if (!sameNames) {
        beginResetModel();
        dataset_ = std::move(fresh);
        endResetModel();
    } else if (!(fresh.images == dataset_.images)) {
        dataset_ = std::move(fresh);
        emit dataChanged(index(0), index(count() - 1));
    } else {
        return;
    }
    emit changed();
}

bool DatasetImages::openFolder(const QString& folder) {
    if (folder.isEmpty()) return false;
    return open(folder.toStdString());
}

void DatasetImages::setChoosing(const QString& what) {
    if (choosing_ == what) return;
    choosing_ = what;
    emit choosingChanged();
}

void DatasetImages::chooseFolder() { setChoosing(QStringLiteral("open")); }

QString DatasetImages::whyNotNew(const QString& name) const {
    const fs::path root = train::newDatasetRoot(session_.settings.get().trainDatasets);
    // None opened: the chooser gives the folder, the name is checked alone first.
    if (root.empty()) return QString::fromStdString(train::datasetNameRefusal(name.toStdString()));
    return QString::fromStdString(train::newDatasetRefusal(platform::appPath(root.string()), name.toStdString()));
}

bool DatasetImages::newDataset(const QString& name) {
    if (const QString why = whyNotNew(name); !why.isEmpty()) {
        raise_(notice::Kind::Error, "Dataset not made", why.toStdString(), {});
        return false;
    }
    const fs::path root = train::newDatasetRoot(session_.settings.get().trainDatasets);
    if (root.empty()) {
        newName_ = name;
        setChoosing(QStringLiteral("where"));
        return true;
    }
    const fs::path made = train::createDataset(platform::appPath(root.string()), name.toStdString());
    if (made.empty()) {
        Logger::error("Train: the dataset " + name.toStdString() + " could not be made in " + root.string());
        raise_(notice::Kind::Error, "Dataset not made",
               "The folder could not be made in " + platform::appPath(root.string()) + ".", {});
        return false;
    }
    Logger::info("Train: dataset made: " + made.string());
    return open(made.string());
}

bool DatasetImages::showFolder() {
    if (!isOpen()) return false;
    return SettingsPage::openFolder(platform::appPath(open_), [this](notice::Kind kind, const std::string& title,
                                                                     const std::string& text) {
        raise_(kind, title, text, {});
    });
}

QString DatasetImages::whyNotOpen() const {
    return isOpen() ? QString() : QStringLiteral("Open a dataset first.");
}

bool DatasetImages::chooseFiles() {
    if (!isOpen()) return false;
    setChoosing(QStringLiteral("files"));
    return true;
}

QUrl DatasetImages::chooserStart() const {
    std::string from;
    if (choosing_ == QLatin1String("files")) from = !filesFrom_.empty() ? filesFrom_ : open_;
    else if (choosing_ == QLatin1String("where")) from = {};
    else from = !open_.empty() ? open_
              : session_.settings.get().trainDatasets.empty() ? std::string()
                                                              : session_.settings.get().trainDatasets.front();
    return folderUrl(platform::dialogStartFolder(from, platform::executableDir()));
}

void DatasetImages::chosenFolder(const QUrl& folder) {
    const QString what = choosing_;
    setChoosing({});
    const QString name = std::exchange(newName_, QString());
    if (folder.isEmpty() || !folder.isLocalFile()) return;
    const std::string path = pathOf(folder);
    if (what == QLatin1String("open")) {
        open(path);
    } else if (what == QLatin1String("library")) {
        addSelected(QString::fromStdString(path));
    } else if (what == QLatin1String("where")) {
        if (const std::string why = train::newDatasetRefusal(path, name.toStdString()); !why.empty()) {
            raise_(notice::Kind::Error, "Dataset not made", why, {});
            return;
        }
        const fs::path made = train::createDataset(path, name.toStdString());
        if (made.empty()) {
            Logger::error("Train: the dataset " + name.toStdString() + " could not be made in " + path);
            raise_(notice::Kind::Error, "Dataset not made", "The folder could not be made in " + path + ".", {});
            return;
        }
        Logger::info("Train: dataset made: " + made.string());
        open(made.string());
    }
}

void DatasetImages::chosenFiles(const QList<QUrl>& files) {
    setChoosing({});
    if (files.isEmpty()) return;
    filesFrom_ = fs::path(pathOf(files.front())).parent_path().string();
    addFiles(pathsOf(files));
}

QString DatasetImages::pathsOf(const QList<QUrl>& urls) const {
    QStringList paths;
    for (const QUrl& url : urls)
        if (url.isLocalFile()) paths << QString::fromStdString(pathOf(url));
    return paths.join(QLatin1Char('\n'));
}

bool DatasetImages::addFiles(const QString& paths) {
    if (!isOpen()) return false;
    std::vector<fs::path> given;
    for (const QString& path : paths.split(QLatin1Char('\n'), Qt::SkipEmptyParts)) given.emplace_back(path.toStdString());
    if (given.empty()) return false;
    const fs::path           folder = platform::appPath(open_);
    const train::IncomingPlan plan  = train::planIncoming(folder, given);
    const train::IncomingResult result = train::addIncoming(folder, plan);
    Logger::info("Train: " + std::to_string(result.added.size()) + " image(s) copied into " + folder.string()
                 + (result.failed > 0 ? ", " + std::to_string(result.failed) + " not copied: " + result.firstError
                                      : std::string()));
    read();
    std::string line = train::addedLine(result.added.size(), result.failed, result.firstError,
                                        train::datasetName(open_));
    const std::string note = train::incomingNote(plan);
    if (line.empty() && note.empty()) {
        raise_(notice::Kind::Error, "Nothing added", "No image was given.", {});
        return false;
    }
    if (!note.empty()) line += (line.empty() ? "" : ". ") + note;
    // Some came without a caption: they can be written from here.
    bool withoutCaption = false;
    for (const std::string& name : result.added)
        if (const train::DatasetImage* image = dataset_.find(name); image && !image->hasCaption()) withoutCaption = true;
    // Only a copy that failed stays until closed: files that are not images,
    // left as asked, are said and leave (QA pass 44).
    raise_(result.failed > 0 ? notice::Kind::Error : notice::Kind::Done,
           result.added.empty() ? "Nothing added" : "Images added", line,
           withoutCaption ? notice::Action{"train.captions", "Caption them"} : notice::Action{});
    return !result.added.empty();
}

bool DatasetImages::switchLeftOut(const QString& name) {
    const train::DatasetImage* image = dataset_.find(name.toStdString());
    if (!image || !image->hasCaption()) return false;
    const bool leftOut = !image->leftOut;
    if (!train::setLeftOut(platform::appPath(open_), image->name, leftOut)) {
        Logger::error("Train: " + std::string(train::kDatasetFile) + " not written in " + platform::appPath(open_));
        raise_(notice::Kind::Error, "Not changed",
               "The file " + std::string(train::kDatasetFile) + " could not be written in " + platform::appPath(open_)
                   + ".",
               {});
        return false;
    }
    Logger::info("Train: " + image->name + (leftOut ? " taken out of" : " back in") + " the training");
    read();
    return true;
}

bool DatasetImages::addSelected(const QString& folder) {
    if (folder.isEmpty()) {
        setChoosing(QStringLiteral("library"));
        return true;
    }
    const std::vector<std::string> files = selected_();
    if (files.empty()) return false;
    const std::string target  = folder.toStdString();
    const std::string refusal = train::openRefusal(platform::appPath(target), outputDir());
    if (!refusal.empty()) {
        raise_(notice::Kind::Error, "Not added", refusal, {});
        return false;
    }
    std::size_t count = 0;
    int         failed = 0;
    std::string firstError;
    for (const std::string& file : files) {
        // No caption: a caption is one the user wrote. The copy keeps the
        // image's data, which "Start from its prompt" reads.
        const train::AddResult result = train::addImage(platform::appPath(target), file);
        if (result.ok()) {
            ++count;
        } else {
            ++failed;
            if (firstError.empty()) firstError = result.error;
        }
    }
    Logger::info("Train: " + std::to_string(count) + " image(s) of the Library copied into "
                 + platform::appPath(target)
                 + (failed > 0 ? ", " + std::to_string(failed) + " not copied: " + firstError : std::string()));
    added(target, count, failed, firstError);
    return count > 0;
}

void DatasetImages::added(const std::string& folder, std::size_t count, int failed, const std::string& firstError) {
    // The dataset added to is the one open from now: Open shows it.
    if (open_.empty() || !train::sameFolder(platform::appPath(open_), platform::appPath(folder))) open(folder);
    else read();
    raise_(failed > 0 ? notice::Kind::Error : notice::Kind::Done, count > 0 ? "Images added" : "Nothing added",
           train::addedLine(count, failed, firstError, train::datasetName(folder)),
           count > 0 ? notice::Action{"nav.train", "Open"} : notice::Action{});
}

QString DatasetImages::name() const { return QString::fromStdString(train::datasetName(open_)); }
QString DatasetImages::folder() const { return isOpen() ? QString::fromStdString(platform::appPath(open_)) : QString(); }
QString DatasetImages::countsText() const {
    return isOpen() ? QString::fromStdString(train::countsLine(dataset_)) : QString();
}
bool DatasetImages::countsWarn() const { return dataset_.usedCount() < dataset_.images.size(); }

QStringList DatasetImages::recentNames() const {
    QStringList names;
    for (const std::string& folder : session_.settings.get().trainDatasets)
        names << QString::fromStdString(train::datasetName(folder));
    return names;
}

QStringList DatasetImages::recentFolders() const {
    QStringList folders;
    for (const std::string& folder : session_.settings.get().trainDatasets)
        folders << QString::fromStdString(platform::appPath(folder));
    return folders;
}

QString DatasetImages::recentFolderAt(int row) const {
    const QStringList folders = recentFolders();
    return row >= 0 && row < folders.size() ? folders.at(row) : QString();
}

int DatasetImages::recentRow() const {
    if (!isOpen()) return -1;
    const std::vector<std::string>& recent = session_.settings.get().trainDatasets;
    for (std::size_t i = 0; i < recent.size(); ++i)
        if (train::sameFolder(platform::appPath(recent[i]), platform::appPath(open_))) return static_cast<int>(i);
    return -1;
}

QString DatasetImages::newWhere() const {
    const fs::path root = train::newDatasetRoot(session_.settings.get().trainDatasets);
    return root.empty() ? QString() : QString::fromStdString(platform::appPath(root.string()));
}

int DatasetImages::rowCount(const QModelIndex& parent) const { return parent.isValid() ? 0 : count(); }

QVariant DatasetImages::data(const QModelIndex& index, int role) const {
    if (!index.isValid() || index.row() >= count()) return {};
    const train::DatasetImage& image = dataset_.images[static_cast<std::size_t>(index.row())];
    switch (role) {
    case Name: return QString::fromStdString(image.name);
    case Thumb: {
        std::error_code ec;
        const auto      modified = fs::last_write_time(image.file, ec);
        return LibraryThumbs::urlOf({image.file.string(), image.name, ec ? fs::file_time_type{} : modified});
    }
    case Caption: return QString::fromStdString(train::captionLine(image));
    case Mark: return static_cast<int>(train::markOf(image));
    default: return {};
    }
}

QHash<int, QByteArray> DatasetImages::roleNames() const {
    return {{Name, "name"}, {Thumb, "thumb"}, {Caption, "caption"}, {Mark, "mark"}};
}

}  // namespace window
