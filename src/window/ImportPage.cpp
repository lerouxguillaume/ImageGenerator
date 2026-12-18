#include "ImportPage.hpp"

#include "Session.hpp"
#include "SettingsPage.hpp"
#include "../import/ModelStore.hpp"
#include "../managers/Logger.hpp"
#include "../platform/ExecutablePath.hpp"
#include "../sd/ort/SdPipeline.hpp"

#include <QDir>
#include <QVariantMap>

#include <filesystem>

namespace window {

namespace {

using State = ModelImporter::State;

QString markOf(import_view::Mark mark) {
    switch (mark) {
        case import_view::Mark::Waiting:   return QStringLiteral("waiting");
        case import_view::Mark::Now:       return QStringLiteral("now");
        case import_view::Mark::Done:      return QStringLiteral("done");
        case import_view::Mark::Failed:    return QStringLiteral("failed");
        case import_view::Mark::Cancelled: return QStringLiteral("cancelled");
    }
    return {};
}

bool ends(State s) { return s == State::Done || s == State::Failed || s == State::Cancelled; }

}  // namespace

ImportPage::ImportPage(Session& session, sd::Pipeline& pipeline, Raise raise, Task task, Imported imported, Use use,
                       QObject* parent)
    : QObject(parent), session_(session), raise_(std::move(raise)), task_(std::move(task)),
      imported_(std::move(imported)), use_(std::move(use)),
      importer_(platform::executableDir() / "scripts", model_store::modelsDir(), platform::localDataDir()) {
    // A re-import replaces a model that may be loaded, or in use by a run:
    // the swap waits for the run and unloads the model first.
    importer_.setReplaceGuard(
        [&pipeline](const std::function<void()>& replace) { pipeline.withModelsReleased(replace); });
    // Packages installed by the import: the image engine, which runs on
    // them, is stopped meanwhile and started after.
    importer_.setPackagesGuard(
        [&pipeline](const std::function<void()>& install) { pipeline.withEngineStopped(install); });
    timer_.setInterval(250);
    connect(&timer_, &QTimer::timeout, this, &ImportPage::sync);
}

void ImportPage::setOpen(bool open) {
    if (open_ == open) return;
    open_ = open;
    emit changed();
}

bool ImportPage::choose() {
    if (running()) return false;
    choosing_ = true;
    emit choosingChanged();
    return true;
}

QUrl ImportPage::chooserStart() const {
    const std::string near = !file_.empty() ? std::filesystem::path(file_).parent_path().string()
                                            : session_.settings.get().importDir;
    return QUrl::fromLocalFile(
        QString::fromStdString(platform::dialogStartFolder(near, platform::executableDir())));
}

void ImportPage::chosen(const QUrl& picked) {
    choosing_ = false;
    emit choosingChanged();
    if (picked.isEmpty() || running()) return;
    file_ = QDir::toNativeSeparators(picked.toLocalFile()).toStdString();
    // The header only: what the file is shows at once, before Import (a LoRA
    // is named before it is refused).
    info_ = SafetensorsInspector::inspect(file_);
    // Another file: the last run's end is let go of.
    importer_.reset();
    facts_ = {};
    line_.clear();
    endText_.clear();
    logPath_.clear();
    id_.clear();
    const std::string folder = std::filesystem::path(file_).parent_path().string();
    if (!folder.empty() && folder != session_.settings.get().importDir)
        session_.settings.change([&folder](AppConfig& c) { c.importDir = folder; });
    Logger::info("Import: file chosen, " + file_ + " (" + info_.modelTypeName() + ", " + info_.architectureName()
                 + ")");
    emit changed();
}

QString ImportPage::what() const { return QString::fromStdString(import_view::whatItIs(info_)); }

QString ImportPage::whyNot() const {
    return QString::fromStdString(import_view::whyNotFile(!file_.empty(), info_));
}

bool ImportPage::running() const { return started() && !ends(facts_.state); }

QString ImportPage::whyNotStart() const {
    if (running()) return QStringLiteral("An import is running.");
    return whyNot();
}

QString ImportPage::whyNotCancel() const {
    return running() ? QString() : QStringLiteral("No import is running.");
}

bool ImportPage::start() {
    if (!whyNotStart().isEmpty()) return false;
    importer_.reset();
    // Read at each import: the folder is a setting.
    importer_.setControlNetDir(platform::appPath(session_.settings.get().controlnetDir));
    Logger::info("Import: " + file_);
    importer_.start(file_);
    endText_.clear();
    logPath_.clear();
    id_.clear();
    timer_.start();
    sync();
    return true;
}

bool ImportPage::cancel() {
    if (!running()) return false;
    importer_.cancel();
    return true;
}

bool ImportPage::use() {
    if (!done() || facts_.controlNet || id_.empty()) return false;
    return use_(id_);
}

bool ImportPage::openLog() {
    if (logPath_.isEmpty()) return false;
    return SettingsPage::openFolder(std::filesystem::path(logPath_.toStdString()).parent_path().string(), raise_);
}

void ImportPage::sync() {
    import_view::Facts now;
    now.state   = importer_.getState();
    now.stopped = importer_.getStoppedPhase();
    now.leaves   = importer_.getLeaves();
    now.replaces = importer_.getReplaces();
    // What the run read of the file, else what its header said at the choice.
    const SafetensorsInfo read = importer_.getInspectionResult();
    now.controlNet = (read.valid ? read : info_).modelType == SafetensorsInfo::ModelType::ControlNet;
    importer_.getExportProgress(now.exportStep, now.exportTotal);
    now.exportName = importer_.getExportStepName();
    now.checks     = importer_.getVerifyChecks();
    const std::vector<std::string> lines = importer_.getLogLines();
    line_    = lines.empty() ? QString() : QString::fromStdString(lines.back());
    seconds_ = importer_.getElapsedSeconds();
    const bool wasRunning = running();
    facts_ = std::move(now);
    if (running()) {
        task_(QStringLiteral("Import of ") + QString::fromStdString(std::filesystem::path(file_).filename().string()),
              QString::fromStdString(import_view::runningLine(facts_)), QStringLiteral("import.cancel"));
    } else if (ends(facts_.state) && (wasRunning || timer_.isActive())) {
        ended();
    }
    emit changed();
}

void ImportPage::ended() {
    timer_.stop();
    task_({}, {}, {});
    const std::string title = import_view::endTitle(facts_);
    const std::string name  = std::filesystem::path(file_).filename().string();
    switch (facts_.state) {
        case State::Done:
            id_ = importer_.getModelId();
            Logger::info("Import: done, " + id_ + " in " + importer_.getOutputDir().string());
            imported_();
            raise_(notice::Kind::Done, title, name);
            break;
        case State::Failed:
            endText_ = QString::fromStdString(importer_.getStatusMsg());
            if (const std::filesystem::path log = importer_.getExportLogPath(); !log.empty())
                logPath_ = QString::fromStdString(log.string());
            Logger::error("Import: failed, " + endText_.toStdString());
            raise_(notice::Kind::Error, title, name + ": " + endText_.toStdString());
            break;
        case State::Cancelled:
            // The run's thread has returned (its process too): what a stopped
            // re-import exported so far is removed now, as the command does.
            importer_.wait();
            model_store::removeUnfinishedImports(model_store::modelsDir(),
                                                 platform::appPath(session_.settings.get().controlnetDir));
            Logger::info("Import: stopped");
            break;
        default: break;
    }
}

QVariantList ImportPage::steps() const {
    QVariantList list;
    for (const import_view::Step& step : import_view::steps(facts_)) {
        QVariantList checks;
        for (const import_view::Check& c : step.checks)
            checks.push_back(QVariantMap{{"name", QString::fromStdString(c.name)},
                                         {"status", QString::fromStdString(c.status)},
                                         {"detail", QString::fromStdString(c.detail)},
                                         {"bad", c.bad}});
        list.push_back(QVariantMap{{"name", QString::fromStdString(step.name)},
                                   {"mark", markOf(step.mark)},
                                   {"detail", QString::fromStdString(step.detail)},
                                   {"checks", checks}});
    }
    return list;
}

QString ImportPage::elapsed() const {
    if (!started()) return {};
    const int s = static_cast<int>(seconds_);
    return s < 60 ? QStringLiteral("%1 s").arg(s)
                  : QStringLiteral("%1 min %2 s").arg(s / 60).arg(s % 60, 2, 10, QLatin1Char('0'));
}

}  // namespace window
