#include "TrainPage.hpp"

#include "DatasetImages.hpp"
#include "JobQueue.hpp"
#include "Session.hpp"
#include "../family/ModelFamily.hpp"
#include "../import/ImportPlan.hpp"
#include "../managers/Logger.hpp"
#include "../platform/ExecutablePath.hpp"
#include "../prompt/PromptTokenCount.hpp"
#include "../sd/ort/SdPipeline.hpp"
#include "../train/TrainScreen.hpp"

#include <QDir>
#include <QVariantMap>

#include <algorithm>
#include <chrono>
#include <exception>
#include <utility>

namespace window {

namespace {

namespace fs = std::filesystem;

QString markWord(train::CheckMark mark) {
    switch (mark) {
        case train::CheckMark::Blocker: return QStringLiteral("blocker");
        case train::CheckMark::Warning: return QStringLiteral("warning");
        case train::CheckMark::Fine:    return QStringLiteral("fine");
    }
    return {};
}

train::RunPhase phaseOf(LoraTrainer::State state) {
    using S = LoraTrainer::State;
    switch (state) {
        case S::Loading:  return train::RunPhase::Loading;
        case S::Caching:  return train::RunPhase::Caching;
        case S::Training: return train::RunPhase::Training;
        default:          return train::RunPhase::Preparing;
    }
}

}  // namespace

TrainPage::TrainPage(Session& session, sd::Pipeline& pipeline, DatasetImages& dataset, JobQueue& jobs, Raise raise,
                     Task task, OtherTask otherTask, LorasChanged lorasChanged, QObject* parent)
    : QObject(parent), session_(session), pipeline_(pipeline), dataset_(dataset), jobs_(jobs),
      raise_(std::move(raise)), task_(std::move(task)), otherTask_(std::move(otherTask)),
      lorasChanged_(std::move(lorasChanged)),
      trainer_(platform::executableDir() / "scripts", platform::localDataDir()) {
    typed_.setSingleShot(true);
    typed_.setInterval(400);
    connect(&typed_, &QTimer::timeout, this, &TrainPage::requestChecks);
    timer_.setInterval(500);
    connect(&timer_, &QTimer::timeout, this, &TrainPage::sync);
    // Another dataset: its own fields, its own trainings.
    connect(&dataset_, &DatasetImages::leaving, this, [this] {
        QTimer::singleShot(0, this, [this] {
            checked_.reset();
            checkError_.clear();
            emit formChanged();
            emit checksChanged();
            refreshRuns();
        });
    });
    // Images added or a caption written while the step is shown.
    connect(&dataset_, &DatasetImages::changed, this, [this] {
        if (shown_ && !running()) soon();
    });
    // The line is empty again: the card can be given back, and read. A job
    // has come to it: the checks read it as it is, and Start says why.
    connect(&jobs_, &JobQueue::changed, this, [this] {
        if (shown_ && cardHeld_ != jobOnCard() && !running()) requestChecks();
    });
}

TrainPage::~TrainPage() {
    if (trainer_.isRunning()) Logger::info("Train: training ended (stopped): the app was closed while it ran.");
    if (worker_.joinable()) worker_.join();
}

// ── The fields ───────────────────────────────────────────────────────────────

const train::Form& TrainPage::form() const {
    const std::string folder = dataset_.folder().toStdString();
    if (const auto it = forms_.find(folder); it != forms_.end()) return it->second;
    // The name that replaces nothing, and what the dataset's last training was.
    const fs::path    lora = loraDir();
    const std::string base = train::datasetName(folder);
    const std::string free = train::validDatasetName(base) ? train::freeName(lora, base) : std::string();
    std::optional<train::RunRecord> last;
    if (!folder.empty()) {
        const train::RunGroups groups = train::groupRuns(train::listRuns(lora), dataset_.folderPath());
        if (!groups.ofDataset.empty()) last = groups.ofDataset.front().record;
    }
    return forms_.emplace(folder, train::firstForm(free, last)).first->second;
}

train::Form& TrainPage::formNow() {
    form();
    return forms_[dataset_.folder().toStdString()];
}

void TrainPage::setName(const QString& text) {
    if (running() || text.toStdString() == form().name) return;
    formNow().name = text.toStdString();
    emit formChanged();
    soon();
}

void TrainPage::setTrigger(const QString& text) {
    if (running() || text.toStdString() == form().trigger) return;
    formNow().trigger = text.toStdString();
    emit formChanged();
    soon();
}

void TrainPage::setLength(const QString& text) {
    if (running() || text.toStdString() == form().length) return;
    formNow().length = text.toStdString();
    emit formChanged();
    soon();
}

bool TrainPage::setLearns(const QString& kind) {
    train::Preset preset;
    if (kind == QLatin1String("character")) preset = train::Preset::Character;
    else if (kind == QLatin1String("outfit")) preset = train::Preset::OutfitOrObject;
    else return false;
    train::Form& f = formNow();
    if (f.preset == preset) return true;
    // A length left as the preset had it follows the preset.
    if (f.length == std::to_string(train::numbersOf(f.preset).steps))
        f.length = std::to_string(train::numbersOf(preset).steps);
    f.preset = preset;
    emit formChanged();
    requestChecks();
    return true;
}

std::vector<std::pair<std::string, std::string>> TrainPage::trainable() const {
    std::vector<std::pair<std::string, std::string>> out;
    for (const models::Entry& e : session_.models.list())
        if (modelfamily::of(e.type).trainable) out.emplace_back(e.id, e.displayName);
    return out;
}

std::string TrainPage::modelId() const {
    std::vector<std::string> ids;
    for (const auto& [id, name] : trainable()) ids.push_back(id);
    const models::Entry* create = session_.models.current();
    return train::modelFor(ids, form().modelId, create ? create->id : std::string());
}

bool TrainPage::setModel(const QString& id) {
    const std::string asked = id.toStdString();
    for (const auto& [model, name] : trainable())
        if (model == asked) {
            formNow().modelId = asked;
            emit formChanged();
            requestChecks();
            return true;
        }
    return false;
}

QString TrainPage::modelIdAt(int row) const {
    const auto list = trainable();
    return row >= 0 && row < static_cast<int>(list.size()) ? QString::fromStdString(list[static_cast<std::size_t>(row)].first)
                                                           : QString();
}

QStringList TrainPage::models() const {
    QStringList out;
    for (const auto& [id, name] : trainable()) out.push_back(QString::fromStdString(name));
    return out;
}

int TrainPage::model() const {
    const std::string id   = modelId();
    const auto        list = trainable();
    for (std::size_t i = 0; i < list.size(); ++i)
        if (list[i].first == id) return static_cast<int>(i);
    return -1;
}

QString TrainPage::modelName() const {
    const std::string id = modelId();
    for (const auto& [model, name] : trainable())
        if (model == id) return QString::fromStdString(name);
    return {};
}

std::string TrainPage::checkpointFile() const {
    const std::string id = modelId();
    if (id.empty()) return {};
    const AppConfig& config = session_.settings.get();
    if (const auto named = config.trainCheckpoints.find(id); named != config.trainCheckpoints.end()) return named->second;
    if (const models::Entry* entry = session_.models.find(id))
        if (const auto source = import_plan::readFingerprint(entry->path)) return source->path;
    return {};
}

QString TrainPage::checkpoint() const {
    if (modelId().empty()) return QStringLiteral("Import an SDXL model first.");
    const std::string file = checkpointFile();
    return file.empty() ? QStringLiteral("Its original file is not known: choose it.")
                        : QStringLiteral("From ") + QString::fromStdString(file);
}

fs::path TrainPage::loraDir() const { return platform::appPath(session_.settings.get().loraBaseDir); }

bool TrainPage::chooseCheckpoint() {
    if (running() || modelId().empty()) return false;
    choosing_ = true;
    emit choosingChanged();
    return true;
}

QUrl TrainPage::chooserStart() const {
    const std::string file = checkpointFile();
    const std::string near = !file.empty() ? fs::path(file).parent_path().string() : session_.settings.get().importDir;
    return QUrl::fromLocalFile(QString::fromStdString(platform::dialogStartFolder(near, platform::executableDir())));
}

void TrainPage::chosenCheckpoint(const QUrl& file) {
    choosing_ = false;
    emit choosingChanged();
    const std::string id = modelId();
    if (file.isEmpty() || id.empty() || running()) return;
    const std::string path = QDir::toNativeSeparators(file.toLocalFile()).toStdString();
    session_.settings.change([&](AppConfig& c) { c.trainCheckpoints[id] = path; });
    Logger::info("Train: the original file of " + id + " is " + path);
    emit formChanged();
    requestChecks();
}

QString TrainPage::whyNotFields() const {
    if (!dataset_.isOpen()) return dataset_.whyNotOpen();
    return running() ? QStringLiteral("A training is running.") : QString();
}

// ── The card and the checks ──────────────────────────────────────────────────

bool TrainPage::jobOnCard() const { return jobs_.busy() || jobs_.waiting() > 0; }

bool TrainPage::giveBackCard() {
    if (jobOnCard()) {
        cardHeld_ = true;
        return false;
    }
    cardHeld_ = false;
    // After a failed inference call, freeing the sessions can throw from
    // inside ONNX Runtime, where nothing catches it (see main()).
    if (pipeline_.inferenceFailureSeen()) {
        Logger::info("The image model is not unloaded for the Train page: a GPU error was seen in this session");
        return true;
    }
    if (!pipeline_.noModelLoaded()) {
        pipeline_.withModelsReleased([] {});
        Logger::info("Image model unloaded for the Train page (loaded again by the next generation)");
    }
    return true;
}

void TrainPage::setShown(bool shown) {
    shown_ = shown;
    if (!shown) return;
    emit formChanged();
    refreshRuns();
    if (!running()) requestChecks();
}

void TrainPage::soon() {
    // What answers the fields of before is let go of.
    ++asked_;
    checked_.reset();
    checking_ = true;
    emit checksChanged();
    typed_.start();
}

void TrainPage::checkAgain() { requestChecks(); }

void TrainPage::requestChecks() {
    typed_.stop();
    if (!dataset_.isOpen() || running()) return;
    ++asked_;
    checked_.reset();
    checkError_.clear();
    checking_ = true;
    // The card is read with the app's model given back, or it would count as
    // in use; while a job holds it, it is read as it is.
    giveBackCard();
    emit checksChanged();
    if (!workerBusy_) launch();
}

void TrainPage::launch() {
    if (worker_.joinable()) worker_.join();   // the one before has answered
    train::SetupRequest setup;
    setup.dataset     = dataset_.folderPath();
    setup.settings    = train::settingsOf(form());
    setup.loraDir     = loraDir();
    setup.outputDir   = platform::appPath(session_.settings.get().outputDir);
    setup.scriptsDir  = platform::executableDir() / "scripts";
    setup.venvBaseDir = platform::localDataDir();
    const std::string id = modelId();
    if (const models::Entry* entry = id.empty() ? nullptr : session_.models.find(id)) {
        setup.modelId   = entry->id;
        setup.modelArch = modelfamily::of(entry->type).id;
        setup.modelDir  = entry->path;
        const AppConfig& config = session_.settings.get();
        if (const auto named = config.trainCheckpoints.find(id); named != config.trainCheckpoints.end())
            setup.checkpoint = named->second;
    } else {
        setup.modelArch = "none";   // not SDXL: the checks say so
    }
    // The process's tokenizer lives as long as the process: the thread may keep it.
    if (const ClipTokenizer* tok = session_.tokenizer())
        setup.countTokens = [tok](const std::string& text) { return prompt_tokens::count(*tok, text); };
    const int asked = asked_;
    workerBusy_     = true;
    // Off the window's thread: every image is read, the environment's Python is started.
    worker_ = std::thread([this, asked, setup] {
        std::optional<Checked> checked;
        std::string            error;
        const auto             began = std::chrono::steady_clock::now();
        try {
            Checked c;
            c.setup  = setup;
            c.input  = train::gatherCheckInput(setup);
            c.report = train::checkTraining(c.input);
            checked  = std::move(c);
        } catch (const std::exception& ex) {
            error = ex.what();
        }
        const auto ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - began).count();
        Logger::info("Train: the checks read in " + std::to_string(ms) + " ms");
        QMetaObject::invokeMethod(
            this, [this, asked, checked = std::move(checked), error]() mutable { took(asked, std::move(checked), error); },
            Qt::QueuedConnection);
    });
}

void TrainPage::took(int asked, std::optional<Checked> checked, const std::string& error) {
    workerBusy_ = false;
    if (asked != asked_) {
        // The fields changed since: the checks again, on what they hold now.
        if (checking_ && !typed_.isActive()) launch();
        return;
    }
    checking_ = false;
    checked_  = std::move(checked);
    if (!error.empty()) {
        checkError_ = "The checks could not be made: " + error;
        Logger::error("Train: " + checkError_);
    } else if (checked_) {
        const train::CheckReport& r = checked_->report;
        Logger::info("Train: checks of " + checked_->setup.settings.name + ": " + std::to_string(r.blockers.size())
                     + " blocking, " + std::to_string(r.warnings.size()) + " said, " + std::to_string(r.images.size())
                     + " images");
    }
    emit checksChanged();
}

QVariantList TrainPage::checks() const {
    QVariantList rows;
    if (!checkError_.empty()) {
        const train::CheckRow row = train::rowOf(train::CheckMark::Blocker, checkError_);
        rows.push_back(QVariantMap{{"mark", markWord(row.mark)},
                                   {"line", QString::fromStdString(row.line)},
                                   {"detail", QString::fromStdString(row.detail)}});
        return rows;
    }
    if (!checked_) return rows;
    for (const train::CheckRow& row : train::checkRows(checked_->input, checked_->report, cardHeld_ && !running()))
        rows.push_back(QVariantMap{{"mark", markWord(row.mark)},
                                   {"line", QString::fromStdString(row.line)},
                                   {"detail", QString::fromStdString(row.detail)}});
    return rows;
}

QString TrainPage::lengthNote() const {
    return checked_ ? QString::fromStdString(train::lengthNote(checked_->report)) : QString();
}

QString TrainPage::cardLine() const {
    return cardHeld_ && !running() ? QString::fromLatin1(train::kCardHeld) : QString();
}

QString TrainPage::replaces() const {
    if (!checked_ || !checked_->report.replaces()) return {};
    for (const train::Message& m : checked_->report.warnings)
        if (m.finding == train::Finding::LoraExists) return QString::fromStdString(m.text);
    return {};
}

// ── The run ──────────────────────────────────────────────────────────────────

QString TrainPage::whyNotStart() const {
    if (!dataset_.isOpen()) return dataset_.whyNotOpen();
    train::StartFacts facts;
    facts.training  = running();
    facts.otherTask = otherTask_ ? otherTask_().toStdString() : std::string();
    facts.jobOnCard = jobOnCard();
    facts.model     = !modelId().empty();
    facts.length    = form().length;
    facts.checking  = checking_;
    facts.report    = checked_ ? &checked_->report : nullptr;
    if (!checkError_.empty() && !facts.training && facts.otherTask.empty() && !facts.jobOnCard)
        return QString::fromStdString(checkError_);
    return QString::fromStdString(train::whyNotStart(facts));
}

bool TrainPage::start() {
    if (!whyNotStart().isEmpty() || !checked_) return false;
    if (!giveBackCard()) {
        emit checksChanged();
        return false;
    }
    const train::TrainRequest request = train::trainRequestOf(checked_->setup, checked_->input, checked_->report);
    if (!trainer_.start(request)) return false;
    runName_    = request.settings.name;
    runFolder_  = train::epochsFolder(request.loraDir, runName_).string();
    runPlanned_ = checked_->report.files;
    stopping_   = false;
    runLine_.clear();
    runShare_ = -1.0;
    runFiles_.clear();
    runClock_.start();
    stepClock_.invalidate();
    Logger::info("Train: training started: " + runName_ + ", " + std::to_string(request.images.size()) + " images, "
                 + std::to_string(checked_->report.steps) + " steps, model " + request.modelId);
    timer_.start();
    sync();
    // The name is taken now: the checks say so after the run.
    checked_.reset();
    emit checksChanged();
    return true;
}

bool TrainPage::stop() {
    if (!running()) return false;
    Logger::info("Train: stop asked");
    stopping_ = true;
    emit runChanged();
    trainer_.cancel();
    return true;
}

QString TrainPage::whyNotStop() const {
    return running() ? QString() : QStringLiteral("No training is running.");
}

std::string TrainPage::cardHolder() const { return running() ? train::kCardTrained : std::string(); }

void TrainPage::sync() {
    const LoraTrainer::State state = trainer_.state();
    const int step  = trainer_.step();
    const int total = trainer_.total();
    if (step > 0 && !stepClock_.isValid()) stepClock_.start();
    const std::string time = state == LoraTrainer::State::Training
        ? train::runTimeText(static_cast<double>(runClock_.elapsed()) / 1000.0,
                             stepClock_.isValid() ? static_cast<double>(stepClock_.elapsed()) / 1000.0 : 0.0,
                             // The first step was already made when its clock started.
                             std::max(0, step - 1), std::max(0, total - 1))
        : std::string();
    runLine_  = QString::fromStdString(train::runLine(phaseOf(state), step, total, time));
    runShare_ = train::runShare(phaseOf(state), step, total);
    const std::size_t files = trainer_.savedFiles().size();
    runFiles_ = QString::number(files)
              + (runPlanned_ > 0 ? QStringLiteral(" of %1").arg(runPlanned_) : QString())
              + (files == 1 && runPlanned_ == 0 ? QStringLiteral(" file written") : QStringLiteral(" files written"));
    if (trainer_.isRunning()) {
        task_(QStringLiteral("Training ") + QString::fromStdString(runName_),
              stopping_ ? QStringLiteral("Stopping...") : runLine_, QStringLiteral("train.stop"));
        emit runChanged();
        return;
    }
    ended();
}

void TrainPage::ended() {
    timer_.stop();
    task_({}, {}, {});
    using S = LoraTrainer::State;
    const S    state = trainer_.state();
    const int  files = static_cast<int>(trainer_.savedFiles().size());
    const train::RunEnd end = state == S::Done ? train::RunEnd::Done
                            : state == S::Cancelled ? train::RunEnd::Stopped : train::RunEnd::Failed;
    const train::EndWords words = train::endWords(end, runName_, runFolder_, files, trainer_.status());
    Logger::info("Train: training ended (" + std::string(end == train::RunEnd::Done ? "done" : end == train::RunEnd::Stopped ? "stopped" : "failed")
                 + "): " + trainer_.status());
    if (end == train::RunEnd::Failed) Logger::error("Train: the script's whole output: " + trainer_.logFile().string());
    raise_(end == train::RunEnd::Failed ? notice::Kind::Error : notice::Kind::Done, words.title, words.text);
    stopping_ = false;
    emit runChanged();
    // The name is taken now: the fields that named it propose the next free one.
    for (auto& [folder, f] : forms_) {
        const std::string base = train::datasetName(folder);
        if (!train::validDatasetName(base)) continue;
        f.name = train::nameAfterRun(f, runName_, train::freeName(loraDir(), base));
    }
    emit formChanged();
    // The LoRA list has it (or its files went), the card is free.
    if (lorasChanged_) lorasChanged_();
    refreshRuns();
    if (shown_) requestChecks();
    if (end == train::RunEnd::Done) emit trained(QString::fromStdString(runName_));
}

// ── The earlier trainings ────────────────────────────────────────────────────

void TrainPage::refreshRuns() {
    if (!dataset_.isOpen()) {
        runs_.clear();
        runsOfDataset_ = 0;
        emit runsChanged();
        return;
    }
    const auto began = std::chrono::steady_clock::now();
    train::RunGroups groups = train::groupRuns(train::listRuns(loraDir()), dataset_.folderPath());
    runsOfDataset_ = groups.ofDataset.size();
    runs_          = std::move(groups.ofDataset);
    for (train::RunEntry& run : groups.unknown) runs_.push_back(std::move(run));
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - began).count();
    if (ms >= 100) Logger::info("Train: the trainings of the LoRA folder read in " + std::to_string(ms) + " ms");
    emit runsChanged();
}

QVariantList TrainPage::runs() const {
    QVariantList list;
    for (std::size_t i = 0; i < runs_.size(); ++i) {
        const train::RunEntry& run = runs_[i];
        list.push_back(QVariantMap{{"name", QString::fromStdString(run.name)},
                                   {"facts", QString::fromStdString(train::runFactsLine(run))},
                                   {"state", QString::fromStdString(train::runStateLine(run) + ", "
                                                                    + train::sizeText(run.bytes))},
                                   {"canFiles", train::canRemoveFiles(run)},
                                   {"deleteAsk", QString::fromStdString(train::deleteAsk(run))},
                                   {"filesAsk", QString::fromStdString(train::removeFilesAsk(run))},
                                   {"other", i >= runsOfDataset_},
                                   {"canPick", run.files > 0}});
    }
    return list;
}

QString TrainPage::whyNotRemove() const {
    if (running()) return QStringLiteral("A training is running.");
    // A model kept loaded with that LoRA is given back first; nothing is
    // removed under a job.
    if (jobOnCard()) return QStringLiteral("A job is running: a training can be removed once it has ended.");
    return {};
}

bool TrainPage::remove(const QString& name, train::RunRemoval what) {
    if (!whyNotRemove().isEmpty()) return false;
    const std::string wanted = name.toStdString();
    const auto it = std::find_if(runs_.begin(), runs_.end(), [&wanted](const train::RunEntry& r) { return r.name == wanted; });
    if (it == runs_.end()) return false;
    if (what == train::RunRemoval::FilesOnly && !train::canRemoveFiles(*it)) return false;
    giveBackCard();
    const train::RemovedRun removed = train::removeRun(loraDir(), wanted, what);
    const std::string line = train::removedLine(wanted, what, removed);
    Logger::info("Train: " + line);
    raise_(removed.failed.empty() ? notice::Kind::Done : notice::Kind::Error,
           what == train::RunRemoval::Everything ? "Training deleted" : "Its files removed", line);
    if (lorasChanged_) lorasChanged_();
    refreshRuns();
    // The name may be free again, and the disk has more room.
    if (shown_) requestChecks();
    return true;
}

}  // namespace window
