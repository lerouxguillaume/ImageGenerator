#include "PickPage.hpp"

#include "DatasetImages.hpp"
#include "JobQueue.hpp"
#include "Session.hpp"
#include "TrainPage.hpp"
#include "../family/ModelFamily.hpp"
#include "../managers/Logger.hpp"
#include "../platform/ExecutablePath.hpp"
#include "../sd/core/SdNoise.hpp"
#include "../sd/ort/SdPipeline.hpp"
#include "../train/TrainRun.hpp"

#include <QUrl>
#include <QVariantMap>

#include <algorithm>
#include <utility>

namespace fs = std::filesystem;

namespace window {

namespace {

constexpr const char* kMake = "train.makesheet";
// How often the images of a sheet being made are looked for.
constexpr int kLookMs = 1000;

QString urlOf(const fs::path& file) {
    return QUrl::fromLocalFile(QString::fromStdU16String(file.u16string())).toString();
}

bool isFile(const fs::path& file) {
    std::error_code ec;
    return fs::is_regular_file(file, ec);
}

}  // namespace

PickPage::PickPage(Session& session, sd::Pipeline& pipeline, DatasetImages& dataset, TrainPage& training,
                   JobQueue& jobs, Raise raise, Basis basis, TryIt tryIt, LorasChanged lorasChanged, QObject* parent)
    : QObject(parent), session_(session), pipeline_(pipeline), dataset_(dataset), training_(training), jobs_(jobs),
      raise_(std::move(raise)), basis_(std::move(basis)), tryIt_(std::move(tryIt)),
      lorasChanged_(std::move(lorasChanged)) {
    look_.setInterval(kLookMs);
    connect(&look_, &QTimer::timeout, this, [this] {
        readCells();
        emit changed();
    });
    connect(&jobs_, &JobQueue::changed, this, [this] {
        if (sheetGoing() && making() && !look_.isActive()) look_.start();
        // Stopped from Activity too: its end is a stop, not a failure.
        if (making() && jobs_.stopping()) stopAsked_ = true;
        emit sheetChanged();
    });
    connect(&jobs_, &JobQueue::ended, this, [this](const QString& command, bool done) {
        if (command == QLatin1String(kMake)) sheetEnded(done);
    });
    connect(&jobs_, &JobQueue::dropped, this, [this](const QString& command) {
        if (command != QLatin1String(kMake)) return;
        Logger::info("Train: the sheet of " + sheetName_ + " removed from the line");
        sheetName_.clear();
        emit sheetChanged();
    });
    // The trainings of another dataset; one written, removed or put in the list.
    connect(&training_, &TrainPage::runsChanged, this, [this] {
        if (shown_) refresh();
        else emit changed();   // whether the step is offered
    });
    connect(&dataset_, &DatasetImages::leaving, this, [this] { asked_.clear(); }, Qt::QueuedConnection);
}

fs::path PickPage::loraDir() const { return platform::appPath(session_.settings.get().loraBaseDir); }

void PickPage::setShown(bool shown) {
    shown_ = shown;
    if (!shown) return;
    training_.refreshRuns();   // calls refresh() through runsChanged
    refresh();
}

void PickPage::refresh() {
    const std::vector<train::RunEntry>& runs = training_.runList();
    const std::size_t at = train::pickedRun(runs, asked_);
    const std::string before = name_;
    if (at == train::kNoRun) {
        name_.clear();
        facts_.clear();
        modelId_.clear();
        trigger_.clear();
        epochs_.clear();
    } else {
        const train::RunEntry& run = runs[at];
        name_    = run.name;
        facts_   = QString::fromStdString(train::runFactsLine(run));
        modelId_ = run.record.modelId;
        epochs_  = train::epochFiles(loraDir(), name_);
        // The word the run's last file carries, else its record's.
        trigger_.clear();
        if (!epochs_.empty()) trigger_ = train::triggerWordOf(epochs_.back().file);
        if (trigger_.find_first_not_of(" \t") == std::string::npos) trigger_ = run.record.trigger;
    }
    if (name_ != before) picked_ = -1;
    there_ = !name_.empty() && isFile(train::loraFile(loraDir(), name_));
    kept_  = there_ ? train::keptEpoch(loraDir(), name_, epochs_) : train::kNoEpoch;

    // The prompt proposed, unless one of the user's own was written for this
    // training: another training has its own (its trigger word in it).
    const QString proposed = QString::fromStdString(train::proposedSheetPrompt(trigger_));
    if (name_ != promptFor_ || prompt_.isEmpty() || prompt_ == proposed_) prompt_ = proposed;
    if (name_ != promptFor_ || seed_.isEmpty()) seed_ = QString::number(train::kSheetSeed);
    proposed_  = proposed;
    promptFor_ = name_;
    if (endName_ != name_) endLine_.clear();
    readCells();
    readBasis();
    emit changed();
    emit sheetChanged();
}

void PickPage::readCells() {
    sources_.assign(epochs_.size(), QString());
    const bool going = making() && sheetName_ == name_;
    std::string settings;
    // While it is made, only the images before the one being written: that
    // one's file can be there and not whole (QA pass 44, "Cannot open").
    const std::size_t whole = going ? static_cast<std::size_t>(std::max(jobs_.imageNow() - 1, 0)) : epochs_.size();
    for (std::size_t i = 0; i < epochs_.size(); ++i) {
        if (i >= whole) continue;
        // While its sheet is made, the images of this run as they come; else
        // those in place.
        const fs::path image = going ? train::sheetMakingImageFile(loraDir(), name_, epochs_[i])
                                     : train::sheetImageFile(loraDir(), name_, epochs_[i]);
        if (!isFile(image)) continue;
        sources_[i] = urlOf(image);
        if (settings.empty() && !going) settings = train::madeSettingsLine(image);
    }
    madeLine_ = QString::fromStdString(train::madeLine(settings));
}

void PickPage::basisChanged() {
    if (!shown_) return;
    readBasis();
    emit changed();
}

void PickPage::readBasis() {
    willLine_.clear();
    if (name_.empty() || !modelThere() || !basis_) return;
    const train::SheetBasis basis = basis_(modelId_);
    willLine_ = QString::fromStdString(train::willLine(train::sheetParams(basis, train::kSheetSeed), basis.sameModel));
}

bool PickPage::modelThere() const {
    for (const models::Entry& e : session_.models.list())
        if (e.id == modelId_ && modelfamily::of(e.type).trainable) return true;
    return false;
}

QStringList PickPage::runNames() const {
    QStringList out;
    for (const train::RunEntry& run : training_.runList())
        if (run.files > 0) out.push_back(QString::fromStdString(run.name));
    return out;
}

QString PickPage::runAt(int row) const {
    const QStringList names = runNames();
    return row >= 0 && row < names.size() ? names[row] : QString();
}

QString PickPage::sourceAt(int index) const {
    return index >= 0 && static_cast<std::size_t>(index) < sources_.size() ? sources_[static_cast<std::size_t>(index)]
                                                                          : QString();
}

QString PickPage::labelAt(int index) const {
    return index >= 0 && static_cast<std::size_t>(index) < epochs_.size()
               ? QString::fromStdString(train::epochLabel(epochs_[static_cast<std::size_t>(index)]))
               : QString();
}

bool PickPage::choose(const QString& name) {
    const std::string wanted = name.toStdString();
    const auto& runs = training_.runList();
    if (std::none_of(runs.begin(), runs.end(),
                     [&wanted](const train::RunEntry& r) { return r.name == wanted && r.files > 0; }))
        return false;
    asked_ = wanted;
    refresh();
    dataset_.setStep(DatasetImages::Pick);
    return true;
}

void PickPage::setPrompt(const QString& text) {
    if (text == prompt_) return;
    prompt_ = text;
    emit changed();
}

void PickPage::setSeed(const QString& text) {
    if (text == seed_) return;
    seed_ = text;
    emit changed();
}

QVariantList PickPage::cells() const {
    QVariantList list;
    for (std::size_t i = 0; i < epochs_.size(); ++i)
        list.push_back(QVariantMap{{"label", QString::fromStdString(train::epochLabel(epochs_[i]))},
                                   {"source", i < sources_.size() ? sources_[i] : QString()},
                                   {"inUse", i == kept_}});
    return list;
}

QString PickPage::keptLine() const {
    return name_.empty() ? QString() : QString::fromStdString(train::keptLine(name_, there_, kept_, epochs_));
}

QString PickPage::useAsk() const {
    if (picked_ < 0 || static_cast<std::size_t>(picked_) >= epochs_.size()) return {};
    return QString::fromStdString(train::useAsk(name_, there_, kept_, epochs_[static_cast<std::size_t>(picked_)]));
}

// ── The sheet ────────────────────────────────────────────────────────────────

bool PickPage::sheetGoing() const { return !sheetName_.empty(); }

bool PickPage::making() const {
    return sheetGoing() && jobs_.busy() && jobs_.command() == kMake;
}

bool PickPage::sheetWaits() const { return sheetGoing() && !making(); }

QString PickPage::sheetLine() const {
    if (!making()) return sheetWaits() ? QStringLiteral("Waiting for the job before it") : QString();
    const QString left = jobs_.timeLeft();
    return jobs_.stage() + (left.isEmpty() ? QString() : QStringLiteral(" · ") + left + QStringLiteral(" left"));
}

double PickPage::sheetShare() const { return making() ? jobs_.progress() : -1.0; }

QString PickPage::whyNotMake() const {
    train::SheetFacts facts;
    facts.cardHeld   = jobs_.cardHeld().toStdString();
    facts.files      = epochs_.size();
    facts.modelThere = modelThere();
    facts.modelId    = modelId_;
    facts.sheetGoing = sheetGoing();
    facts.prompt     = prompt_.toStdString();
    if (name_.empty()) return QStringLiteral("No training of this dataset has files yet.");
    return QString::fromStdString(train::whyNotSheet(facts));
}

bool PickPage::make() {
    // The files as they are now: a training may have written more since.
    refresh();
    if (!whyNotMake().isEmpty()) return false;
    const models::Entry* entry = nullptr;
    for (const models::Entry& e : session_.models.list())
        if (e.id == modelId_) entry = &e;
    if (!entry) return false;

    train::SheetAsk ask;
    ask.model.id           = entry->id;
    ask.model.name         = entry->displayName;
    ask.model.onnxPath     = entry->path;
    ask.model.capabilities = entry->capabilities;
    ask.basis  = basis_ ? basis_(modelId_) : train::SheetBasis{};
    ask.prompt = prompt_.toStdString();
    // No seed in the field: one drawn here, the same for every image, put in
    // the field: the same sheet can be made again.
    const train::SheetSeed seed = train::sheetSeed(seed_.toStdString(), sd::randomSeed());
    ask.seed = seed.value;
    if (seed.drawn) seed_ = QString::number(seed.value);

    train::EpochSheetJob job;
    job.name       = name_;
    job.request    = train::sheetRequest(loraDir(), name_, epochs_);
    job.outputPath = job.request.sheet.string();
    for (const train::SheetItem& item : job.request.items) job.images.push_back(train::sheetJob(ask, item));
    const std::string settings = job.images.empty() ? std::string() : train::sheetSettingsLine(job.images.front().params);
    sheetRequest_ = job.request;
    sheetCount_   = job.images.size();
    const std::string note = std::to_string(sheetCount_) + " images · seed " + std::to_string(ask.seed);
    Logger::info("Train: sheet of " + name_ + " asked: model " + modelId_ + ", " + settings + ", seed "
                 + std::to_string(ask.seed) + ", prompt: " + ask.prompt);
    if (!jobs_.epochSheet(kMake, std::move(job), note)) return false;
    sheetName_ = name_;
    stopAsked_ = false;
    endLine_.clear();
    readCells();
    if (making()) look_.start();
    emit changed();
    emit sheetChanged();
    return true;
}

QString PickPage::whyNotStop() const {
    return sheetGoing() ? QString() : QStringLiteral("No sheet is being made.");
}

bool PickPage::stopSheet() {
    if (!sheetGoing()) return false;
    if (making()) {
        stopAsked_ = true;
        jobs_.cancel();
        emit sheetChanged();
        return true;
    }
    for (const jobs::Waiting& waiting : jobs_.line().entries())
        if (waiting.command == kMake) return jobs_.removeWaiting(waiting.id);
    return false;
}

void PickPage::sheetEnded(bool done) {
    look_.stop();
    const std::string name = std::exchange(sheetName_, std::string());
    std::size_t made = 0;
    for (const train::SheetItem& item : sheetRequest_.items)
        if (isFile(item.image)) ++made;
    const train::SheetEndKind kind = done ? train::SheetEndKind::Done
                                   : stopAsked_ ? train::SheetEndKind::Stopped : train::SheetEndKind::Failed;
    // An end before the last image leaves a whole sheet before as it was.
    const bool kept = !done && train::sheetIsWhole(sheetRequest_);
    endLine_ = QString::fromStdString(train::sheetEndLine(kind, kept, made, sheetCount_, sheetRequest_.sheet));
    endName_ = name;
    stopAsked_ = false;
    Logger::info("Train: sheet of " + name + " ended: " + endLine_.toStdString());
    // On another screen, its end is told (a failure is the job's own notice).
    if (done && !shown_)
        raise_(notice::Kind::Done, "Sheet made", "The sheet of " + name + "'s files is made.",
               notice::Action{"train.pick", "Open"});
    if (done) asked_ = name;
    if (shown_) refresh();
    emit sheetChanged();
}

void PickPage::trained(const QString& name) {
    if (!sheetAfter()) return;
    asked_ = name.toStdString();
    refresh();
    if (name_ != asked_) return;
    if (const QString why = whyNotMake(); !why.isEmpty()) {
        Logger::info("Train: the sheet of " + name_ + " after its training is not made: " + why.toStdString());
        raise_(notice::Kind::Error, "Sheet not made", why.toStdString(), notice::Action{"train.pick", "Open"});
        return;
    }
    make();
}

bool PickPage::sheetAfter() const { return session_.settings.get().trainSheetAfter; }

bool PickPage::setSheetAfter(const QString& on) {
    const bool value = on == QLatin1String("on");
    if (on != QLatin1String("on") && on != QLatin1String("off")) return false;
    if (value != sheetAfter())
        session_.settings.change([value](AppConfig& config) { config.trainSheetAfter = value; });
    emit changed();
    return true;
}

// ── The file the LoRA list has ───────────────────────────────────────────────

bool PickPage::pick(const QString& index) {
    bool      ok = false;
    const int at = index.toInt(&ok);
    if (!ok || at < -1 || at >= static_cast<int>(epochs_.size())) return false;
    picked_ = at;
    emit changed();
    return true;
}

QString PickPage::whyNotUse() const {
    if (name_.empty()) return QStringLiteral("No training of this dataset has files yet.");
    train::UseFacts facts;
    facts.picked    = picked_;
    facts.kept      = kept_;
    facts.training  = training_.running();
    facts.jobOnCard = jobs_.busy() || jobs_.waiting() > 0;
    return QString::fromStdString(train::whyNotUse(facts));
}

bool PickPage::giveBackCard() {
    // After a failed inference call, freeing the sessions can throw from
    // inside ONNX Runtime, where nothing catches it (see main()).
    if (pipeline_.inferenceFailureSeen()) return true;
    if (!pipeline_.noModelLoaded()) {
        pipeline_.withModelsReleased([] {});
        Logger::info("Image model unloaded before a LoRA file was replaced (loaded again by the next generation)");
    }
    return true;
}

bool PickPage::use() {
    if (!whyNotUse().isEmpty()) return false;
    const train::EpochFile picked = epochs_[static_cast<std::size_t>(picked_)];
    std::optional<Undo> undo;
    if (kept_ != train::kNoEpoch) undo = Undo{name_, epochs_[kept_]};
    giveBackCard();
    if (const std::string error = train::keepEpoch(loraDir(), name_, picked); !error.empty()) {
        Logger::error("Train: keeping file " + train::epochLabel(picked) + " of " + name_ + " failed: " + error);
        raise_(notice::Kind::Error, "Not put in the LoRA list",
               "The file could not be put in the LoRA folder: " + error, {});
        return false;
    }
    Logger::info("Train: file " + train::epochLabel(picked) + " of " + name_ + " is now the LoRA of the list ("
                 + picked.file.string() + ")");
    undo_ = undo;
    raise_(notice::Kind::Done, "In the LoRA list", train::usedLine(name_, picked),
           undo ? notice::Action{"train.undouse", "Undo"} : notice::Action{});
    if (lorasChanged_) lorasChanged_();
    training_.refreshRuns();
    refresh();
    return true;
}

QString PickPage::whyNotUndo() const {
    if (!undo_) return QStringLiteral("Nothing to put back.");
    if (training_.running()) return QStringLiteral("A training is running.");
    if (jobs_.busy() || jobs_.waiting() > 0)
        return QStringLiteral("A job is running: the file can be put back once it has ended.");
    return {};
}

bool PickPage::undoUse() {
    if (!whyNotUndo().isEmpty() || !undo_) return false;
    const Undo undo = std::move(*undo_);
    undo_.reset();
    if (!isFile(undo.before.file)) {
        raise_(notice::Kind::Error, "Not put back", "The file it had is gone: " + undo.before.file.string(), {});
        return false;
    }
    giveBackCard();
    if (const std::string error = train::keepEpoch(loraDir(), undo.name, undo.before); !error.empty()) {
        Logger::error("Train: putting back file " + train::epochLabel(undo.before) + " of " + undo.name
                      + " failed: " + error);
        raise_(notice::Kind::Error, "Not put back", "The file could not be put in the LoRA folder: " + error, {});
        return false;
    }
    Logger::info("Train: file " + train::epochLabel(undo.before) + " of " + undo.name + " put back in the LoRA list");
    raise_(notice::Kind::Done, "In the LoRA list", train::undoneLine(undo.name, undo.before), {});
    if (lorasChanged_) lorasChanged_();
    training_.refreshRuns();
    if (shown_) refresh();
    return true;
}

QString PickPage::whyNotTry() const {
    if (name_.empty()) return QStringLiteral("No training of this dataset has files yet.");
    return QString::fromStdString(train::whyNotTry(there_, modelThere()));
}

bool PickPage::tryIt() {
    if (!whyNotTry().isEmpty() || !tryIt_) return false;
    const fs::path lora = train::loraFile(loraDir(), name_);
    std::string trigger = train::triggerWordOf(lora);
    if (trigger.find_first_not_of(" \t") == std::string::npos) trigger = trigger_;
    Logger::info("Train: Try it in Create: " + lora.string() + ", model " + modelId_);
    tryIt_(modelId_, lora.string(), trigger);
    return true;
}

}  // namespace window
