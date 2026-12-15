#include "JobQueue.hpp"

#include "Session.hpp"
#include "../create/RunChoices.hpp"
#include "../gallery/OutputGallery.hpp"
#include "../job/ScreenRequest.hpp"
#include "../job/VaryJobBuilder.hpp"
#include "../lora/LoraPicks.hpp"
#include "../managers/Logger.hpp"
#include "../platform/ExecutablePath.hpp"
#include "../sd/core/SdNoise.hpp"

#include <QMetaObject>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <system_error>
#include <utility>

namespace window {
namespace {

// The words of a stage, as the window of before said them.
QString stageWords(GenerationStage stage, int step, int steps) {
    const auto counted = [&](const char* what) {
        return QString("%1 %2 of %3").arg(what).arg(step).arg(steps);
    };
    switch (stage) {
        case GenerationStage::DetectingPose:   return "Detecting pose...";
        case GenerationStage::EstimatingDepth: return "Estimating depth...";
        case GenerationStage::DetectingFaces:  return "Looking for faces...";
        case GenerationStage::LoadingModel:    return "Loading model...";
        case GenerationStage::EncodingText:    return "Encoding prompt...";
        case GenerationStage::EncodingImage:   return "Encoding image...";
        case GenerationStage::Denoising:       return counted("Step");
        case GenerationStage::HiresUpscaling:  return "Hi-res upscale...";
        case GenerationStage::HiresDenoising:  return counted("Hi-res refine, step");
        case GenerationStage::DecodingImage:   return "Decoding image...";
        case GenerationStage::Upscaling:       return steps > 0 ? counted("Tile") : QString("Loading upscaler...");
        case GenerationStage::ComposingSheet:  return "Reading the images...";
        case GenerationStage::Recolouring:     return "Changing the colour...";
        case GenerationStage::Idle:
        case GenerationStage::Done:            break;
    }
    return "Starting...";
}

// What is done for one image of the run, and not once for all of them.
bool ofOneImage(GenerationStage stage) {
    return stage == GenerationStage::Denoising || stage == GenerationStage::HiresUpscaling
           || stage == GenerationStage::HiresDenoising || stage == GenerationStage::DecodingImage;
}

}  // namespace

JobQueue::JobQueue(Session& session, Create create, Raise raise, Made made,
                   std::optional<std::int64_t> seed, QObject* parent)
    : QObject(parent), session_(session), create_(std::move(create)), raise_(std::move(raise)), made_(std::move(made)), seed_(seed), service_(session.pipeline) {
    // Called on the worker's thread at each step and at the job's end: one
    // queued call at a time brings the window's thread to read.
    runner_.status().onChange([this] {
        if (!syncAsked_.exchange(true)) QMetaObject::invokeMethod(this, &JobQueue::sync, Qt::QueuedConnection);
    });
}

QString JobQueue::whyNot() const {
    if (!session_.models.current()) return "No model yet: import one first.";
    return {};
}

QString JobQueue::stage() const {
    if (!busy()) return {};
    if (stopping()) return "Stopping...";
    const GenerationStage stage = runner_.status().stage.load();
    // The step it is on: the worker counts those that are done.
    const int     step  = std::min(progress_.step() + 1, progress_.steps());
    QString       words = stageWords(stage, step, progress_.steps());
    if (progress_.images() == 1 || !ofOneImage(stage)) return words;
    return QStringLiteral("Image %1 of %2 · ").arg(progress_.image()).arg(progress_.images()) + words.left(1).toLower()
           + words.mid(1);
}

double JobQueue::progress() const {
    return busy() ? progress_.share() : -1.0;
}

QString JobQueue::timeLeft() const {
    if (!busy()) return {};
    const std::optional<double> seconds = progress_.secondsLeft();
    return seconds ? QString::fromStdString(jobs::shortDuration(*seconds)) : QString();
}

std::string JobQueue::newOutput() {
    // The output folder is made when missing; one that cannot be used stops
    // the run here, with its reason for the user.
    const std::string& folder = session_.settings.get().outputDir;
    if (const std::string problem = gallery::outputDirProblem(folder, platform::executableDir()); !problem.empty()) {
        Logger::error("Generation aborted: output directory not usable: " + folder);
        raise_(notice::Kind::Error, JobOutcome::kFailedTitle, problem);
        return {};
    }
    const auto ticks = std::chrono::system_clock::now().time_since_epoch().count();
    return (std::filesystem::path(gallery::absoluteOutputDir(folder, platform::executableDir()))
            / gallery::outputFileName(static_cast<std::int64_t>(ticks))).string();
}

bool JobQueue::generate(std::string_view command) {
    const models::Entry* model = session_.models.current();
    if (!model) return false;

    // What the screen holds: the model, the prompt as typed, the size, the
    // steps and the guidance, the LoRAs in use. The rules from there to the
    // job are requestOf's and build()'s.
    jobbuilder::Screen screen;
    screen.model       = *model;
    screen.outputPath  = newOutput();
    if (screen.outputPath.empty()) return false;
    screen.typedPrompt = create_.prompt();
    screen.tokenizer   = session_.tokenizer();
    const create::Run run = create_.run();
    screen.panel.numSteps      = run.steps;
    screen.panel.guidanceScale = run.guidance;
    screen.panel.width         = run.size.w;
    screen.panel.height        = run.size.h;
    screen.panel.numImages     = run.images;
    screen.panel.contactSheet  = run.sheet;
    screen.loras      = create_.loras();
    // The seed of the image whose composition is kept, before the harness's.
    const std::optional<std::int64_t> seed = run.seed ? run.seed : seed_;
    screen.seedLocked = seed.has_value();
    screen.seedText   = seed ? std::to_string(*seed) : std::string();
    screen.freshSeed  = sd::randomSeed();
    return ask(command, jobbuilder::requestOf(screen, session_.settings.get(), {}), run);
}

bool JobQueue::vary(std::string_view command, const std::string& image, const std::vector<std::string>& loras) {
    const std::string output = newOutput();
    if (output.empty()) return false;
    const auto record = gallery::readRecord(std::filesystem::path(image));
    const vary::FromRecord made = vary::requestFromRecord(record ? &*record : nullptr, session_.models.list(), loras,
                                                          sd::randomSeed(), output);
    if (!made.whyNot.empty()) {
        Logger::info("Vary refused: " + image + ": " + made.whyNot);
        raise_(notice::Kind::Error, "Not varied", made.whyNot);
        return false;
    }
    Logger::info("Vary: the settings of " + image);
    return ask(command, made.request, create::Run{});
}

bool JobQueue::ask(std::string_view command, const jobbuilder::Request& request, const create::Run& run) {
    jobbuilder::Built built = jobbuilder::build(request);
    const GenerationParams& params = built.job.params;
    for (const std::string& change : built.changed) Logger::info("Generation: " + change);
    Logger::info("Generation from the window: model " + request.modelId + ", seed " + std::to_string(built.seed.value)
                 + ", " + std::to_string(params.width) + "x" + std::to_string(params.height) + ", "
                 + std::to_string(params.numImages) + (params.numImages > 1 ? " images, " : " image, ")
                 + (params.contactSheet ? "their sheet, " : "") + std::to_string(params.numSteps)
                 + " steps, guidance " + slider::Value::textOf(static_cast<double>(params.guidanceScale)));
    for (const LoraEntry& lora : params.loras)
        Logger::info("Generation: with " + std::filesystem::path(lora.path).filename().string() + " at "
                     + lora_catalog::Picks::textOf(lora.scale));

    std::string note = jobs::waitingNote(request.modelName, params);
    const int   id   = line_.add({.command = std::string(command), .title = jobs::waitingTitle(request),
                                  .note = std::move(note), .job = std::move(built.job), .run = run});
    if (busy()) {
        Logger::info("Generation: request " + std::to_string(id) + " waits, " + std::to_string(waiting())
                     + " in the line");
        emit changed();
    } else {
        startNext(true);
    }
    return true;
}

void JobQueue::startNext(bool asked) {
    std::optional<jobs::Waiting> next = line_.next();
    if (!next) return;
    if (!asked)
        Logger::info("Generation: request " + std::to_string(next->id) + " starts, " + std::to_string(waiting())
                     + " still in the line");
    outputPath_ = next->job.outputPath;
    run_        = next->run;
    command_    = next->command;
    told_       = 0;
    const GenerationParams& params = next->job.params;
    progress_.begin(params.numImages, params.numSteps);
    // The frame itself stays: the page may still be reading the file of the
    // run before.
    frameIsOfRun_ = false;
    runner_.post({GenerationStage::Idle, 1, params.numImages,
                  [job = std::move(next->job), service = &service_](std::stop_token stop, GenerationProgress progress) {
                      return service->run(job, progress, std::move(stop));
                  }});
    made_.started(asked);
    emit changed();
}

void JobQueue::drop(const jobs::Waiting& request) {
    Logger::info("Generation: request " + std::to_string(request.id) + " removed from the line");
    emit dropped(QString::fromStdString(request.command));
}

bool JobQueue::removeWaiting(int id) {
    const std::optional<jobs::Waiting> removed = line_.remove(id);
    if (!removed) return false;
    emit changed();
    drop(*removed);
    return true;
}

void JobQueue::clearWaiting() {
    const std::vector<jobs::Waiting> removed = line_.clear();
    emit changed();
    for (const jobs::Waiting& request : removed) drop(request);
}

void JobQueue::tellWritten(int upTo) {
    for (; told_ < std::min(upTo, run_.images); ++told_) {
        const std::string file = gallery::batchImagePath(outputPath_, told_ + 1, run_.images);
        // One that was skipped has no file.
        std::error_code ec;
        if (std::filesystem::is_regular_file(std::filesystem::path(file), ec)) made_.wrote(file);
    }
}

void JobQueue::cancel() {
    if (!busy()) return;
    Logger::info("Generation: Cancel asked from the window");
    runner_.stop();
    emit changed();
}

void JobQueue::sync() {
    syncAsked_.store(false);
    JobStatus& status = runner_.status();
    progress_.report(status.image.load(), status.step.load(), status.stage.load(), jobs::RunProgress::Clock::now());
    // An empty frame says that an image starts or that the run is over: the
    // one before stays until there is another.
    if (preview::Frame frame; status.preview.take(frame, frameSeen_) && !frame.empty()) {
        frame_ = QImage(frame.rgba.data(), frame.w, frame.h, qsizetype{4} * frame.w, QImage::Format_RGBA8888).copy();
        frameIsOfRun_ = true;
    }

    if (busy()) tellWritten(progress_.image() - 1);

    const std::optional<JobOutcome> outcome = runner_.collect();
    if (outcome) {
        // A run cancelled or failed part-way leaves the images it wrote.
        tellWritten(run_.images);
        const std::string file = create::shownAfter(outputPath_, run_);
        // The sheet joins too; an image is there already.
        if (!file.empty()) made_.wrote(file);
        made_.over(file);
        if (outcome->shown())
            raise_(outcome->kind == JobOutcome::Kind::Done ? notice::Kind::Done : notice::Kind::Error,
                   outcome->title, outcome->message);
    }
    if (!outcome) {
        emit changed();
        return;
    }
    // Its command is told after the next has started: the window is not seen
    // idle between the two.
    const QString command = QString::fromStdString(command_);
    if (line_.empty()) emit changed();
    else startNext(false);
    emit ended(command, outcome->kind == JobOutcome::Kind::Done);
}

}  // namespace window
