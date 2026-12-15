#include "JobQueue.hpp"

#include "Session.hpp"
#include "../create/RunChoices.hpp"
#include "../gallery/OutputGallery.hpp"
#include "../job/ScreenRequest.hpp"
#include "../lora/LoraPicks.hpp"
#include "../managers/Logger.hpp"
#include "../platform/ExecutablePath.hpp"
#include "../sd/core/SdNoise.hpp"

#include <QMetaObject>

#include <algorithm>
#include <chrono>
#include <filesystem>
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

JobQueue::JobQueue(Session& session, Create create, Raise raise, std::function<void(const std::string&)> show,
                   std::optional<std::int64_t> seed, QObject* parent)
    : QObject(parent), session_(session), create_(std::move(create)), raise_(std::move(raise)), show_(std::move(show)), seed_(seed), service_(session.pipeline) {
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

bool JobQueue::generate() {
    const models::Entry* model = session_.models.current();
    if (busy() || !model) return false;
    const AppConfig& config = session_.settings.get();

    // The output folder is made when missing; one that cannot be used stops
    // the run here, with its reason for the user.
    if (const std::string problem = gallery::outputDirProblem(config.outputDir, platform::executableDir());
        !problem.empty()) {
        Logger::error("Generation aborted: output directory not usable: " + config.outputDir);
        raise_(notice::Kind::Error, JobOutcome::kFailedTitle, problem);
        return false;
    }
    const auto ticks = std::chrono::system_clock::now().time_since_epoch().count();
    const std::filesystem::path out =
        std::filesystem::path(gallery::absoluteOutputDir(config.outputDir, platform::executableDir()))
        / gallery::outputFileName(static_cast<std::int64_t>(ticks));

    // What the screen holds: the model, the prompt as typed, the size, the
    // steps and the guidance, the LoRAs in use. The rules from there to the job are requestOf's
    // and build()'s.
    jobbuilder::Screen screen;
    screen.model       = *model;
    screen.outputPath  = out.string();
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
    screen.seedLocked = seed_.has_value();
    screen.seedText   = seed_ ? std::to_string(*seed_) : std::string();
    screen.freshSeed  = sd::randomSeed();

    jobbuilder::Built built = jobbuilder::build(jobbuilder::requestOf(screen, config, {}));
    for (const std::string& change : built.changed) Logger::info("Generation: " + change);
    Logger::info("Generation from the window: model " + model->id + ", seed " + std::to_string(built.seed.value)
                 + ", " + std::to_string(run.size.w) + "x" + std::to_string(run.size.h) + ", "
                 + std::to_string(run.images) + (run.images > 1 ? " images, " : " image, ")
                 + (run.sheet ? "their sheet, " : "")
                 + std::to_string(built.job.params.numSteps) + " steps, guidance "
                 + slider::Value::textOf(static_cast<double>(built.job.params.guidanceScale)));
    for (const LoraEntry& lora : built.job.params.loras)
        Logger::info("Generation: with " + std::filesystem::path(lora.path).filename().string() + " at "
                     + lora_catalog::Picks::textOf(lora.scale));

    outputPath_ = built.job.outputPath;
    run_        = run;
    progress_.begin(built.job.params.numImages, built.job.params.numSteps);
    frame_      = QImage();
    runner_.post({GenerationStage::Idle, 1, built.job.params.numImages,
                  [job = std::move(built.job), service = &service_](std::stop_token stop, GenerationProgress progress) {
                      return service->run(job, progress, std::move(stop));
                  }});
    emit changed();
    return true;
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
    if (preview::Frame frame; status.preview.take(frame, frameSeen_) && !frame.empty())
        frame_ = QImage(frame.rgba.data(), frame.w, frame.h, qsizetype{4} * frame.w, QImage::Format_RGBA8888).copy();

    const std::optional<JobOutcome> outcome = runner_.collect();
    if (outcome) {
        // A run cancelled or failed part-way leaves the images it wrote.
        if (const std::string file = create::shownAfter(outputPath_, run_); !file.empty()) show_(file);
        if (outcome->shown())
            raise_(outcome->kind == JobOutcome::Kind::Done ? notice::Kind::Done : notice::Kind::Error,
                   outcome->title, outcome->message);
    }
    emit changed();
    if (outcome) emit ended(outcome->kind == JobOutcome::Kind::Done);
}

}  // namespace window
