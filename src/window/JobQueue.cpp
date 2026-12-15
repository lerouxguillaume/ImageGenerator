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

#include <chrono>
#include <filesystem>
#include <utility>

namespace window {
namespace {

// The words of a stage, as the window of before said them.
QString stageWords(GenerationStage stage, int step, int steps) {
    const auto counted = [&](const char* what) {
        return QString("%1 %2 / %3").arg(what).arg(step).arg(steps);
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

bool countsSteps(GenerationStage stage) {
    return stage == GenerationStage::Denoising || stage == GenerationStage::HiresDenoising;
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
    const JobStatus& status = runner_.status();
    return stageWords(status.stage.load(), status.step.load(), steps_);
}

double JobQueue::progress() const {
    const JobStatus& status = runner_.status();
    if (!busy() || steps_ <= 0 || !countsSteps(status.stage.load())) return -1.0;
    return static_cast<double>(status.step.load()) / steps_;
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
    screen.loras      = create_.loras();
    screen.seedLocked = seed_.has_value();
    screen.seedText   = seed_ ? std::to_string(*seed_) : std::string();
    screen.freshSeed  = sd::randomSeed();

    jobbuilder::Built built = jobbuilder::build(jobbuilder::requestOf(screen, config, {}));
    for (const std::string& change : built.changed) Logger::info("Generation: " + change);
    Logger::info("Generation from the window: model " + model->id + ", seed " + std::to_string(built.seed.value)
                 + ", " + std::to_string(run.size.w) + "x" + std::to_string(run.size.h) + ", "
                 + std::to_string(built.job.params.numSteps) + " steps, guidance "
                 + slider::Value::textOf(static_cast<double>(built.job.params.guidanceScale)));
    for (const LoraEntry& lora : built.job.params.loras)
        Logger::info("Generation: with " + std::filesystem::path(lora.path).filename().string() + " at "
                     + lora_catalog::Picks::textOf(lora.scale));

    outputPath_ = built.job.outputPath;
    steps_      = built.job.params.numSteps;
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
    const std::optional<JobOutcome> outcome = runner_.collect();
    if (outcome) {
        if (outcome->kind == JobOutcome::Kind::Done) show_(outputPath_);
        if (outcome->shown())
            raise_(outcome->kind == JobOutcome::Kind::Done ? notice::Kind::Done : notice::Kind::Error,
                   outcome->title, outcome->message);
    }
    emit changed();
    if (outcome) emit ended(outcome->kind == JobOutcome::Kind::Done);
}

}  // namespace window
