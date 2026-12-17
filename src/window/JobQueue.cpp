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
#include "../sheet/SheetLayout.hpp"

#include <QMetaObject>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <system_error>
#include <utility>
#include <variant>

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
        case GenerationStage::HiresUpscaling:  return "Enlarging the image...";
        case GenerationStage::HiresDenoising:  return counted("Sharpening, step");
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

QString JobQueue::cardHeld() const {
    return holder_ ? QString::fromStdString(holder_()) : QString();
}

QString JobQueue::whyNot() const {
    if (const QString held = cardHeld(); !held.isEmpty()) return held;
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
    if (forms_ && stage == GenerationStage::Upscaling && progress_.steps() > 0)
        return QStringLiteral("Enlarging, tile %1 of %2").arg(step).arg(progress_.steps());
    if (progress_.images() == 1 || !ofOneImage(stage)) return words;
    // What a job that is no generation counts is the faces it redraws.
    return (generates_ || epochSheet_ ? QStringLiteral("Image %1 of %2 · ") : QStringLiteral("Face %1 of %2 · ")).arg(progress_.image()).arg(progress_.images()) + words.left(1).toLower()
           + words.mid(1);
}

double JobQueue::progress() const {
    return busy() ? progress_.share() : -1.0;
}

QString JobQueue::timeLeft() const {
    if (!busy()) return {};
    // The tiles of a sharpen are its first part only: their end is not its end.
    if (forms_ && runner_.status().stage.load() == GenerationStage::Upscaling) return {};
    const std::optional<double> seconds = progress_.secondsLeft();
    return seconds ? QString::fromStdString(jobs::shortDuration(*seconds)) : QString();
}

std::string JobQueue::newOutput(const std::string& failedTitle, std::string (*nameAt)(std::int64_t)) {
    // The output folder is made when missing; one that cannot be used stops
    // the run here, with its reason for the user.
    // The card is another's (a LoRA training): nothing is asked of it.
    if (const QString held = cardHeld(); !held.isEmpty()) {
        Logger::info(failedTitle + ": refused, " + held.toStdString());
        raise_(notice::Kind::Error, failedTitle, held.toStdString());
        return {};
    }
    const std::string& folder = session_.settings.get().outputDir;
    if (const std::string problem = gallery::outputDirProblem(folder, platform::executableDir()); !problem.empty()) {
        Logger::error(failedTitle + ": output directory not usable: " + folder);
        raise_(notice::Kind::Error, failedTitle, problem);
        return {};
    }
    const auto ticks = std::chrono::system_clock::now().time_since_epoch().count();
    return (std::filesystem::path(gallery::absoluteOutputDir(folder, platform::executableDir()))
            / nameAt(static_cast<std::int64_t>(ticks))).string();
}

bool JobQueue::generate(std::string_view command) {
    const models::Entry* model = session_.models.current();
    if (!model) return false;

    // What the screen holds: the model, the prompt as typed, the size, the
    // steps and the guidance, the LoRAs in use. The rules from there to the
    // job are requestOf's and build()'s.
    jobbuilder::Screen screen;
    screen.model       = *model;
    screen.outputPath  = newOutput(JobOutcome::kFailedTitle);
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
    if (run.sharpen) screen.panel.hires = sharpen::duringRun(run.size, model->type, create_.cardMb());
    // What an opened image gives that Create has no control for. Its pass may
    // have an upscaler of its own: the only one the request is offered.
    const create::Given& given = run.given;
    if (given.sampling) {
        screen.panel.sampler  = given.sampling->sampler;
        screen.panel.schedule = given.sampling->schedule;
    }
    screen.panel.negativeGuidanceScale = given.negativeGuidance;
    screen.panel.cfgRescale            = given.rescale;
    screen.regionBase                  = given.regionBase;
    std::vector<upscale::UpscalerInfo> upscalers;
    if (given.pass) {
        screen.panel.hires = *given.pass;
        if (given.pass->mode == UpscaleMode::Upscaler) upscalers.push_back(given.pass->upscaler);
    }
    for (const create::Given::Item& item : given.items())
        Logger::info("Generation: given by the opened image: " + item.text);
    screen.loras      = create_.loras();
    // The seed that is locked, before the harness's.
    const std::optional<std::int64_t> seed = run.seed ? run.seed : seed_;
    screen.seedLocked = seed.has_value();
    screen.seedText   = seed ? std::to_string(*seed) : std::string();
    screen.freshSeed  = sd::randomSeed();
    jobbuilder::startFrom(screen, create_.edit());
    screen.control = jobbuilder::guideOf(create_.guide());
    screen.regions = create_.regions();
    return ask(command, jobbuilder::requestOf(screen, session_.settings.get(), upscalers), run);
}

bool JobQueue::vary(std::string_view command, const std::string& image, const std::vector<std::string>& loras) {
    const std::string output = newOutput("Not varied");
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
    const std::string size = params.width > 0 ? std::to_string(params.width) + "x" + std::to_string(params.height)
                                              : std::string("the size of its source or model");
    Logger::info("Generation from the window: model " + request.modelId + ", seed " + std::to_string(built.seed.value)
                 + ", " + size + ", "
                 + std::to_string(params.numImages) + (params.numImages > 1 ? " images, " : " image, ")
                 + (params.contactSheet ? "their sheet, " : "")
                 + (params.hires.enabled ? "sharpened x" + slider::Value::textOf(static_cast<double>(params.hires.scale)) + ", " : "") + std::to_string(params.numSteps)
                 + " steps, guidance " + slider::Value::textOf(static_cast<double>(params.guidanceScale)));
    if (!params.initImagePath.empty())
        Logger::info("Generation: from " + params.initImagePath + ", strength "
                     + slider::Value::textOf(static_cast<double>(params.strength)));
    for (const LoraEntry& lora : params.loras)
        Logger::info("Generation: with " + std::filesystem::path(lora.path).filename().string() + " at "
                     + lora_catalog::Picks::textOf(lora.scale));

    std::string note = jobs::waitingNote(request.modelName, params);
    add({.command = std::string(command), .title = jobs::waitingTitle(request), .note = std::move(note),
         .job = std::move(built.job), .run = run});
    return true;
}

bool JobQueue::upscale(std::string_view command, const std::string& image, const upscale::UpscalerInfo& upscaler,
                       int factor) {
    UpscaleJob job{.sourcePath = image, .outputPath = {}, .upscaler = upscaler, .scale = factor};
    job.outputPath = newOutput("Upscale failed");
    if (job.outputPath.empty()) return false;
    Logger::info("Upscale from the window: " + image + " x" + std::to_string(factor) + " with " + upscaler.id);
    addOfImage(command, std::move(job));
    return true;
}

bool JobQueue::fixFaces(std::string_view command, const std::string& image, const detail::Installed& installed) {
    const std::string output = newOutput("Faces not fixed");
    if (output.empty()) return false;
    const auto         record = gallery::readRecord(std::filesystem::path(image));
    detail::FromRecord made   = detail::requestFromRecord(record ? &*record : nullptr, installed, image, output);
    if (const std::string whyNot = made.whyNot(); !whyNot.empty()) {
        Logger::info("Fix faces refused: " + image + ": " + whyNot);
        raise_(notice::Kind::Error, "Faces not fixed", whyNot);
        return false;
    }
    if (made.lorasLeftOut) Logger::info("Fix faces: the image's LoRAs are left out, its model takes none");
    Logger::info("Fix faces from the window: " + image + " with " + made.request.modelDir + ", detector "
                 + made.request.detector.id);
    addOfImage(command, DetailJob{std::move(made.request)});
    return true;
}

bool JobQueue::sharpen(std::string_view command, const std::string& image, const sharpen::Installed& installed) {
    const std::string output = newOutput("Not sharpened");
    if (output.empty()) return false;
    const auto          record = gallery::readRecord(std::filesystem::path(image));
    sharpen::FromRecord made   = sharpen::requestFromRecord(record ? &*record : nullptr, installed, image, output);
    if (!made.whyNot.empty()) {
        Logger::info("Sharpen refused: " + image + ": " + made.whyNot);
        raise_(notice::Kind::Error, "Not sharpened", made.whyNot);
        return false;
    }
    const HiresConfig& hires = made.request.params.hires;
    Logger::info("Sharpen from the window: " + image + " to " + std::to_string(made.size.w) + "x"
                 + std::to_string(made.size.h) + " with " + made.request.modelDir
                 + (hires.mode == UpscaleMode::Upscaler ? ", upscaler " + hires.upscaler.id : ", no upscaler"));
    addOfImage(command, SharpenJob{std::move(made.request)});
    return true;
}

bool JobQueue::recolour(std::string_view command) {
    const std::string output = newOutput("Not recoloured");
    if (output.empty()) return false;
    recolour::Request job = jobbuilder::recolourOf(create_.edit(), output);
    Logger::info("Recolour from the window: " + job.sourcePath + " in #" + inpaint::hexOfColour(job.colour));
    addOfImage(command, std::move(job));
    return true;
}

bool JobQueue::sheet(std::string_view command, const std::vector<std::string>& images) {
    const std::string output = newOutput("Sheet not made", sheet::sheetFileName);
    if (output.empty()) return false;
    Logger::info("Sheet from the window: " + std::to_string(images.size()) + " images");
    jobs::AnyJob job   = SheetJob{images, output};
    std::string  title = jobs::doingOf(job);
    add({.command = std::string(command), .title = std::move(title),
         .note = std::to_string(images.size()) + " images", .job = std::move(job), .run = {}});
    return true;
}

bool JobQueue::epochSheet(std::string_view command, train::EpochSheetJob job, std::string note) {
    if (const QString held = cardHeld(); !held.isEmpty()) {
        Logger::info("Sheet of " + job.name + ": refused, " + held.toStdString());
        raise_(notice::Kind::Error, "Sheet not made", held.toStdString());
        return false;
    }
    Logger::info("Sheet of " + job.name + " from the window: " + std::to_string(job.images.size()) + " images, "
                 + note);
    jobs::AnyJob any   = std::move(job);
    std::string  title = jobs::doingOf(any);
    add({.command = std::string(command), .title = std::move(title), .note = std::move(note), .job = std::move(any),
         .run = {}});
    return true;
}

void JobQueue::addOfImage(std::string_view command, jobs::AnyJob job) {
    std::string title = jobs::doingOf(job);
    std::string note  = std::filesystem::path(jobs::sourceOf(job)).filename().string();
    add({.command = std::string(command), .title = std::move(title), .note = std::move(note), .job = std::move(job),
         .run = {}});
}

void JobQueue::add(jobs::Waiting request) {
    const int id = line_.add(std::move(request));
    if (!busy()) {
        startNext(true);
        return;
    }
    Logger::info("Waiting line: request " + std::to_string(id) + " waits, " + std::to_string(waiting()) + " in it");
    emit changed();
}

void JobQueue::startNext(bool asked) {
    std::optional<jobs::Waiting> next = line_.next();
    if (!next) return;
    if (!asked)
        Logger::info("Waiting line: request " + std::to_string(next->id) + " starts, " + std::to_string(waiting())
                     + " still in it");
    outputPath_  = jobs::outputOf(next->job);
    doing_       = jobs::doingOf(next->job);
    failedTitle_ = jobs::failedTitleOf(next->job);
    generates_   = std::holds_alternative<GenerationJob>(next->job);
    epochSheet_  = std::holds_alternative<train::EpochSheetJob>(next->job);
    aside_       = std::holds_alternative<SheetJob>(next->job) || epochSheet_;
    forms_       = generates_ || std::holds_alternative<SharpenJob>(next->job);
    run_        = next->run;
    command_    = next->command;
    told_       = 0;
    // One that was deleted while its request waited is said by the run.
    std::string     source = jobs::sourceOf(next->job);
    std::error_code ec;
    if (!std::filesystem::is_regular_file(std::filesystem::path(source), ec)) source.clear();
    // The frame itself stays: the page may still be reading the file of the
    // run before.
    frameIsOfRun_ = false;
    if (auto* upscale = std::get_if<UpscaleJob>(&next->job)) {
        progress_.begin(1, 0);
        runner_.post({GenerationStage::Upscaling, 1, 1,
                      [job = std::move(*upscale), service = &service_](std::stop_token stop, GenerationProgress progress) {
                          return service->runUpscale(job, progress, std::move(stop));
                      }});
    } else if (auto* faces = std::get_if<DetailJob>(&next->job)) {
        progress_.begin(1, 0);
        // No face yet: 0 of 0 until they are found.
        runner_.post({GenerationStage::DetectingFaces, 0, 0,
                      [job = std::move(*faces), service = &service_](std::stop_token stop, GenerationProgress progress) {
                          return service->runDetail(job, progress, std::move(stop));
                      }});
    } else if (auto* sharpened = std::get_if<SharpenJob>(&next->job)) {
        progress_.begin(1, 0);
        runner_.post({GenerationStage::Idle, 1, 1,
                      [job = std::move(*sharpened), service = &service_](std::stop_token stop, GenerationProgress progress) {
                          return service->runSharpen(job, progress, std::move(stop));
                      }});
    } else if (auto* recolour = std::get_if<recolour::Request>(&next->job)) {
        progress_.begin(1, 0);
        // Over in a moment: nothing in it looks at a stop.
        runner_.post({GenerationStage::Recolouring, 1, 1,
                      [job = std::move(*recolour), service = &service_](std::stop_token, GenerationProgress progress) {
                          return service->runRecolour(job, progress);
                      }});
    } else if (auto* epochs = std::get_if<train::EpochSheetJob>(&next->job)) {
        // Counted as a generation of that many images: each has the same steps.
        const int images = static_cast<int>(epochs->images.size());
        progress_.begin(images, epochs->images.empty() ? 0 : epochs->images.front().params.totalDenoiseSteps());
        runner_.post({GenerationStage::Idle, 1, images,
                      [job = std::move(*epochs), service = &service_](std::stop_token stop, GenerationProgress progress) {
                          return service->runEpochSheet(job, progress, std::move(stop));
                      }});
    } else if (auto* sheet = std::get_if<SheetJob>(&next->job)) {
        progress_.begin(1, 0);
        // As a recolour: nothing in it looks at a stop.
        runner_.post({GenerationStage::ComposingSheet, 1, 1,
                      [job = std::move(*sheet), service = &service_](std::stop_token, GenerationProgress progress) {
                          return service->runSheet(job, progress);
                      }});
    } else {
        GenerationJob& generation = std::get<GenerationJob>(next->job);
        const int      images     = generation.params.numImages;
        progress_.begin(images, generation.params.totalDenoiseSteps());
        runner_.post({GenerationStage::Idle, 1, images,
                      [job = std::move(generation), service = &service_](std::stop_token stop, GenerationProgress progress) {
                          return service->run(job, progress, std::move(stop));
                      }});
    }
    if (!aside_) made_.started(asked, source);
    emit changed();
}

void JobQueue::drop(const jobs::Waiting& request) {
    Logger::info("Waiting line: request " + std::to_string(request.id) + " removed");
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
    Logger::info("Cancel asked from the window: " + doing_);
    runner_.stop();
    emit changed();
}

void JobQueue::sync() {
    syncAsked_.store(false);
    JobStatus& status = runner_.status();
    if (!generates_ && !epochSheet_) progress_.expect(status.imageTotal.load(), status.stepTotal.load());
    progress_.report(status.image.load(), status.step.load(), status.stage.load(), jobs::RunProgress::Clock::now());
    // An empty frame says that an image starts or that the run is over: the
    // one before stays until there is another. Those of a face being redrawn
    // are not of the image.
    if (preview::Frame frame; status.preview.take(frame, frameSeen_) && !frame.empty() && forms_) {
        frame_ = QImage(frame.rgba.data(), frame.w, frame.h, qsizetype{4} * frame.w, QImage::Format_RGBA8888).copy();
        frameIsOfRun_ = true;
    }

    if (busy() && !aside_) tellWritten(progress_.image() - 1);

    const std::optional<JobOutcome> outcome = runner_.collect();
    std::string sheet;
    if (outcome && aside_) {
        // The sheet of a training's files is its page's, not the Library's.
        if (outcome->kind == JobOutcome::Kind::Done && !epochSheet_) sheet = outputPath_;
    } else if (outcome) {
        formed_ = frameIsOfRun_;
        // A run cancelled or failed part-way leaves the images it wrote.
        tellWritten(run_.images);
        const std::string file = create::shownAfter(outputPath_, run_);
        // The sheet joins too; an image is there already.
        if (!file.empty()) made_.wrote(file);
        made_.over(file);
    }
    if (outcome && outcome->shown())
        raise_(outcome->kind == JobOutcome::Kind::Done ? notice::Kind::Done : notice::Kind::Error,
               outcome->kind == JobOutcome::Kind::Failed ? failedTitle_ : outcome->title, outcome->message);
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
    if (!sheet.empty()) emit sheetMade(QString::fromStdString(sheet));
}

}  // namespace window
