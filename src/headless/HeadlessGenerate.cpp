#include "HeadlessGenerate.hpp"

#include "BadCommandLine.hpp"
#include "BusyCard.hpp"
#include "CommandLine.hpp"
#include "CommandSettings.hpp"
#include "GenerateFlags.hpp"
#include "CommandFailure.hpp"
#include "HeadlessArgs.hpp"
#include "Interrupt.hpp"
#include "../gpu/GpuMemoryMonitor.hpp"
#include "../managers/Logger.hpp"
#include "../sd/ort/SdPipeline.hpp"
#include "../sd/ort/Upscaler.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

using namespace headless;

namespace {

// Run one synchronous generation. When `cancelAt` is set, a watcher thread
// requests cancellation once the pipeline's cumulative step counter reaches it —
// exercising the exact SetTerminate() cancel path the GUI uses. Returns false on
// a genuine error (cancellation is NOT an error: the pipeline swallows it).
// `progress` and `stage`, when given, are the pipeline's step counter and
// stage, read by the caller (sequence times the passes with them).
bool runOne(sd::Pipeline& pipeline, const std::string& prompt, const std::string& neg, const std::string& out,
            const GenerationParams& params, const std::string& model,
            std::optional<int> cancelAt,
            jobs::Reported<int>* progress = nullptr, jobs::Reported<GenerationStage>* stage = nullptr) {
    jobs::Reported<int> localStep{0};
    jobs::Reported<int>& progressStep = progress ? *progress : localStep;
    std::stop_source src;
    // Ctrl+C stops the run as Cancel does in the window.
    const std::stop_callback onCtrlC(stopToken(), [&src] { src.request_stop(); });
    std::jthread watcher;
    if (cancelAt) {
        watcher = std::jthread([&progressStep, &src, n = *cancelAt](std::stop_token wt) {
            while (!wt.stop_requested()) {
                if (progressStep.load() >= n) { src.request_stop(); return; }
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
        });
    }

    bool ok = true;
    failure::Notes notes;
    try {
        pipeline.run({.prompt = prompt, .negativePrompt = neg, .outputPath = out, .params = params,
                      .modelDir = model},
                     {.progressStep = &progressStep, .stage = stage, .stopToken = src.get_token(),
                      .notes = &notes});
    } catch (const std::exception& e) {
        reportFailure("generate", e);
        ok = false;
    }
    if (watcher.joinable()) { watcher.request_stop(); watcher.join(); }
    reportNotes(notes);   // of the images written, whatever the ending
    return ok;
}

// The log lines of a run, written just before it.
void logGenerate(const GenerateRun& run) {
    const GenerationParams& p = run.job.params;
    const std::optional<int>& cancelAfter = run.cancelAfter;
    Logger::info("=== generate ===");
    // A photo given to a pose or depth ControlNet without the flag that reads
    // it gave an image that follows nothing, without a word (QA passes 15, 16).
    if (!p.control.modelDir.empty() && !p.control.imagePath.empty()) {
        const std::string note = controlnet::asGivenWarning(
            controlnet::readsFromName(std::filesystem::path(p.control.modelDir).filename().string()),
            p.control.image);
        if (!note.empty()) {
            Logger::warn(note);
            std::cerr << "warning: " << note << "\n";
        }
    }
    if (!run.fromImageNote.empty()) Logger::info(run.fromImageNote);
    if (!run.notes.empty()) Logger::info(notesLine(run.notes));
    // What the window's rules changed of what was asked (jobbuilder::build).
    for (const std::string& c : run.changed) {
        Logger::warn(c);
        std::cerr << "warning: " << c << "\n";
    }
    Logger::info(std::string("model=") + run.job.modelDir + "  out=" + run.job.outputPath
                 + "  seed=" + std::to_string(p.seed)
                 + "  steps=" + std::to_string(p.numSteps)
                 + "  images=" + std::to_string(p.numImages)
                 + "  guidance=" + std::to_string(p.guidanceScale)
                 + (p.hires.enabled
                        ? ("  hires=on scale=" + std::to_string(p.hires.scale)
                           + " strength=" + std::to_string(p.hires.strength))
                        : std::string())
                 + (p.loras.empty()
                        ? std::string()
                        : ("  lora=" + p.loras.front().path
                           + " scale=" + std::to_string(p.loras.front().scale)))
                 + (cancelAfter ? ("  cancel-after-steps=" + std::to_string(*cancelAfter)) : std::string())
                 + (p.initImagePath.empty()
                        ? std::string()
                        : ("  init=" + p.initImagePath + "  strength=" + std::to_string(p.strength))));
}

// What one run of a sequence measured. A pass's time per step is taken between
// its first and its last step (the setup before the first step is left out:
// the decode and encode of a Pixel hires pass, the upscaler of an Upscaler one).
struct RunTiming {
    bool   ok = false;
    double totalS = 0, loadS = 0, textS = 0, decodeS = 0;
    int    baseSteps = 0, hiresSteps = 0;
    double baseSecPerStep = 0, hiresSecPerStep = 0;   // 0: fewer than two steps
    long long gpuBeforeMb = -1, gpuPeakMb = -1, gpuAfterMb = -1;   // -1: not read
};

// One run of a sequence, on a thread of its own as a run from the window is
// (ONNX Runtime keeps some GPU state per thread), timed from its stage and
// step counter. The card is read before, every 100 ms during, and after.
RunTiming runTimed(sd::Pipeline& pipeline, const GenerateRun& run) {
    using Clock = std::chrono::steady_clock;
    const auto seconds = [](Clock::duration d) { return std::chrono::duration<double>(d).count(); };
    const auto usedMb = [] {
        const gpu::GpuMemory m = gpu::readGpuMemory();
        return m.detected ? static_cast<long long>(m.usedMb) : -1LL;
    };

    RunTiming t;
    t.gpuBeforeMb = t.gpuPeakMb = usedMb();
    jobs::Reported<int>           step{0};
    jobs::Reported<GenerationStage> stage{GenerationStage::Idle};
    std::atomic<bool>            done{false};
    bool                         ok = false;

    const Clock::time_point start = Clock::now();
    std::jthread worker([&] {
        ok = runOne(pipeline, run.job.prompt, run.job.negativePrompt, run.job.outputPath, run.job.params, run.job.modelDir,
                    std::nullopt, &step, &stage);
        done.store(true);
    });

    // The steps of each pass: when its first and its last were seen.
    struct Pass { int steps = 0; Clock::time_point first, last; };
    Pass base, hires;
    Pass* denoising = nullptr;                       // the last denoising pass seen
    GenerationStage   seenStage = GenerationStage::Idle;
    Clock::time_point stageSince = start, lastGpuRead = start;
    int               seenStep  = 0;
    const auto closeStage = [&](Clock::time_point now) {
        const double s = seconds(now - stageSince);
        if (seenStage == GenerationStage::LoadingModel)       t.loadS   += s;
        else if (seenStage == GenerationStage::EncodingText)  t.textS   += s;
        else if (seenStage == GenerationStage::DecodingImage) t.decodeS += s;
        stageSince = now;
    };
    while (true) {
        const bool finished = done.load();
        const Clock::time_point now = Clock::now();
        // The steps first, and given to the pass seen at the last look: the
        // last step of the base pass and the switch to the hires stage can
        // come within the same millisecond, the first hires step cannot.
        const int s = step.load();
        // The counter starts again at 0 for each image of a batch.
        const int added = s >= seenStep ? s - seenStep : s;
        if (added > 0 && denoising) {
            if (denoising->steps == 0) denoising->first = now;
            denoising->steps += added;
            denoising->last   = now;
        }
        seenStep = s;
        const GenerationStage st = stage.load();
        if (st != seenStage) {
            closeStage(now);
            seenStage = st;
            if (st == GenerationStage::Denoising)      denoising = &base;
            if (st == GenerationStage::HiresDenoising) denoising = &hires;
        }
        if (now - lastGpuRead >= std::chrono::milliseconds(100)) {
            t.gpuPeakMb = std::max(t.gpuPeakMb, usedMb());
            lastGpuRead = now;
        }
        if (finished) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    worker.join();
    const Clock::time_point end = Clock::now();
    closeStage(end);

    const auto perStep = [&](const Pass& pass) {
        return pass.steps >= 2 ? seconds(pass.last - pass.first) / (pass.steps - 1) : 0.0;
    };
    t.ok              = ok;
    t.totalS          = seconds(end - start);
    t.baseSteps       = base.steps;
    t.hiresSteps      = hires.steps;
    t.baseSecPerStep  = perStep(base);
    t.hiresSecPerStep = perStep(hires);
    t.gpuAfterMb      = usedMb();
    t.gpuPeakMb       = std::max(t.gpuPeakMb, t.gpuAfterMb);
    return t;
}

} // namespace

int runGenerate(int argc, char** argv, sd::Pipeline& pipeline) {
    const Settings settings = readSettings(argc, argv);
    const GenerateRun run = parseGenerate(argc, argv, settings, nullptr);
    Logger::info(settingsLine(settings));
    logGenerate(run);
    if (busyCardRefused(argc, argv, "generate")) return kBusyCardExitCode;
    // The exit after a GPU error, which no run can be made to have on purpose
    // (qa.md, "Not reachable"): the pipeline is told one was seen, main() reads it.
    if (run.gpuErrorExit) {
        Logger::info("generate: the process leaves as after a GPU error (--debug-gpu-error-exit)");
        pipeline.markInferenceFailureSeen();
    }
    // Before the first load: the profile is set when a session is made.
    if (!run.ortProfile.empty()) {
        Logger::info("generate: ONNX Runtime profiles each session to " + run.ortProfile
                     + "_<session>_<time>.json, written when the session ends (--debug-ort-profile)");
        pipeline.profileSessions(run.ortProfile);
    }
    const std::string&        prompt      = run.job.prompt;
    const std::string&        neg         = run.job.negativePrompt;
    const std::string&        model       = run.job.modelDir;
    const std::string&        out         = run.job.outputPath;
    const GenerationParams&   p           = run.job.params;
    const std::optional<int>& cancelAfter = run.cancelAfter;

    // Cancel-restore mode: run a first generation that self-cancels mid-pass
    // (pick N inside the hires pass), then — in the SAME process, on the same
    // pipeline and its model cache — a clean native generation to --out. If
    // ScopedLatentResolution failed to restore ctx dims on the cancel path, the
    // second (native) output would be wrong; comparing it to an existing native
    // golden proves the restore.
    if (cancelAfter) {
        const std::string cancelledOut = std::string(out) + ".cancelled.png";
        Logger::info("cancel-restore: pass 1 self-cancels after "
                     + std::to_string(*cancelAfter) + " steps → " + cancelledOut);
        runOne(pipeline, prompt, neg, cancelledOut, p, model, cancelAfter);   // may abort mid-hires
        if (stopAsked()) return kStoppedExitCode;

        GenerationParams nativeParams = p;
        nativeParams.hires.enabled = false;   // pass 2: native, no hires
        Logger::info("cancel-restore: pass 2 native generation → " + std::string(out));
        if (!runOne(pipeline, prompt, neg, out, nativeParams, model, std::nullopt))
            return 1;
        if (stopAsked()) return kStoppedExitCode;
        std::cout << "generate OK (cancel-restore): " << out << "\n";
        return 0;
    }

    if (!runOne(pipeline, prompt, neg, out, p, model, std::nullopt))
        return 1;
    // A run that Ctrl+C stopped wrote no image: it is no "OK".
    if (stopAsked()) return kStoppedExitCode;
    std::cout << "generate OK: " << out << "  (seed " << p.seed << ")\n";

    // --then-upscale ID: upscale the image just made, in the same process, so
    // with the SD model still loaded, as the Upscale button does in the window.
    // Written next to --out as "<out>.upscaled.png". The upscaler was found by
    // parseGenerate, before the generation.
    if (const auto& chosen = run.thenUpscale) {
        const std::string upOut = std::string(out) + ".upscaled.png";
        failure::Notes notes;
        try {
            if (!sd::upscaleFile(pipeline, out, upOut, *chosen, chosen->scale, {}, stopToken(), &notes))
                return kStoppedExitCode;
        } catch (const std::exception& e) {
            reportFailure("then-upscale", e);
            return 1;
        }
        reportNotes(notes);
        std::cout << "then-upscale OK: " << upOut << "\n";
    }
    return 0;
}

int runSequence(int argc, char** argv, const std::filesystem::path& launchDir, sd::Pipeline& pipeline) {
    const char* file = operandOf(argc, argv);
    const Settings settings = readSettings(argc, argv);   // of every line
    int repeat = 1;
    if (auto v = argValue(argc, argv, "--repeat")) repeat = intOf("--repeat", v);
    if (repeat < 1) throw BadCommandLine("--repeat: 1 or more");
    const std::filesystem::path outDir = argValue(argc, argv, "--out-dir", "assets/generated/sequence");

    std::ifstream in(file);
    if (!in) throw BadCommandLine(std::string("sequence: could not read ") + file);

    struct Line { int number; bool outGiven; GenerateRun run; };
    std::vector<Line> lines;
    std::string text;
    for (int number = 1; std::getline(in, text); ++number) {
        std::vector<std::string> words;
        try {
            words = splitLine(text);
        } catch (const BadCommandLine& e) {
            throw BadCommandLine("line " + std::to_string(number) + ": " + e.what());
        }
        if (words.empty()) continue;
        words.insert(words.begin(), "image_generator");
        std::vector<char*> args;
        args.reserve(words.size());
        for (std::string& w : words) args.push_back(w.data());
        const int n = static_cast<int>(args.size());
        try {
            requireKnownFlags(kSequenceLine, n, args.data());
            // A path of a line is counted as one of the command line is.
            words = withAbsolutePaths(kSequenceLine, n, args.data(), launchDir);
            for (std::size_t k = 0; k < words.size(); ++k) args[k] = words[k].data();
            const bool outGiven = outputArg(n, args.data()) != nullptr;
            GenerateRun run = parseGenerate(n, args.data(), settings, "");
            lines.push_back({number, outGiven, std::move(run)});
        } catch (const BadCommandLine& e) {
            throw BadCommandLine("line " + std::to_string(number) + ": " + e.what());
        }
    }
    if (lines.empty()) throw BadCommandLine(std::string("sequence: no run in ") + file);

    std::error_code ec;
    std::filesystem::create_directories(outDir, ec);
    const int total = repeat * static_cast<int>(lines.size());
    Logger::info(settingsLine(settings));
    Logger::info("=== sequence === " + std::string(file) + ": " + std::to_string(lines.size())
                 + " run(s) x " + std::to_string(repeat));
    std::cout << "sequence: " << file << ", " << lines.size() << " run(s) x " << repeat << "\n";
    if (busyCardRefused(argc, argv, "sequence")) return kBusyCardExitCode;

    bool allOk = true;
    int  index = 0;
    for (int r = 1; r <= repeat && !stopAsked(); ++r) {
        for (Line& line : lines) {
            if (stopAsked()) break;
            ++index;
            GenerateRun run = line.run;
            if (!line.outGiven)
                run.job.outputPath =
                    (outDir / ("r" + std::to_string(r) + "_l" + std::to_string(line.number) + ".png")).string();
            Logger::info("--- sequence run " + std::to_string(index) + "/" + std::to_string(total)
                         + " (repeat " + std::to_string(r) + ", line " + std::to_string(line.number) + ")");
            logGenerate(run);
            const RunTiming t = runTimed(pipeline, run);
            allOk = allOk && t.ok;

            char row[512];
            std::snprintf(row, sizeof row,
                          "SEQ run=%d repeat=%d line=%d ok=%d total_s=%.2f load_s=%.2f text_s=%.2f "
                          "base_steps=%d base_s_per_step=%.3f hires_steps=%d hires_s_per_step=%.3f "
                          "decode_s=%.2f gpu_before_mb=%lld gpu_peak_mb=%lld gpu_after_mb=%lld",
                          index, r, line.number, t.ok ? 1 : 0, t.totalS, t.loadS, t.textS,
                          t.baseSteps, t.baseSecPerStep, t.hiresSteps, t.hiresSecPerStep,
                          t.decodeS, t.gpuBeforeMb, t.gpuPeakMb, t.gpuAfterMb);
            Logger::info(row);
            std::cout << row << '\n' << std::flush;   // seen as soon as the run ends
        }
    }
    if (stopAsked()) return kStoppedExitCode;
    std::cout << "sequence " << (allOk ? "OK" : "FAILED (a run failed: see the log)") << "\n";
    return allOk ? 0 : 1;
}
