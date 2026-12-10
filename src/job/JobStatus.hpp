#pragma once
// The state of the one job the Generate screen runs at a time (a generation,
// an upscale, a detail, a contact sheet, a recolour), shared between the
// worker that runs it and the window that shows it. Owned by the controller;
// the window reads it, the worker writes it.
//
// The counters are atomics: they are written at each denoising step and read
// at each frame, and a lock would buy nothing. The outcome (the banner's title
// and text) is behind a mutex: it is written by the worker and by the window
// (a refusal before the start, an image selected after a failure), and two
// strings cannot be published atomically.
#include "GenerationProgress.hpp"
#include "../enum/enums.hpp"
#include "../preview/LatentPreview.hpp"

#include <atomic>
#include <mutex>
#include <string>

// How the last job ended, as the banner says it. None: no banner (running, a
// success, a stop, or the banner was dismissed).
struct JobOutcome {
    enum class Kind { None, Failed, Nothing };
    Kind        kind = Kind::None;
    std::string title;
    std::string message;

    bool shown() const { return kind != Kind::None; }
};

class JobStatus {
public:
    static constexpr const char* kFailedTitle = "Generation failed";

    // ── Live progress (written by the worker) ────────────────────────────────
    std::atomic<int>             step{0};
    std::atomic<int>             stepTotal{0};
    std::atomic<int>             image{0};       // 1-based; a detail: the face being redrawn
    std::atomic<int>             imageTotal{1};
    std::atomic<GenerationStage> stage{GenerationStage::Idle};
    preview::Slot                preview;

    // A new job: the counters at their start, the stage given, no outcome.
    void begin(GenerationStage first, int firstImage, int images);

    // The pointers for GenerationService, all of them: each run writes only
    // through the ones it uses.
    GenerationProgress progress();

    // ── The worker's run (startGenerationTask) ───────────────────────────────
    // A new run id; finished() is false until that run's finish().
    int  start();
    // Called by the worker when its run returns. A run that is no longer the
    // latest (a newer start() came) does not mark the newer one finished.
    void finish(int runId);
    bool finished() const { return finished_.load(); }
    void clearFinished()  { finished_.store(false); }

    // ── The outcome ──────────────────────────────────────────────────────────
    void fail(std::string message);                        // under kFailedTitle
    void nothing(std::string title, std::string message);  // ended with nothing to show
    void clearOutcome();
    JobOutcome outcome() const;   // a copy

private:
    mutable std::mutex m_;
    JobOutcome         outcome_;
    int                runId_ = 0;   // under m_
    std::atomic<bool>  finished_{false};
};
