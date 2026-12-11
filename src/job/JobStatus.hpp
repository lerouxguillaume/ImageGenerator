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
#include "../failure/Failure.hpp"
#include "../enum/enums.hpp"
#include "../preview/LatentPreview.hpp"

#include <atomic>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

// How a job ended. Done and Stopped show nothing; Failed and Nothing (it ended
// with nothing to show, which is not a failure) show a banner with a title and
// a text. None: no job has ended since the last begin(), or the banner was
// dismissed. A Failed one also keeps what the failure was and its detail (see
// failure::Failure): the banner shows `message`, the log was given the detail.
struct JobOutcome {
    static constexpr const char* kFailedTitle = "Generation failed";

    enum class Kind { None, Done, Stopped, Failed, Nothing };
    Kind        kind = Kind::None;
    std::string title;
    std::string message;
    failure::Kind cause = failure::Kind::Other;   // of a Failed outcome
    std::string   detail;                         // of a Failed outcome; may be empty

    // In the banner: a failure, a job that had nothing to do, and a job done
    // that has something to say (its notes).
    bool shown() const { return kind == Kind::Failed || kind == Kind::Nothing || !message.empty(); }

    // The title of a job done with notes. There is one kind of note today: an
    // image saved without its generation data (gallery/RecordNote.hpp).
    static constexpr const char* kNotedTitle = "Saved without its generation data";

    static JobOutcome done()    { return of(Kind::Done); }
    // Done, with what the run noted on the way (failure::Notes::take()); none
    // is the plain done().
    static JobOutcome done(const std::vector<std::string>& notes) {
        if (notes.empty()) return done();
        std::string message;
        for (const std::string& note : notes) message += (message.empty() ? "" : " ") + note;
        return of(Kind::Done, kNotedTitle, std::move(message));
    }
    static JobOutcome stopped() { return of(Kind::Stopped); }
    static JobOutcome failed(failure::Failure f) {
        JobOutcome o = of(Kind::Failed, kFailedTitle, std::move(f.userText));
        o.cause  = f.kind;
        o.detail = std::move(f.detail);
        return o;
    }
    // A failure of which only the words are known (a refusal before the start).
    static JobOutcome failed(std::string message) { return failed(failure::other(std::move(message))); }
    static JobOutcome nothing(std::string title, std::string message) {
        return of(Kind::Nothing, std::move(title), std::move(message));
    }

private:
    static JobOutcome of(Kind kind, std::string title = {}, std::string message = {}) {
        JobOutcome o;
        o.kind    = kind;
        o.title   = std::move(title);
        o.message = std::move(message);
        return o;
    }
};

class JobStatus {
public:
    static constexpr const char* kFailedTitle = JobOutcome::kFailedTitle;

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
    // Called by the worker when its run returns, with how it ended: the
    // outcome is stored and finished() becomes true. A run that is no longer
    // the latest (a newer start() came) changes nothing: neither its outcome
    // nor its end are the newer run's.
    void finish(int runId, JobOutcome outcome);
    bool finished() const { return finished_.load(); }
    void clearFinished()  { finished_.store(false); }

    // ── The outcome ──────────────────────────────────────────────────────────
    // A refusal before the start (no model, no output folder): a failure.
    void fail(std::string message);
    // Something to say that is not a job's end (the settings could not be
    // written), in the same banner under its own title.
    void note(std::string title, std::string message);
    void clearOutcome();
    JobOutcome outcome() const;   // a copy

private:
    mutable std::mutex m_;
    JobOutcome         outcome_;
    int                runId_ = 0;   // under m_
    std::atomic<bool>  finished_{false};
};
