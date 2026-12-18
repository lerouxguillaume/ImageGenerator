#pragma once
#include <atomic>
#include <chrono>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "SafetensorsInspector.hpp"
#include "../job/Task.hpp"

class ModelImporter {
public:
    enum class State {
        Idle,
        Analyzing,
        SettingUpPython,
        Exporting,
        Validating,
        Verifying,
        Done,
        Failed,
        Cancelled,   // stopped by cancel(): not an error
    };

    // One line from the Python inference smoke test (VERIFY: protocol).
    struct VerifyCheck {
        enum class Status { Ok, Warn, Fail, Skip };
        std::string name;    // e.g. "text_encoder", "unet", "vae_decoder"
        Status      status = Status::Ok;
        std::string detail; // human-readable reason
    };

    explicit ModelImporter(std::filesystem::path scriptsDir,
                           std::filesystem::path managedModelsDir,
                           std::filesystem::path venvBaseDir);
    ~ModelImporter();

    ModelImporter(const ModelImporter&)            = delete;
    ModelImporter& operator=(const ModelImporter&) = delete;

    // Begin import on a background thread. No-op if already running. A model
    // (not a ControlNet) is added to `<managedModelsDir>/registry.json` by the
    // import itself, before Done: Done means it is in the model list. When it
    // cannot be added the run is Failed, with the export kept (the same file
    // imported again adds it without exporting).
    void start(const std::filesystem::path& safetensorsPath,
               const std::string& archOverride = "auto");

    // How an existing model is replaced at the end of a re-import. The guard is
    // called on the import thread with the action that swaps the directories;
    // it must run it while nothing has the model's files open (no generation
    // running, model unloaded). Without a guard the action is run directly.
    // Set before start().
    using ReplaceGuard = std::function<void(const std::function<void()>& replace)>;
    void setReplaceGuard(ReplaceGuard guard) { replaceGuard_ = std::move(guard); }

    // What runs the Python packages while they are installed or changed. The
    // guard is called on the import thread with the action that does it, only
    // when there is something to install; it must call the action exactly
    // once. The app gives one that stops what runs on those packages meanwhile
    // (the image engine). Without a guard the action runs as it is.
    void setPackagesGuard(ReplaceGuard guard) { packagesGuard_ = std::move(guard); }

    // Where a ControlNet goes (config.controlnetDir): a ControlNet file is
    // exported to `<dir>/<id>/` and is not a model of the registry. Without
    // it a ControlNet file is refused. Set before start().
    void setControlNetDir(std::filesystem::path dir) { controlnetDir_ = std::move(dir); }

    // Request cancellation. The background thread will stop at the next safe
    // point (or kill the subprocess immediately).
    void cancel();

    // Waits for the run's thread to return. The state turns terminal a moment
    // before: what must come after the run's end (the cleanup after a stopped
    // import, which takes the store's import lock the run holds) waits here.
    void wait();

    // Reset to Idle after Done/Failed/Cancelled so the modal can start a new import.
    void reset();

    bool isRunning() const;

    // ── Thread-safe accessors (read by the window while it runs) ─────────────────
    State                    getState()      const;
    std::string              getStatusMsg()  const;
    std::vector<std::string> getLogLines()   const; // up to kMaxLogLines

    // Only valid in State::Done. For a ControlNet (getInspectionResult()) the
    // id is its folder name in the ControlNet directory, not a model id.
    std::filesystem::path getOutputDir() const;
    std::string           getModelId()   const;

    // Inspection result (available after Analyzing)
    SafetensorsInfo getInspectionResult() const;

    // Verification results (populated during/after Verifying)
    std::vector<VerifyCheck> getVerifyChecks() const;

    // The phase the run was in when it ended as Failed or Cancelled (Idle when it
    // has not). The dialog marks that step, instead of guessing it.
    State getStoppedPhase() const;

    // Where the export of this run writes, once the run has planned it: what a
    // stop leaves to the next import of the same file. A re-import and a
    // ControlNet export to a staging folder, removed after a stop (the window
    // and the command do it): the next one starts over. Otherwise the folder
    // stays and is resumed. `replaces`: a model of that name is there and is
    // kept as it was.
    enum class Leaves { NotPlanned, Resumed, StartsOver };
    Leaves getLeaves() const { return leaves_.load(); }
    bool   getReplaces() const { return replaces_.load(); }

    // Full output of the export script (empty until the export starts).
    std::filesystem::path getExportLogPath() const;

    // Seconds since start() was called; frozen once the run has ended. 0 while Idle.
    double getElapsedSeconds() const;

    // Sub-progress within the Exporting phase, parsed from "N/M" export lines.
    // total == 0 means "unknown" (bar shows the phase midpoint).
    void getExportProgress(int& step, int& total) const;
    // The name the script gives the step it is in ("UNet"); empty before the
    // first one.
    std::string getExportStepName() const;

    static constexpr size_t kMaxLogLines = 200;

private:
    void runThread(const std::filesystem::path& path, std::string archOverride);
    std::vector<std::string> registeredIds() const;
    bool registerModel(const std::string& id, const std::filesystem::path& outDir);
    ReplaceGuard replaceGuard_;
    ReplaceGuard packagesGuard_;
    void appendLog(const std::string& line);
    void setStatus(const std::string& msg);
    void recordVerify(const std::string& payload); // parse "status:name:detail"
    void parseExportStep(const std::string& line); // import_plan::exportStepOf
    // End the run as Failed or Cancelled, remembering the phase it was in.
    void endRun(State terminal);
    static bool isTerminal(State s) {
        return s == State::Done || s == State::Failed || s == State::Cancelled;
    }

    static int64_t nowNs();

    std::filesystem::path scriptsDir_;
    std::filesystem::path managedModelsDir_;
    std::filesystem::path venvBaseDir_;
    std::filesystem::path controlnetDir_;

    std::atomic<State>     state_{State::Idle};
    std::atomic<State>     stoppedPhase_{State::Idle};
    std::atomic<Leaves>    leaves_{Leaves::NotPlanned};
    std::atomic<bool>      replaces_{false};

    // Timing (steady_clock epoch nanoseconds). endNs_ frozen on first terminal poll.
    std::atomic<int64_t>   startNs_{0};
    mutable std::atomic<int64_t> endNs_{0};
    mutable std::atomic<bool>    ended_{false};

    // Export sub-progress ("N/M" from export step lines).
    std::atomic<int>       exportStep_{0};
    std::atomic<int>       exportTotal_{0};

    mutable std::mutex     dataMutex_;
    std::string            statusMsg_;
    std::string            exportStepName_;
    std::vector<std::string> logLines_;
    std::filesystem::path  outputDir_;
    std::filesystem::path  exportLogPath_;
    std::string            modelId_;
    SafetensorsInfo        inspectionResult_;
    std::vector<VerifyCheck> verifyChecks_;

    // The import's thread, its cancel and the process it runs. Last member:
    // stopped and joined before the rest goes. start() over a run that ended
    // waits for its thread.
    jobs::Task task_{"import"};
};
