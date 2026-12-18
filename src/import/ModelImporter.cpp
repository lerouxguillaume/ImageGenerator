#include "ModelImporter.hpp"

#include "ImportPlan.hpp"
#include "ImportedModelRegistry.hpp"
#include "ModelStore.hpp"
#include "Sha256.hpp"
#include "PythonEnvManager.hpp"
#include "SafetensorsInspector.hpp"
#include "../platform/ScriptProtocol.hpp"
#include "../platform/Subprocess.hpp"
#include "../managers/Logger.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <sstream>

// "YYYY-MM-DD HH:MM:SS", local time: the date of a run in export.log.
static std::string localDateTime() {
    const std::time_t t = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::tm tm{};
#if defined(_WIN32)
    localtime_s(&tm, &t);
#else
    localtime_r(&t, &tm);
#endif
    char buf[20];
    std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", &tm);
    return buf;
}

// ── Constructor / destructor ──────────────────────────────────────────────────

// The ids of the registry, those of the models of before the engine included
// (their folders are there): a directory of one of them is never wiped,
// whatever state it is in (import_plan::planImport). Read at each import, on
// its thread.
std::vector<std::string> ModelImporter::registeredIds() const {
    const ImportedModelRegistry registry(managedModelsDir_ / "registry.json");
    std::vector<std::string> ids;
    for (const ImportedModel& m : registry.list()) ids.push_back(m.id);
    for (const MissingModel& m : registry.outdated()) ids.push_back(m.id);
    return ids;
}

ModelImporter::ModelImporter(std::filesystem::path scriptsDir,
                             std::filesystem::path managedModelsDir,
                             std::filesystem::path venvBaseDir)
    : scriptsDir_(std::move(scriptsDir))
    , managedModelsDir_(std::move(managedModelsDir))
    , venvBaseDir_(std::move(venvBaseDir))
{}

// The import is cancelled and waited for by task_, the last member.
ModelImporter::~ModelImporter() = default;

// ── Public control ────────────────────────────────────────────────────────────

void ModelImporter::start(const std::filesystem::path& path, const std::string& archOverride) {
    if (isRunning()) return;

    // Mark the run as active BEFORE the thread exists, so isRunning() is true
    // from this point and reset()/close cannot race the thread's first line.
    state_           = State::Analyzing;
    startNs_.store(nowNs());
    endNs_.store(0);
    ended_.store(false);
    exportStep_.store(0);
    exportTotal_.store(0);
    stoppedPhase_.store(State::Idle);
    leaves_.store(Leaves::NotPlanned);
    replaces_.store(false);
    {
        std::lock_guard lk(dataMutex_);
        statusMsg_.clear();
        exportStepName_.clear();
        logLines_.clear();
        outputDir_.clear();
        exportLogPath_.clear();
        modelId_.clear();
        verifyChecks_.clear();
    }

    // An exception escaping a thread calls std::terminate. Filesystem calls
    // in the import (create_directories on a read-only / full / flaky share, ...)
    // can throw, so contain everything here and report it as a failed import.
    task_.start(
        [this, path, archOverride](std::stop_token) {
            runThread(path, archOverride);
        },
        [this](const failure::Failure& f) {
            appendLog("Import failed: " + f.logText());
            setStatus("Import failed: " + f.userText);
            endRun(State::Failed);
        });
}

void ModelImporter::cancel() {
    task_.cancel();
}

void ModelImporter::wait() {
    task_.wait();
}

void ModelImporter::reset() {
    if (isRunning()) return;
    task_.wait();
    state_ = State::Idle;
    stoppedPhase_.store(State::Idle);
    leaves_.store(Leaves::NotPlanned);
    replaces_.store(false);
    std::lock_guard lk(dataMutex_);
    statusMsg_.clear();
    logLines_.clear();
    verifyChecks_.clear();   // the dialog would show the previous run's checks
    exportLogPath_.clear();
    inspectionResult_ = {};  // and the previous file's architecture
}

bool ModelImporter::isRunning() const {
    const auto s = state_.load();
    return s != State::Idle && !isTerminal(s);
}

void ModelImporter::endRun(State terminal) {
    const State phase = state_.load();
    if (phase != State::Idle && !isTerminal(phase)) stoppedPhase_.store(phase);
    // A cancel always says so: killing the subprocess ends the read loop before
    // the flag is looked at, which used to leave "Exporting…" under "Failed".
    if (terminal == State::Cancelled) setStatus("Cancelled.");
    state_ = terminal;
}

ModelImporter::State ModelImporter::getStoppedPhase() const {
    return stoppedPhase_.load();
}

std::filesystem::path ModelImporter::getExportLogPath() const {
    std::lock_guard lk(dataMutex_);
    return exportLogPath_;
}

// ── Thread-safe accessors ─────────────────────────────────────────────────────

ModelImporter::State ModelImporter::getState() const {
    return state_.load();
}

std::string ModelImporter::getStatusMsg() const {
    std::lock_guard lk(dataMutex_);
    return statusMsg_;
}

std::vector<std::string> ModelImporter::getLogLines() const {
    std::lock_guard lk(dataMutex_);
    return logLines_;
}

std::filesystem::path ModelImporter::getOutputDir() const {
    std::lock_guard lk(dataMutex_);
    return outputDir_;
}

std::string ModelImporter::getModelId() const {
    std::lock_guard lk(dataMutex_);
    return modelId_;
}

SafetensorsInfo ModelImporter::getInspectionResult() const {
    std::lock_guard lk(dataMutex_);
    return inspectionResult_;
}

std::vector<ModelImporter::VerifyCheck> ModelImporter::getVerifyChecks() const {
    std::lock_guard lk(dataMutex_);
    return verifyChecks_;
}

int64_t ModelImporter::nowNs() {
    return std::chrono::steady_clock::now().time_since_epoch().count();
}

double ModelImporter::getElapsedSeconds() const {
    const State s = state_.load();
    if (s == State::Idle) return 0.0;

    const bool terminal = isTerminal(s);
    int64_t end;
    if (terminal) {
        // Freeze the clock at the first poll that observes a terminal state.
        if (!ended_.exchange(true)) endNs_.store(nowNs());
        end = endNs_.load();
    } else {
        end = nowNs();
    }
    return static_cast<double>(end - startNs_.load()) / 1e9;
}

void ModelImporter::getExportProgress(int& step, int& total) const {
    step  = exportStep_.load();
    total = exportTotal_.load();
}

std::string ModelImporter::getExportStepName() const {
    std::lock_guard lk(dataMutex_);
    return exportStepName_;
}

void ModelImporter::parseExportStep(const std::string& line) {
    const std::optional<import_plan::ExportStep> step = import_plan::exportStepOf(line);
    if (!step) return;
    {
        std::lock_guard lk(dataMutex_);
        exportStepName_ = step->name;
    }
    exportStep_.store(step->step);
    exportTotal_.store(step->total);
}

// ── Private helpers ───────────────────────────────────────────────────────────

static constexpr const char* kResumeLine =
    "Unfinished export of this same file detected - resuming from the last completed component.";

void ModelImporter::appendLog(const std::string& line) {
    std::lock_guard lk(dataMutex_);
    if (logLines_.size() >= kMaxLogLines)
        logLines_.erase(logLines_.begin());
    logLines_.push_back(line);
}

void ModelImporter::setStatus(const std::string& msg) {
    std::lock_guard lk(dataMutex_);
    statusMsg_ = msg;
}

void ModelImporter::recordVerify(const std::string& payload) {
    // payload is "<status>:<name>:<detail>" where detail may itself contain ':'
    const auto p1 = payload.find(':');
    if (p1 == std::string::npos) return;
    const auto p2 = payload.find(':', p1 + 1);
    if (p2 == std::string::npos) return;

    const std::string statusStr = payload.substr(0, p1);
    VerifyCheck check;
    check.name   = payload.substr(p1 + 1, p2 - p1 - 1);
    check.detail = payload.substr(p2 + 1);
    if (statusStr == "fail")      check.status = VerifyCheck::Status::Fail;
    else if (statusStr == "warn") check.status = VerifyCheck::Status::Warn;
    else if (statusStr == "skip") check.status = VerifyCheck::Status::Skip;
    else                          check.status = VerifyCheck::Status::Ok;

    std::lock_guard lk(dataMutex_);
    verifyChecks_.push_back(std::move(check));
}

// ── Import thread ─────────────────────────────────────────────────────────────

// The model in the list, the last step of an import: Done means "in the list".
// The entry is always (re)written: add() replaces by id, so a re-import
// refreshes the arch and the path and changes the registry's time, which is
// what makes Create read the model's capabilities again. The
// family is the export's own (model.json), not the detection's, which says
// "auto" when the arch was chosen by hand. False when it cannot be written:
// the run is then Failed, with the export kept.
bool ModelImporter::registerModel(const std::string& id, const std::filesystem::path& outDir) {
    try {
        ImportedModel m;
        m.id       = id;
        m.name     = id;
        m.arch     = import_plan::exportedArch(outDir);
        m.onnxPath = outDir;
        ImportedModelRegistry(managedModelsDir_ / "registry.json").add(m);
        Logger::info("Registered imported model: " + id);
        return true;
    } catch (const std::exception& e) {
        Logger::error("Failed to register imported model '" + id + "': " + e.what());
        setStatus("The model is converted but could not be added to the model list: " + std::string(e.what())
                  + ". Import the same file again to add it (nothing is converted again).");
        appendLog("Not added to the model list: " + std::string(e.what()));
        endRun(State::Failed);
        return false;
    }
}

void ModelImporter::runThread(const std::filesystem::path& path, std::string archOverride) {
    // The store's import lock, for the whole run: the cleanup at the start of
    // another process (model_store::removeUnfinishedImports) leaves this
    // run's staging folder and `<id>.old` alone. Another import that runs is
    // not waited for: two exports at once would need twice the memory. A lock
    // that cannot be tried does not stop an import.
    const platform::ExclusiveLock storeLock = model_store::importLock(managedModelsDir_);
    if (storeLock.state() == platform::ExclusiveLock::State::Held) {
        setStatus("Another import is running in another Image Generator (a window or a command): "
                  "wait for it to end.");
        Logger::info("Import: refused, the import lock in " + managedModelsDir_.string() + " is held");
        endRun(State::Failed);
        return;
    }
    if (!storeLock.taken())
        Logger::warn("Import: the import lock in " + managedModelsDir_.string()
                     + " could not be tried; the import goes on without it");

    // 1. Inspect safetensors header ───────────────────────────────────────────
    state_ = State::Analyzing;
    setStatus("Analyzing file…");
    appendLog("Inspecting: " + path.filename().string());

    SafetensorsInfo info = SafetensorsInspector::inspect(path);
    {
        std::lock_guard lk(dataMutex_);
        inspectionResult_ = info;
    }

    if (!info.valid) {
        setStatus("Invalid file: " + info.error);
        endRun(State::Failed);
        return;
    }
    if (info.modelType == SafetensorsInfo::ModelType::LoRA) {
        setStatus("LoRA adapters are not supported in this import flow.");
        endRun(State::Failed);
        return;
    }

    const bool isControlNet = info.modelType == SafetensorsInfo::ModelType::ControlNet;
    if (isControlNet && controlnetDir_.empty()) {
        setStatus("ControlNets cannot be imported here: no ControlNet folder is set.");
        endRun(State::Failed);
        return;
    }
    appendLog(std::string("Type: ") + info.modelTypeName()
              + "  Architecture: " + info.architectureName()
              + "  Dtype: " + info.dtype
              + "  Tensors: " + std::to_string(info.tensorCount));

    if (archOverride == "auto")
        archOverride = info.archArg(); // use detected arch if possible

    if (task_.cancelRequested()) { endRun(State::Cancelled); return; }

    // 2. Determine model ID, output dir and whether existing files may be reused.
    // The id is only the sanitized file stem, so an existing directory is reused
    // only when its recorded source fingerprint says it is this same checkpoint
    // (see ImportPlan.hpp for the full table).
    import_plan::SourceFingerprint sourceFp = import_plan::fingerprintOf(path);
    // The file's SHA-256 is what says "this same checkpoint": the whole file is
    // read once, here on the import's thread. Cancel stops it.
    {
        const auto started = std::chrono::steady_clock::now();
        setStatus("Reading the model file\xe2\x80\xa6");
        int shown = -1;
        const auto hash = sha256::ofFile(path, [&](std::uintmax_t done, std::uintmax_t total) {
            const int percent = total > 0 ? static_cast<int>(done * 100 / total) : 0;
            if (percent != shown) {
                shown = percent;
                setStatus("Reading the model file\xe2\x80\xa6 " + std::to_string(percent) + " %");
            }
            return !task_.cancelRequested();
        }).orThrow();
        if (!hash) { endRun(State::Cancelled); return; }
        sourceFp.sha256 = *hash;
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - started).count();
        appendLog("SHA-256: " + sourceFp.sha256);
        Logger::info("Import: SHA-256 " + sourceFp.sha256 + " of " + std::to_string(sourceFp.size)
                     + " bytes read in " + std::to_string(ms) + " ms");
    }
    // A ControlNet goes to the ControlNet folder under its own rules: always
    // through a staging directory, the same name replaced.
    const import_plan::Plan plan = isControlNet
        ? import_plan::planControlNetImport(controlnetDir_, path, sourceFp)
        : import_plan::planImport(managedModelsDir_, path, sourceFp, registeredIds());
    const std::string&           id     = plan.id;
    const std::filesystem::path& outDir = plan.outDir;
    // Where the script writes: outDir, or a staging directory next to it when
    // the model exists already (swapped in at the end, see swapStaged()).
    const std::filesystem::path& exportDir = plan.exportDir;
    {
        std::lock_guard lk(dataMutex_);
        modelId_   = id;
        outputDir_ = outDir;
    }
    leaves_.store(plan.staged() ? Leaves::StartsOver : Leaves::Resumed);
    replaces_.store(plan.mode == import_plan::Mode::Reimport);
    appendLog("Output: " + outDir.string());
    if (plan.mode == import_plan::Mode::Reimport)
        appendLog(std::string(isControlNet ? "This ControlNet exists" : "This model exists")
                  + ": exporting to " + exportDir.string()
                  + " and replacing it when the export is complete.");
    if (const std::string stemId = import_plan::sanitizeId(path.stem().string());
        !isControlNet && !stemId.empty() && id != stemId)
        appendLog("A different model already uses this name - importing as '" + id + "'.");

    // The export of this same file ran to its end and the model is not in the
    // list (the app closed before it was registered, or the registry was lost):
    // there is nothing to export: it is added to the list.
    if (plan.mode == import_plan::Mode::AlreadyExported) {
        appendLog("This file is already converted in " + outDir.string()
                  + " and was not in the model list: adding it, nothing is converted again.");
        {
            std::lock_guard lk(dataMutex_);
            exportLogPath_ = outDir / "export.log";
        }
        if (!registerModel(id, outDir)) return;
        state_ = State::Done;
        setStatus("Import complete: " + id + " (already converted, added to the model list)");
        return;
    }

    // 3. Python environment ───────────────────────────────────────────────────
    state_ = State::SettingUpPython;
    // Held until the export has ended: a change of the environment's state
    // (Settings) uninstalls packages, and must not run under an import. One
    // that is running is waited for.
    std::optional<PythonEnvUse> envUse = PythonEnvUse::tryAcquire();
    if (!envUse) {
        setStatus("Waiting for the Python packages to finish changing…");
        appendLog("The Python packages are being changed (Settings): the import goes on when that has ended.");
        envUse = PythonEnvUse::acquire(task_.cancelFlag());
        if (!envUse) { endRun(State::Cancelled); return; }
    }
    setStatus("Setting up Python environment…");

    const std::filesystem::path requirementsPath =
        scriptsDir_ / "requirements_import.txt";
    PythonEnvManager pyEnv(venvBaseDir_, requirementsPath);

    if (!pyEnv.isReady()) {
        appendLog("First run: installing Python packages…");
        // Setup can run for minutes (pip downloading several GB). Hand cancel()
        // the process that is running so it can kill it at once; the flag alone
        // is only seen between output lines.
        const RunControl control = task_.control();
        bool ok = false;
        const auto install = [&] {
            ok = pyEnv.setup([this](const std::string& line) {
                appendLog(line);
                // Surface errors from setup immediately
                if (const std::string_view error = script_protocol::errorOf(line); !error.empty())
                    setStatus(std::string(error));
            }, control);
        };
        if (packagesGuard_) packagesGuard_(install); else install();
        if (!ok || task_.cancelRequested()) {
            endRun(task_.cancelRequested() ? State::Cancelled : State::Failed);
            return;
        }
    }

    if (task_.cancelRequested()) { endRun(State::Cancelled); return; }

    // 4. Run export script ────────────────────────────────────────────────────
    state_ = State::Exporting;
    setStatus(isControlNet ? "Exporting…" : "Converting…");

    const std::filesystem::path pythonPath = pyEnv.pythonPath();
    const std::filesystem::path scriptPath = scriptsDir_ / "import_model.py";

    if (!std::filesystem::exists(pythonPath)) {
        setStatus("Venv Python not found — setup may have been incomplete.");
        appendLog("Not found: " + pythonPath.string());
        endRun(State::Failed);
        return;
    }
    if (!std::filesystem::exists(scriptPath)) {
        setStatus("import_model.py not found in scripts directory.");
        appendLog("Not found: " + scriptPath.string());
        appendLog("Scripts dir: " + scriptsDir_.string());
        endRun(State::Failed);
        return;
    }

    // An unfinished export whose source is unknown cannot be resumed (its
    // components may come from another checkpoint) and would leave stale
    // multi-GB files behind a plain re-export, so start from an empty directory.
    // planImport() only returns this for an unregistered directory with no
    // model.json; the model.json check is repeated here, and the managed
    // directory itself is never a target, before anything is deleted.
    if (plan.mode == import_plan::Mode::WipeAndFresh
        && !id.empty() && outDir != managedModelsDir_
        && !std::filesystem::exists(outDir / "model.json")) {
        appendLog("Unfinished export of unknown origin in " + outDir.string()
                  + " - removing it and starting over.");
        std::filesystem::remove_all(outDir);
    }
    // A staging directory left by the re-import of another file. Never the
    // model's own directory: staged() says exportDir is not outDir.
    if (plan.staged() && plan.wipeExportDir
        && exportDir != managedModelsDir_ && exportDir != controlnetDir_) {
        appendLog("Removing the unfinished import of another file in " + exportDir.string());
        std::filesystem::remove_all(exportDir);
    }
    const bool resumeExport = plan.resume;

    std::vector<std::string> args = {
        pythonPath.string(), scriptPath.string(),
        "--input",  path.string(),
        "--output", exportDir.string(),
        "--arch",   archOverride,
    };
    if (isControlNet) {
        args.push_back("--kind");
        args.push_back("controlnet");
    }
    if (resumeExport) {
        args.push_back("--resume");
        // The dialog shows one line at a time and this one is replaced at once:
        // it is also written to the app's log and to export.log (below).
        appendLog(kResumeLine);
        Logger::info(std::string("Import: ") + kResumeLine);
    }

    // Open a persistent log file so the full output survives past the modal's
    // visible line limit. Written to the output directory so it stays with the model.
    std::filesystem::create_directories(exportDir);
    // Record which checkpoint this directory belongs to before any component is
    // written, so an interrupted export can be recognised (or refused) next time.
    import_plan::writeFingerprint(exportDir, sourceFp).orThrow();
    const std::filesystem::path exportLogPath = exportDir / "export.log";
    {
        std::lock_guard lk(dataMutex_);
        exportLogPath_ = exportLogPath;
    }
    std::ofstream exportLog(exportLogPath, std::ios::app);

    // Log the full command
    std::string cmdDisplay;
    for (const auto& a : args) cmdDisplay += a + " ";
    appendLog("$ " + cmdDisplay);
    appendLog("Log: " + exportLogPath.string());
    if (exportLog) {
        exportLog << import_plan::runHeader(localDateTime(), path.filename().string(),
                                            plan.resume) << "\n";
        if (resumeExport) exportLog << kResumeLine << "\n";
        exportLog << "$ " << cmdDisplay << "\n";
        exportLog.flush();
    }

    // What to show if the script fails: its own ERROR: message when it printed
    // one, otherwise the last thing it said (the final line of a traceback is
    // the exception itself).
    std::string scriptError;
    std::string lastOutputLine;

    // cancel() gets the process the moment it exists, so it can kill it at once
    // (the flag alone is only seen between output lines). runToCompletion()
    // waits for the process in every case: after a cancel nothing is still
    // writing into the export folder when the state says Cancelled, and the
    // same file imported again at once plans on a folder that no longer moves.
    const RunControl control = task_.control();
    const auto onLine = [&](const std::string& line) {
        if (exportLog) { exportLog << line << "\n"; exportLog.flush(); }

        const script_protocol::Line parsed = script_protocol::parse(line);
        // Where the script is: not a line of the log display.
        if (parsed.kind == script_protocol::Kind::Progress) {
            switch (import_plan::scriptStepOf(parsed.rest)) {
            case import_plan::ScriptStep::Analyzing:
                setStatus("Analyzing…");
                break;
            case import_plan::ScriptStep::Exporting:
                setStatus(isControlNet ? "Exporting…" : "Converting…");
                break;
            case import_plan::ScriptStep::Validating:
                state_ = State::Validating;
                setStatus("Validating output…");
                break;
            case import_plan::ScriptStep::Verifying:
                state_ = State::Verifying;
                setStatus("Verifying model runs correctly…");
                break;
            case import_plan::ScriptStep::Other:
                break;
            }
            return;
        }
        // The checks of the model, one a line (status:name:detail).
        if (parsed.kind == script_protocol::Kind::Verify) {
            recordVerify(std::string(parsed.rest));
            return;
        }
        if (parsed.kind == script_protocol::Kind::Error) {
            scriptError = parsed.rest;
            setStatus(scriptError);
        }
        if (line.find_first_not_of(" \t\r") != std::string::npos) lastOutputLine = line;

        // Advance the export sub-progress bar on "N/M" component lines. A
        // ControlNet is one component: "1/1" would fill the bar at the start.
        if (state_.load() == State::Exporting && !isControlNet)
            parseExportStep(line);

        appendLog(line);
    };
    RunReport report;
    const int exitCode = runToCompletion(args, onLine, control, scriptsDir_, &report);

    if (!report.started && !task_.cancelRequested()) {
        setStatus("Failed to launch Python (error " + std::to_string(report.launchError) + ").");
        appendLog("Launch failed — error " + std::to_string(report.launchError));
        endRun(State::Failed);
        return;
    }

    if (task_.cancelRequested()) { endRun(State::Cancelled); return; }
    if (exitCode != 0) {
        // The reason, not only the exit code: "Import failed (exit 1)" alone
        // sent the user to export.log for every failure, and it used to replace
        // the script's own ERROR: message.
        const std::string& reason = !scriptError.empty() ? scriptError : lastOutputLine;
        std::string msg = "Import failed (exit " + std::to_string(exitCode) + ")";
        msg += reason.empty() ? "." : ": " + reason;
        setStatus(msg);
        appendLog("Full log: " + exportLogPath.string());
        endRun(State::Failed);
        return;
    }

    // A re-import: the complete new export takes the place of the model. The
    // model may be loaded, and a generation may be running with it: the guard
    // waits for the run and unloads it, so no file of the old directory is open.
    // A new ControlNet is staged too: its folder appears only when complete,
    // and nothing can have it open, so it is moved in without the guard.
    // Said in the final status: the lines about it in the log are each followed
    // at once by another, and the dialog shows the last line only (QA pass 14).
    bool replaced = false;
    if (plan.staged()) {
        const bool  replaces = plan.mode == import_plan::Mode::Reimport;
        const char* what     = isControlNet ? "ControlNet" : "model";
        exportLog.close();   // it is inside the directory that is about to move
        // The guard runs the install when no run has the model: its result
        // comes out through `installed`. A guard that did not run it, or that
        // threw, has changed nothing.
        import_plan::Installed installed{import_plan::Installed::State::Unchanged,
                                         "the replacement was not run", {}};
        bool ran = false;
        try {
            const auto install = [&] {
                installed = import_plan::installStaged(outDir, exportDir);
                ran       = true;
            };
            if (replaces) {
                setStatus(std::string("Replacing the ") + what + "…");
                appendLog(std::string("Export complete - replacing the ") + what
                          + " (waits for a running generation).");
                if (replaceGuard_) replaceGuard_(install); else install();
            } else {
                install();
            }
        } catch (const std::exception& e) {
            // The guard's own failure. An install that ran keeps what it said:
            // the model is where it says.
            if (!ran) installed = {import_plan::Installed::State::Unchanged, e.what(), {}};
            else      appendLog(std::string("After the replacement: ") + e.what());
        }
        if (installed.state == import_plan::Installed::State::LeftAside) {
            // The one case where the model is not where it was.
            setStatus(std::string("The new export could not replace the ") + what + ": " + installed.why
                      + ". The " + what + " is whole in " + installed.heldIn.string()
                      + " and is put back when the app starts again.");
            appendLog(std::string("The ") + what + " is in: " + installed.heldIn.string());
            endRun(State::Failed);
            return;
        }
        if (!installed.done()) {
            setStatus(!replaces
                ? "The export is complete but could not be moved to " + outDir.string()
                      + ": " + installed.why + ". Import the same file again to retry (the "
                      "export is kept and not redone)."
                : std::string("The new export is complete but could not replace the ") + what
                      + ": " + installed.why + ". The " + what + " is unchanged; import the "
                      "same file again to retry (the export is kept and not redone).");
            appendLog("New export kept in: " + exportDir.string());
            endRun(State::Failed);
            return;
        }
        replaced = replaces;
        std::lock_guard lk(dataMutex_);
        exportLogPath_ = outDir / "export.log";
    }

    // A ControlNet is not a model of the list: Create sees its
    // folder by itself (it watches the ControlNet folder).
    if (isControlNet) Logger::info("Imported ControlNet: " + id + " in " + outDir.string());
    else if (!registerModel(id, outDir)) return;
    state_ = State::Done;
    setStatus("Import complete: " + id + (replaced ? " (replaced the existing one)" : ""));
    appendLog(std::string(isControlNet ? "ControlNet" : "Model") + " ready at: " + outDir.string());
}
