#include "LoraTrainer.hpp"

#include "EpochSheet.hpp"
#include "TrainHistory.hpp"

#include "import/PythonEnvManager.hpp"
#include "platform/Subprocess.hpp"

#include <chrono>
#include <ctime>
#include <fstream>
#include <optional>
#include <utility>

namespace fs = std::filesystem;
using State = LoraTrainer::State;

namespace {

bool writeText(const fs::path& file, const std::string& text) {
    std::ofstream f(file, std::ios::binary | std::ios::trunc);
    f.write(text.data(), static_cast<std::streamsize>(text.size()));
    return static_cast<bool>(f.flush());
}

} // namespace

LoraTrainer::LoraTrainer(fs::path scriptsDir, fs::path venvBaseDir)
    : scriptsDir_(std::move(scriptsDir)), venvBaseDir_(std::move(venvBaseDir)) {}

LoraTrainer::~LoraTrainer() {
    cancel();
    if (thread_.joinable()) thread_.join();
}

bool LoraTrainer::isRunning() const {
    const State s = state_.load();
    return s == State::Preparing || s == State::Loading || s == State::Caching || s == State::Training;
}

bool LoraTrainer::start(train::TrainRequest request) {
    if (isRunning()) return false;
    if (thread_.joinable()) thread_.join();   // the run before has ended

    cancelRequested_ = false;
    step_  = 0;
    total_ = 0;
    {
        std::lock_guard lock(mutex_);
        status_ = "Starting...";
        saved_.clear();
        log_.clear();
        result_.clear();
        logFile_ = train::trainLogFile(request.loraDir, request.settings.name);
    }
    state_  = State::Preparing;
    thread_ = std::jthread([this, request = std::move(request)] {
        try {
            run(request);
        } catch (const std::exception& e) {
            fail(e.what());
        } catch (...) {
            fail("unknown error");
        }
    });
    return true;
}

void LoraTrainer::cancel() {
    cancelRequested_ = true;
    std::lock_guard lock(activeMutex_);
    if (active_) active_->kill();
}

std::string LoraTrainer::status() const {
    std::lock_guard lock(mutex_);
    return status_;
}
std::vector<std::string> LoraTrainer::savedFiles() const {
    std::lock_guard lock(mutex_);
    return saved_;
}
std::vector<std::string> LoraTrainer::logLines() const {
    std::lock_guard lock(mutex_);
    return log_;
}
fs::path LoraTrainer::resultFile() const {
    std::lock_guard lock(mutex_);
    return result_;
}
fs::path LoraTrainer::logFile() const {
    std::lock_guard lock(mutex_);
    return logFile_;
}

void LoraTrainer::setStatus(const std::string& text) {
    std::lock_guard lock(mutex_);
    status_ = text;
}

void LoraTrainer::appendLog(const std::string& line) {
    std::lock_guard lock(mutex_);
    if (log_.size() >= kMaxLogLines) log_.erase(log_.begin());
    log_.push_back(line);
}

void LoraTrainer::fail(const std::string& text) {
    setStatus(text);
    appendLog(text);
    state_ = State::Failed;
}

void LoraTrainer::run(const train::TrainRequest& request) {
    const std::string& name = request.settings.name;
    // What the run says of itself (run.json): written once its folder is
    // there, and again at each way out after that.
    train::RunRecord record   = train::recordOf(request, train::timeText(std::time(nullptr)));
    bool             recorded = false;
    const auto       begun    = std::chrono::steady_clock::now();
    const auto ended = [&](train::RunOutcome outcome) {
        if (!recorded) return;
        record.outcome   = outcome;
        record.stepsMade = step_.load();
        record.seconds   = static_cast<int>(std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::steady_clock::now() - begun).count());
        train::writeRunRecord(request.loraDir, name, record);
    };
    const auto cancelled = [&] {
        ended(train::RunOutcome::Stopped);
        setStatus("Cancelled.");
        state_ = State::Cancelled;
    };
    const auto fail = [&](const std::string& text) {
        ended(train::RunOutcome::Failed);
        this->fail(text);
    };
    // cancel() gets the process the moment it exists, so it can kill it at
    // once: the flag alone is only seen between output lines.
    RunControl control;
    control.cancel    = &cancelRequested_;
    control.onProcess = [this](const std::shared_ptr<Subprocess>& sub) {
        std::lock_guard lock(activeMutex_);
        active_ = sub;
        if (sub && cancelRequested_) sub->kill();
    };

    // 1. The Python environment ───────────────────────────────────────────────
    // Held until the script has ended: a change of the packages (Settings) or
    // an import must not run under a training. One that is running is waited for.
    std::optional<PythonEnvUse> envUse = PythonEnvUse::tryAcquire();
    if (!envUse) {
        setStatus("Waiting for the Python environment (an import or a change of the packages is running)...");
        envUse = PythonEnvUse::acquire(cancelRequested_);
        if (!envUse) return cancelled();
    }
    setStatus("Checking the Python environment...");
    PythonEnvManager env(venvBaseDir_, scriptsDir_ / "requirements_import.txt");
    if (env.wantedState() != pyenv::State::Cuda)
        return fail("The training needs the CUDA Python packages (Settings, \"Python packages\").");
    if (!env.isReady()) {
        // The CUDA state was asked for and is not whole (a change left half-way,
        // new pins): finished here, as an import would.
        setStatus("Finishing the change of the Python packages...");
        const bool ok = env.setup([this](const std::string& line) {
            if (!line.empty()) appendLog(line);
        }, control);
        if (cancelRequested_) return cancelled();
        if (!ok) return fail("The Python environment could not be set up (see python_env_setup.log).");
    }

    // 2. The run's folder ─────────────────────────────────────────────────────
    const fs::path folder = train::epochsFolder(request.loraDir, name);
    std::error_code ec;
    fs::create_directories(folder, ec);
    if (ec) return fail("Could not make the folder " + folder.string() + ": " + ec.message());
    // The training of that name before: its files, which this run writes anew
    // one by one, and the sheet made of them. Whoever starts a run under a
    // name that is taken has asked first (CheckReport::replaces).
    train::removeSheet(request.loraDir, name);
    train::removeEpochFiles(request.loraDir, name);
    if (!writeText(train::imageListFile(request.loraDir, name), train::imageListText(request.images)))
        return fail("Could not write " + train::imageListFile(request.loraDir, name).string());
    // The record of a training of that name before goes with its files: this
    // one's takes its place, or none does.
    fs::remove(train::runRecordFile(request.loraDir, name), ec);
    recorded = train::writeRunRecord(request.loraDir, name, record);
    if (!recorded) appendLog("The run's record could not be written: " + train::runRecordFile(request.loraDir, name).string());

    std::vector<std::string> args{env.pythonPath().string()};
    for (std::string& arg : train::scriptArguments(request, scriptsDir_ / "train_lora.py"))
        args.push_back(std::move(arg));

    std::ofstream log(train::trainLogFile(request.loraDir, name), std::ios::trunc);
    {
        std::string command = "$";
        for (const std::string& arg : args) command += " " + arg;
        log << command << "\n";
        log.flush();
    }

    // 3. The script ───────────────────────────────────────────────────────────
    std::string scriptError;
    std::string lastLine;
    bool        done = false;
    const auto onLine = [&](const std::string& raw) {
        if (log) { log << raw << "\n"; log.flush(); }
        using Kind = train::OutputLine::Kind;
        const train::OutputLine line = train::parseOutputLine(raw);
        switch (line.kind) {
        case Kind::Loading:
            state_ = State::Loading;
            setStatus("Loading the model...");
            return;
        case Kind::Caching:
            state_ = State::Caching;
            setStatus("Encoding the captions and the images...");
            return;
        case Kind::Training:
            step_  = line.step;
            total_ = line.total;
            if (state_.load() != State::Training) {
                state_ = State::Training;
                setStatus("Training...");
            }
            return;
        case Kind::Saved: {
            std::lock_guard lock(mutex_);
            saved_.push_back(line.text);
            return;
        }
        case Kind::Done:
            done = true;
            return;
        case Kind::Progress:
            return;
        case Kind::Error:
            scriptError = line.text;
            break;
        case Kind::Text:
            break;
        }
        if (raw.find_first_not_of(" \t\r") != std::string::npos) lastLine = raw;
        appendLog(raw);
    };
    RunReport report;
    const int exitCode = runToCompletion(args, onLine, control, scriptsDir_, &report);

    if (cancelRequested_) return cancelled();
    if (!report.started)
        return fail("Failed to launch Python (error " + std::to_string(report.launchError) + ").");
    if (exitCode != 0 || !done) {
        // The reason, not only the exit code: the script's own ERROR: line when
        // it printed one, otherwise the last thing it said.
        const std::string& reason = !scriptError.empty() ? scriptError : lastLine;
        std::string text = exitCode != 0 ? "The training failed (exit " + std::to_string(exitCode) + ")"
                                         : "The training ended without saying it was done";
        text += reason.empty() ? "." : ": " + reason;
        return fail(text);
    }

    // 4. The LoRA of the list: a copy of the last epoch, under another name
    // first so that the LoRA folder never lists half a file.
    const fs::path last   = train::runOutputFile(request.loraDir, name);
    const fs::path result = train::loraFile(request.loraDir, name);
    fs::path       partial = result;
    partial += ".partial";
    fs::copy_file(last, partial, fs::copy_options::overwrite_existing, ec);
    if (!ec) fs::rename(partial, result, ec);
    if (ec) {
        std::error_code ignored;
        fs::remove(partial, ignored);
        return fail("The training ended, but its file could not be put in the LoRA folder: " + ec.message()
                    + " (it is in " + folder.string() + ")");
    }
    {
        std::lock_guard lock(mutex_);
        result_ = result;
    }
    ended(train::RunOutcome::Done);
    setStatus("Done: " + result.filename().string());
    state_ = State::Done;
}
