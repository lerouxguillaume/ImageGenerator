#pragma once
#include "TrainRun.hpp"

#include <atomic>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

class Subprocess;

// One LoRA training: scripts/train_lora.py run in the import's Python
// environment on a thread of its own, its progress read line by line, and a
// cancel that kills it at once. Built like ModelImporter. No SFML: covered by
// domain_tests with a stand-in Python. The files of a run are in TrainRun.hpp.
//
// It does not give back the app's loaded models: its owner does, before
// start(), since the card is the same.
class LoraTrainer {
public:
    enum class State {
        Idle,
        Preparing,   // the Python environment: waited for, finished if a change was left half-way
        Loading,     // the script is loading the checkpoint
        Caching,     // it encodes the captions and the images
        Training,    // step() of total()
        Done,
        Failed,
        Cancelled,   // stopped by cancel(): not an error
    };

    LoraTrainer(std::filesystem::path scriptsDir, std::filesystem::path venvBaseDir);
    // Cancels a run that is going and waits for it.
    ~LoraTrainer();

    LoraTrainer(const LoraTrainer&)            = delete;
    LoraTrainer& operator=(const LoraTrainer&) = delete;

    // Starts the training on a thread of its own. false when one is running.
    bool start(train::TrainRequest request);
    // Kills the script at once. The epochs written so far stay in the run's
    // folder; the LoRA of the list is not touched.
    void cancel();

    State state() const { return state_.load(); }
    bool  isRunning() const;
    int   step() const { return step_.load(); }
    int   total() const { return total_.load(); }
    // What is going on, or what ended the run.
    std::string              status() const;
    // The files written so far, one per epoch, in order.
    std::vector<std::string> savedFiles() const;
    std::vector<std::string> logLines() const;   // the last kMaxLogLines
    // The LoRA of the list (train::loraFile). Only there in State::Done.
    std::filesystem::path    resultFile() const;
    std::filesystem::path    logFile() const;    // the script's whole output

    static constexpr std::size_t kMaxLogLines = 200;

private:
    void run(const train::TrainRequest& request);
    void setStatus(const std::string& text);
    void appendLog(const std::string& line);
    void fail(const std::string& text);

    std::filesystem::path scriptsDir_;
    std::filesystem::path venvBaseDir_;

    std::jthread       thread_;
    std::atomic<bool>  cancelRequested_{false};
    std::atomic<State> state_{State::Idle};
    std::atomic<int>   step_{0};
    std::atomic<int>   total_{0};

    mutable std::mutex       mutex_;
    std::string              status_;
    std::vector<std::string> saved_;
    std::vector<std::string> log_;
    std::filesystem::path    result_;
    std::filesystem::path    logFile_;

    std::shared_ptr<Subprocess> active_;
    std::mutex                  activeMutex_;
};
