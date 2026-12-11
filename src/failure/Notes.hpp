#pragma once
// What a run that succeeded still has to tell the user: the image is saved,
// and something beside it was not done (its generation data could not be
// written). Not a failure: the run ends as done, and its notes go where a
// failure's text goes, the banner and the terminal.
//
// The code that runs is given a Notes (or none) and adds to it; the edge of
// the job or of the command takes them when the run returns. Thread-safe: the
// run is on a worker thread.
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace failure {

class Notes {
public:
    void add(std::string text) {
        std::lock_guard<std::mutex> lock(m_);
        texts_.push_back(std::move(text));
    }
    // The notes so far, which are then no longer held.
    std::vector<std::string> take() {
        std::lock_guard<std::mutex> lock(m_);
        return std::exchange(texts_, {});
    }

private:
    std::mutex               m_;
    std::vector<std::string> texts_;
};

} // namespace failure
