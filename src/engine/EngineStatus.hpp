#pragma once
// What the window says of the engine's state, in words. Nothing while it is
// well or not started: a line while it starts, and what is said, with what
// it offers, once it is not started again.
#include "EngineClient.hpp"

#include <string>

namespace engine {

// The command that starts an unusable engine again (command::kCommands).
inline constexpr const char* kRetryCommand = "engine.retry";

struct Status {
    // A line among what runs now: its title and what it is doing. Empty
    // title: none.
    std::string title;
    std::string note;
    // An error to say once: its title and its text. Empty title: none.
    std::string failureTitle;
    std::string failureText;
    std::string retryText;   // the word on the button of kRetryCommand
    bool operator==(const Status&) const = default;
};

// `why`: Client::whyUnusable(), read when the state was told.
inline Status statusOf(State state, const std::string& why) {
    Status status;
    if (state == State::Starting) {
        status.title = "Image engine";
        status.note  = "Starting";
    } else if (state == State::Unusable) {
        status.failureTitle = "The image engine cannot be used";
        status.failureText  = why.empty() ? std::string("It could not be started. The log says more.") : why;
        status.retryText    = "Try again";
    }
    return status;
}

// Why a run is refused while the Python packages are being changed
// (sd::Pipeline::withEngineStopped).
inline constexpr const char* kWhyPaused =
    "The Python packages are being changed: an image can be made once that has ended.";

} // namespace engine
