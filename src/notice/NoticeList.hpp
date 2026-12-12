#pragma once
// The notices of the window's frame: what a job or a command has to say once
// it is over, shown by the frame and by no screen of its own (roadmap_ui.md,
// "One notice model"). The rules are here, without a window: an error stays
// until it is closed, something done leaves by itself, and a notice that is
// already shown is not shown twice. Covered by domain_tests.
#include <chrono>
#include <optional>
#include <string>
#include <vector>

namespace notice {

enum class Kind {
    Done,    // something was done, or done with a remark: leaves after kDoneStays
    Error,   // something failed or could not be done: stays until closed
};

struct Notice {
    int         id = 0;   // its own for the list's life, never given twice
    Kind        kind = Kind::Done;
    std::string title;
    std::string text;
};

class List {
public:
    using Clock = std::chrono::steady_clock;
    // How long a Done notice is shown.
    static constexpr std::chrono::seconds kDoneStays{6};

    // Adds a notice and returns its id. One with the same kind, title and
    // text that is still shown is kept in its place (a Done one with its time
    // counted again from `now`) and its id returned: a failure repeated by a
    // second click is one card, not two.
    int post(Kind kind, std::string title, std::string text, Clock::time_point now);

    // The close button of a notice. False when it is no longer there.
    bool close(int id);

    // Removes the Done notices whose time is over at `now`. True when one left.
    bool expire(Clock::time_point now);

    // When the next Done notice leaves; nothing when none is shown.
    std::optional<Clock::time_point> nextExpiry() const;

    // Oldest first.
    const std::vector<Notice>& shown() const { return notices_; }

private:
    std::vector<Notice>            notices_;
    std::vector<Clock::time_point> leavesAt_;   // beside notices_; unused for an Error
    int                            lastId_ = 0;
};

}  // namespace notice
