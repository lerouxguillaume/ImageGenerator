#pragma once
// The notices of the window's frame: what a job or a command has to say once
// it is over, shown by the frame and by no screen of its own (roadmap_ui.md,
// "One notice model"). The rules are here, without a window: an error stays
// until it is closed, something done leaves by itself, and a notice that is
// already shown is not shown twice. What was said is also kept, after its
// card has left or was closed: the record the Activity panel shows, with the
// errors nobody has seen yet counted on its button. Covered by domain_tests.
#include <chrono>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace notice {

enum class Kind {
    Done,    // something was done, or done with a remark: leaves after kDoneStays
    Error,   // something failed or could not be done: stays until closed
};

// What a notice offers beside its text: a command of the window's table, and
// the word on its button ("Undo"). None: an empty command.
struct Action {
    std::string command;
    std::string text;
    bool operator==(const Action&) const = default;
};

struct Notice {
    int         id = 0;   // its own for the list's life, never given twice
    Kind        kind = Kind::Done;
    std::string title;
    std::string text;
    Action      action;
};

// A notice as the record keeps it.
struct Kept {
    int         id = 0;   // its notice's
    Kind        kind = Kind::Done;
    std::string title;
    std::string text;
    std::chrono::system_clock::time_point at;   // when it was said, or said again
    bool        seen = false;                   // markSeen() came after it
    Action      action = {};                    // on the latest that offers it only
};

class List {
public:
    using Clock = std::chrono::steady_clock;
    using Wall  = std::chrono::system_clock;
    // How long a Done notice is shown.
    static constexpr std::chrono::seconds kDoneStays{6};
    // One that offers something (Undo): longer, to be read and reached (QA
    // pass 44 missed several Undos).
    static constexpr std::chrono::seconds kActionStays{12};
    // After the mouse leaves the notices, at least this before one leaves.
    static constexpr std::chrono::seconds kAfterHold{3};
    // How many notices the record keeps: the latest ones, until the app
    // closes.
    static constexpr std::size_t kKeptMax = 50;

    // Adds a notice and returns its id. One with the same kind, title, text
    // and action that is still shown is kept in its place (a Done one with its time
    // counted again from `now`) and its id returned: a failure repeated by a
    // second click is one card, not two. `at` is the time the record shows;
    // a notice said again is one entry of the record too, at its new time,
    // the latest of them and not seen.
    int post(Kind kind, std::string title, std::string text, Clock::time_point now, Wall::time_point at,
             Action action = {});

    // The close button of a notice. False when it is no longer there.
    bool close(int id);

    // Removes the Done notices whose time is over at `now`. True when one left.
    // None leaves while they are held.
    bool expire(Clock::time_point now);

    // The mouse is over the notices (`held`), or has left them at `now`: while
    // held none leaves, after it each has kAfterHold at least.
    void hold(bool held, Clock::time_point now);

    // When the next Done notice leaves; nothing when none is shown.
    std::optional<Clock::time_point> nextExpiry() const;

    // Oldest first.
    const std::vector<Notice>& shown() const { return notices_; }

    // The record, oldest first: closing a card or its time being over removes
    // nothing here. An action is offered by the latest entry that has it: Undo
    // takes back the last delete, which an older entry is not.
    const std::vector<Kept>& kept() const { return kept_; }
    // The errors of the record that came after the last markSeen().
    int unseenErrors() const;
    // The record was looked at. True when something was not seen before.
    bool markSeen();

private:
    void keep(const Notice& notice, Wall::time_point at);

    std::vector<Kept>              kept_;
    std::vector<Notice>            notices_;
    std::vector<Clock::time_point> leavesAt_;   // beside notices_; unused for an Error
    int                            lastId_ = 0;
    bool                           held_   = false;
};

}  // namespace notice
