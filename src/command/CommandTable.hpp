#pragma once
// The commands of the window: one table of every action it has, and the rule
// of a run. A button, the search of the top bar and the assistant all go
// through it (roadmap_ui.md, step 3): the window's Commands object is the one
// door, and this is what it reads. No Qt, no files: covered by domain_tests.
//
// A command's id is the name of the control that runs it, where it has one
// ("create.generate" is the Generate button's name for the assistant's hand).
// A new action of the window: one line here, what it does given to the
// window's Commands (WindowMain.cpp), and `command: "its.id"` on its button.
// These are not the commands of the command line (headless/CommandLine.hpp),
// which need no window and know nothing of what is on screen.
#include <span>
#include <string>
#include <string_view>

namespace command {

// The screen a command's control is on; Any: the frame, on every screen.
enum class Screen { Any, Create, Train, Library, Models, Settings };

// What a command is given with its id.
enum class Takes {
    Nothing,
    Typed,   // a text typed into its field: the typing is the command
    Value,   // a value handed over as it is: a file, the id of a notice
};

enum class Kind {
    Instant,
    Job,    // starts a job, which ends later
    Asks,   // deletes or trains: the assistant does not run it by itself
};

// Who asks for a run.
enum class Origin {
    User,        // the control itself, under the mouse or the keyboard
    Palette,     // the search of the top bar
    Assistant,   // shown: its screen first, its control lit, then the run
};

struct Spec {
    std::string_view id;
    std::string_view title;   // what it does, in a few words
    Screen           screen  = Screen::Any;
    Takes            takes   = Takes::Nothing;
    Kind             kind    = Kind::Instant;
    bool             control = true;   // a control of that name is on its screen
};

inline constexpr Spec kCommands[] = {
    {"create.generate", "Generate", Screen::Create, Takes::Nothing, Kind::Job},
    {"create.cancel", "Cancel the generation", Screen::Create},
    {"create.prompt", "Write the prompt", Screen::Create, Takes::Typed},
    {"create.negative", "Write what is not in the picture", Screen::Create, Takes::Typed},
    {"create.image", "Show an image file", Screen::Create, Takes::Value, Kind::Instant, false},
    {"nav.create", "Open Create"},
    {"nav.train", "Open Train"},
    {"nav.library", "Open the Library"},
    {"nav.models", "Open Models"},
    {"nav.settings", "Open Settings"},
    {"nav.assistant", "Show or hide the assistant"},
    {"assistant.hide", "Hide the assistant"},
    {"frame.activity", "Show or hide Activity"},
    {"activity.close", "Close Activity", Screen::Any, Takes::Nothing, Kind::Instant, false},
    {"notice.close", "Close a notice", Screen::Any, Takes::Value, Kind::Instant, false},
};

inline constexpr std::span<const Spec> all() { return kCommands; }

// The command of that id, null when there is none.
constexpr const Spec* find(std::string_view id) {
    for (const Spec& spec : kCommands)
        if (spec.id == id) return &spec;
    return nullptr;
}

constexpr std::string_view nameOf(Origin origin) {
    switch (origin) {
        case Origin::User:      return "user";
        case Origin::Palette:   return "palette";
        case Origin::Assistant: return "assistant";
    }
    return "";
}

// What a run is made of, in this order; or why there is none.
struct Plan {
    std::string refused;              // not empty: nothing happens, and this says why
    bool        showScreen = false;   // its screen is shown first
    bool        light      = false;   // its control is shown pressed and tagged, then it runs
    bool        type       = false;   // the value is typed into its field, and that is the run

    bool runs() const { return refused.empty(); }
};

// `whyNot`: why the command is not offered now, "" when it is. `screenShown`:
// its screen is the one shown (true for a command of the frame). `hasValue`:
// a value came with the id.
//
// A control under the user's hand is on screen already: nothing is shown or
// lit for it. From the search the screen is shown first, so that what the
// command did is seen. For the assistant the control is lit too.
Plan planOf(const Spec& spec, Origin origin, std::string_view whyNot, bool screenShown, bool hasValue);

}  // namespace command
