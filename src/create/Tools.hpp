#pragma once
// The tools beside the image of Create, one of them in hand, and the image
// the runs start from (edit::Session), which Paint needs: what the mouse does
// on the image, what the row above it offers, and what Generate is then.
// Headless: the window only shows it (window::ImageTools). A tool joins the
// table when it is built.
#include "../edit/EditSession.hpp"

#include <filesystem>
#include <string>
#include <string_view>

namespace create {

// Select: the image is looked at, and the mouse changes nothing on it.
// Paint: the mouse paints the area to redraw on the image the runs start from.
enum class Tool { Select, Paint };

struct ToolSpec {
    Tool             tool;
    std::string_view id;   // its command is create.<id>
};
inline constexpr ToolSpec kTools[] = {
    {Tool::Select, "select"},
    {Tool::Paint, "paint"},
};

constexpr std::string_view idOf(Tool tool) {
    for (const ToolSpec& spec : kTools)
        if (spec.tool == tool) return spec.id;
    return {};
}

class Toolbox {
public:
    Tool tool() const { return tool_; }
    const edit::Session& edit() const { return edit_; }
    // For what belongs to the source (the strength, the mask, the brush). The
    // source itself changes by the functions below alone: a tool that needs
    // one is not in hand without it.
    edit::Session& edit() { return edit_; }

    // Select is put in hand; what is painted stays, and counts in the runs.
    void select() { tool_ = Tool::Select; }
    // Paint is put in hand, on the image shown, which becomes the source; an
    // area painted on another one is not lost by it: that source stays. With
    // it in hand already nothing changes.
    void paint(const std::string& shown, imagesize::Size size);
    // The image shown becomes the source, with the tool in hand.
    void redraw(const std::string& shown, imagesize::Size size);

    // The ways out: no source, and Select in hand.
    void stop();
    bool imageDeleted(const std::filesystem::path& deleted);
    bool modelCannotEdit();

    // The mouse paints on the image shown: Paint is in hand, and it is the
    // source.
    bool paintsOn(const std::string& shown) const {
        return tool_ == Tool::Paint && edit_.active() && shown == edit_.source();
    }

    // What Generate is called now; and why it cannot be pressed for the tool
    // in hand, "" when it can: with Paint and nothing painted the whole image
    // would be redrawn, which is not what was begun.
    std::string runName() const;
    std::string whyNotRun() const;

private:
    void start(const std::string& image, imagesize::Size size);

    Tool          tool_ = Tool::Select;
    edit::Session edit_;
};

}  // namespace create
