#pragma once
// The tools beside the image of Create, one of them in hand, and the image
// the runs start from (edit::Session), which Paint and Extend need: what the mouse does
// on the image, what the row above it offers, and what Generate is then.
// Headless: the window only shows it (window::ImageTools). A tool joins the
// table when it is built.
#include "../edit/EditSession.hpp"

#include <filesystem>
#include <string>
#include <string_view>

namespace create {

// None: the image is looked at, with its toolbar, and the mouse changes nothing
// on it. It is how Create starts; the tool in hand, pressed again, is put down.
// Paint: the mouse paints the area to redraw on the image the runs start from.
// Extend: that image gets more room on the sides chosen, which a run draws.
// Guide: a picture is read as a pose, edges or depth, which the run follows
// (controlnet::CardState holds it); it needs no image to start from.
// Regions: boxes are drawn on what a run will make, each with a text of its
// own (region::Boxes holds them); it needs no image either.
enum class Tool { None, Paint, Extend, Guide, Regions };

struct ToolSpec {
    Tool             tool;
    std::string_view id;   // its command is create.<id>
};
inline constexpr ToolSpec kTools[] = {
    {Tool::Paint, "paint"},
    {Tool::Extend, "extend"},
    {Tool::Guide, "guide"},
    {Tool::Regions, "regions"},
};

// "" for none.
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

    // No tool is in hand. Paint or Extend put down, for this or for a tool that
    // needs no source, lets go a source it took itself when nothing was done on
    // it: a tool taken by mistake leaves nothing behind. A source asked for by
    // redraw() stays. What is painted and the sides to extend stay, and
    // count in the runs.
    void putDown() { leaveFor(Tool::None); }
    // Paint is put in hand, on the image shown, which becomes the source; an
    // area painted on another one, or its sides to extend, are not lost by it:
    // that source stays. With it in hand already nothing changes.
    void paint(const std::string& shown, imagesize::Size size);
    // Extend is put in hand, on the image Paint would take.
    void extend(const std::string& shown, imagesize::Size size);
    // Guide is put in hand, whatever is shown.
    void guide() { leaveFor(Tool::Guide); }
    // So is Regions.
    void regions() { leaveFor(Tool::Regions); }
    // An image is to be looked at (a run was asked, or one was picked): Guide,
    // whose picture is in its place, is put down. The guide stays on.
    bool lookAtImage();
    // The image shown becomes the source, with the tool in hand.
    void redraw(const std::string& shown, imagesize::Size size);

    // The ways out: no source, and no tool in hand, but for Guide and
    // Regions, which need none.
    void stop();
    bool imageDeleted(const std::filesystem::path& deleted);
    bool modelCannotEdit();
    // The selected model has one size: no side to extend, and Extend is not in
    // hand; the source stays. True when there was one of the two.
    bool modelCannotExtend();

    // The mouse paints on the image shown: Paint is in hand. It is the source,
    // or a result, which becomes the source at the first stroke on it (QA pass
    // 42: painting did nothing on the result of a run).
    bool paintsOn(const std::string& shown) const {
        return tool_ == Tool::Paint && edit_.active() && !shown.empty();
    }
    // A stroke starts on the image shown. On another one than the source the
    // painting goes on from it (edit::Session::goOn); a stroke that erases has
    // nothing to erase there, and leaves the source and its area as they are.
    // False: there is no stroke.
    bool beginStroke(const std::string& shown, imagesize::Size size, bool erases);

    // What Generate is called now; and why it cannot be pressed for the tool
    // in hand, "" when it can: with Paint and nothing painted the whole image
    // would be redrawn, which is not what was begun; nor with Extend and no
    // side. Nor does a side fit on an image as large as the family takes.
    std::string runName() const;
    std::string whyNotRun(ModelType family) const;

private:
    void start(const std::string& image, imagesize::Size size);
    void dropTool() { if (tool_ == Tool::Paint || tool_ == Tool::Extend) tool_ = Tool::None; }
    void take(Tool tool, const std::string& shown, imagesize::Size size);
    void leaveFor(Tool tool);

    Tool          tool_ = Tool::None;
    edit::Session edit_;
    bool          took_ = false;   // the source came with Paint or Extend, not by redraw()
};

}  // namespace create
