#pragma once
// The boxes of the Regions tool of Create: up to kMaxRegions rectangles drawn,
// moved and sized on the image, with a text each, which a run takes as its
// regions (RegionPlan.hpp). Here what the mouse does to them, what a layout
// makes of them and why a run waits. Headless: the window shows it
// (window::RegionBoxes) and gives it the mouse's places as shares of the image.
#include "RegionPlan.hpp"

#include <string>
#include <vector>

namespace region {

// The smallest side of a box as it is drawn. A little over kMinSide: a side is
// the difference of two rounded numbers, and must not fall under what a run
// takes.
inline constexpr float kMinBoxSide = 0.06f;
// An edge let go nearer than that to the image's border is on it: a border a
// hair away would be softened for nothing.
inline constexpr float kSnap = 0.012f;

class Boxes {
public:
    // What a press at a place takes hold of.
    enum class Hold { Nothing, Inside, Left, Right, Top, Bottom, TopLeft, TopRight, BottomLeft, BottomRight };

    const std::vector<Region>& all() const { return boxes_; }
    bool empty() const { return boxes_.empty(); }
    bool full() const { return static_cast<int>(boxes_.size()) >= kMaxRegions; }
    // Which one is being worked on; -1: none.
    int  selected() const { return selected_; }

    // False: there is no such box.
    bool select(int index);
    bool remove(int index);
    void clear();
    // An image opened: its boxes in place of these; none is selected. Those
    // past kMaxRegions are left out.
    void put(std::vector<Region> boxes);
    bool setText(int index, const std::string& text);
    // The parts of a layout in place of the boxes. The texts follow their part
    // (withLayout) when the boxes are those of a layout, else they go in the
    // parts in their order; those past the parts are gone with their box.
    void setLayout(Layout layout);

    // ── The mouse ─────────────────────────────────────────────────────────────
    // Places are shares of the image; `nearX` and `nearY` how far from an edge
    // still takes it, in the same shares.
    Hold holdAt(float x, float y, float nearX, float nearY) const;
    // Takes the edge or the corner of the selected box, else the smallest box
    // that holds the place (it is selected, and moves), else a new one begins,
    // when there is room for one; nothing is selected then.
    void press(float x, float y, float nearX, float nearY);
    // True when a box changed.
    bool dragTo(float x, float y);
    // True when the box just drawn is a new one: its text is to be written.
    bool release();

    // Why a run waits: a box without a text; "" when none does.
    std::string whyNotRun() const;
    // What the boxes make of the time of a step ("About 1.5 times as long"),
    // for a run with (`guided`: the guidance is not 1) or without the negative
    // prompt's own pass; "" without a box.
    std::string costNote(bool guided) const;

private:
    Region* held() { return selected_ >= 0 ? &boxes_[static_cast<std::size_t>(selected_)] : nullptr; }

    std::vector<Region> boxes_;
    int                 selected_ = -1;
    // The last layout, with the text put aside by one of two parts.
    Card                card_;

    Hold   hold_    = Hold::Nothing;
    bool   drawing_ = false;    // a new box is being drawn; it is there once it is large enough
    bool   drawn_   = false;
    float  fromX_ = 0.0f, fromY_ = 0.0f;   // where the press was
    Region before_;                        // the box held, as it was then
};

}  // namespace region
