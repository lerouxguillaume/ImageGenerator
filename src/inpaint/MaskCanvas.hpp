#pragma once
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <utility>
#include <vector>

// The mask being painted in the window: a grey image, 255 = regenerate, 0 =
// keep. No drawing library: the result panel paints into it and shows it, the
// controller hands it to the generation.
namespace inpaint {

class MaskCanvas {
public:
    // Size of the canvas for an image of that size: the image's own, or the
    // image scaled down so that its longer side is `maxSide`. The pipeline
    // resizes the mask to the size of the run anyway.
    static std::pair<int, int> sizeFor(int imageW, int imageH, int maxSide = 1024);

    // A new, unpainted canvas of that size (0 x 0: no canvas).
    void reset(int w, int h);
    // Everything back to "keep"; one undo() takes it back.
    void clear();

    // A brush stroke from one point to another (the same point twice: a dot),
    // in canvas pixels; `paint` false erases. Points outside the canvas are
    // fine: the part of the stroke that is inside is drawn. The columns from
    // `endX` on are left as they are (the part of the image the window hides).
    void stroke(float x0, float y0, float x1, float y1, float radius, bool paint,
                int endX = std::numeric_limits<int>::max());

    // What follows, to the next one, is one stroke of the hand: one undo()
    // takes it back, though it was drawn in many parts. Nothing is kept of one
    // that changes nothing, nor of a stroke() before the first of these.
    void beginStroke() { begun_ = true; }
    // The canvas as it was before the last stroke kept (or clear()), the
    // kUndoMost last ones. False: none is left.
    bool undo();
    bool canUndo() const { return !past_.empty(); }
    static constexpr std::size_t kUndoMost = 20;

    int  width() const { return w_; }
    int  height() const { return h_; }
    bool hasCanvas() const { return w_ > 0 && h_ > 0; }
    // True when nothing is painted.
    bool empty() const { return painted_ == 0; }
    const std::vector<std::uint8_t>& grey() const { return grey_; }
    // Changes at every change of the content, so a view knows when to redraw.
    unsigned revision() const { return revision_; }

private:
    int w_ = 0, h_ = 0;
    std::vector<std::uint8_t> grey_;
    std::size_t painted_  = 0;   // number of pixels at 255
    unsigned    revision_ = 0;

    struct Past {
        std::vector<std::uint8_t> grey;
        std::size_t               painted = 0;
    };
    void keep(Past past);
    std::deque<Past> past_;            // the last one last; at most 1 MB each (sizeFor)
    bool             begun_ = false;   // the next change is the first of a stroke
};

} // namespace inpaint
