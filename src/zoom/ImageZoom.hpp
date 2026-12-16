#pragma once
// How far an image is zoomed and which place of it is looked at, for one or
// several images looked at together, each in a pane. Headless: a page gives
// the mouse and draws each image where of() says.
//
//  - The place is a share of the picture, and the zoom a factor of the size
//    at which the whole picture fits its pane: an image and its enlargement
//    stay lined up whatever their pixels.
//  - The place under the mouse stays under it when the wheel turns.
//  - Never smaller than whole, and no empty band beside a picture larger than
//    its pane.
namespace zoom {

struct Size {
    double w = 0.0;
    double h = 0.0;
};
struct Rect {
    double x = 0.0;
    double y = 0.0;
    double w = 0.0;
    double h = 0.0;
};

// The size at which the whole picture fits the pane; none without one.
Size fitted(Size picture, Size pane);
// The factor at which a pixel of the picture is one of the screen, which has
// `density` of them for one of the pane's.
double fullFactor(Size picture, Size pane, double density);

class Zoom {
public:
    static constexpr double kMost = 32.0;

    double factor() const { return factor_; }
    double x() const { return x_; }   // the place at the middle of the pane, 0 to 1
    double y() const { return y_; }
    bool   whole() const { return factor_ <= 1.0; }

    // `steps` notches of the wheel, over 0 to come nearer, with the mouse at
    // (px, py) of that picture's pane.
    void wheel(double steps, double px, double py, Size picture, Size pane);
    void drag(double dx, double dy, Size picture, Size pane);
    // Whole to `full` (fullFactor; twice the size for a picture that is
    // smaller than its pane, where it would change little or go the other
    // way), at that place; from any zoom, back to whole.
    void toggle(double px, double py, Size picture, Size pane, double full);
    void reset() { *this = Zoom(); }

    // Where the picture is drawn in its pane.
    Rect of(Size picture, Size pane) const;

private:
    void to(double factor, double px, double py, Size picture, Size pane);

    double factor_ = 1.0;
    double x_      = 0.5;
    double y_      = 0.5;
};

}  // namespace zoom
