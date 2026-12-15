#pragma once
// An Edit in the window: the image it starts from (the source), with what
// belongs to it: its size, how much may change (the strength), the mask
// painted on it, the brush, the sides to extend. One owner, so that nothing of one source is left on the
// next: every change of the source goes through begin() or one of the ways
// out, and resets the rest there. Headless; the window draws it and gives the
// source and the extension to the run (jobbuilder::build).
#include "EditStart.hpp"
#include "../inpaint/MaskCanvas.hpp"
#include "../outpaint/OutpaintPlan.hpp"
#include "../size/ImageSize.hpp"

#include <filesystem>
#include <string>

namespace edit {

// The strength the brush starts from when nothing is painted yet: a painted
// area is usually to be replaced, not retouched.
inline constexpr float kBrushStartStrength = 0.75f;

class Session {
public:
    bool               active() const { return !source_.empty(); }
    const std::string& source() const { return source_; }       // "" = no Edit
    imagesize::Size    sourceSize() const { return sourceSize_; }

    // "Edit" on an image. Another source than the current one: no mask, the
    // brush off, no side to extend. The same one again: nothing is lost.
    // From one source to another the strength stays (edit::startStrength of
    // it): who goes on from a result keeps what they set. An empty path
    // changes nothing.
    void begin(const std::string& path, imagesize::Size size);

    // How much may change, within kStrengthRange. Every Edit that follows
    // none starts at kStartStrength.
    float strength() const { return strength_; }
    void  setStrength(double strength);

    // The ways out, each leaving nothing of the source behind.
    void leave();   // the card's close button
    // An image file was deleted: out when it was the source, or when the
    // source is not on disk any more. True when the Edit was left.
    bool imageDeleted(const std::filesystem::path& deleted);
    // The selected model has no VAE encoder. True when an Edit was left.
    bool modelCannotEdit();

    // ── The mask ──────────────────────────────────────────────────────────────
    const inpaint::MaskCanvas& mask() const { return mask_; }
    inpaint::MaskCanvas&       mask() { return mask_; }   // the result panel paints into it
    bool painted() const { return !mask_.empty(); }
    void clearMask() { mask_.clear(); }
    bool brushOn() const { return brushOn_; }
    // The brush button. Turned on with nothing painted, the strength goes up to
    // kBrushStartStrength.
    void toggleBrush();

    // What the result panel shows: `path` the image on screen ("" when none is
    // loaded, or while the picture is still the one before). True when it is
    // the source: its mask is drawn and can be painted. The canvas is made at
    // the first time, for an image of that size (MaskCanvas::sizeFor).
    bool shown(const std::string& path, int imageW, int imageH);

    // ── The sides to extend ───────────────────────────────────────────────────
    const outpaint::Sides& extend() const { return extend_; }
    // A side's button (0 left, 1 top, 2 right, 3 bottom): on at `amount`
    // pixels, or off. The first side turned on takes the strength up to
    // outpaint::kStartStrength.
    void toggleExtend(int side, int amount);
    // The amount's slider: every side that is on takes it.
    void setExtendAmount(int amount);

private:
    void reset();

    std::string         source_;
    imagesize::Size     sourceSize_;
    float               strength_ = kStartStrength;
    inpaint::MaskCanvas mask_;
    bool                brushOn_ = false;
    outpaint::Sides     extend_;
};

} // namespace edit
