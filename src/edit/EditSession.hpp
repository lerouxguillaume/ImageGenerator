#pragma once
// An Edit in the window: the image it starts from (the source), with what
// belongs to it: its size, how much may change (the strength), the mask
// painted on it with what that area starts from and its soft edge, the brush,
// the sides to extend. One owner, so that nothing of one source is left on the
// next: every change of the source goes through begin() or one of the ways
// out, and resets the rest there. Headless; the window draws it and gives the
// source and the extension to the run (jobbuilder::build).
#include "EditStart.hpp"
#include "../enum/enums.hpp"
#include "../inpaint/InpaintMask.hpp"
#include "../inpaint/MaskCanvas.hpp"
#include "../outpaint/OutpaintPlan.hpp"
#include "../size/ImageSize.hpp"

#include <cstdint>
#include <filesystem>
#include <string>

namespace edit {

// The strength the brush starts from when nothing is painted yet: a painted
// area is usually to be replaced, not retouched.
inline constexpr float kBrushStartStrength = 0.75f;

// The brush's diameter in hundredths of the image's shorter side (that of the
// window of before: a radius of 1 to 15 %, 4 % at first).
inline constexpr slider::Range kBrushRange{2.0, 30.0, 1.0};
inline constexpr double        kBrushStartSize = 8.0;

// What a side to extend adds, in pixels at the size of the run (that of the
// window of before).
inline constexpr slider::Range kExtendRange{64.0, 512.0, imagesize::kStep};
inline constexpr int           kExtendStart = 256;

inline constexpr int kAutoEdge = -1;

inline constexpr std::uint32_t kRecolourStart = 0x2040C0;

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
    // The painting goes on from another image (a result): it is the source,
    // with a canvas of its own and no side to extend; the brush, what the area
    // starts from, the soft edge and the strength stay as they were set, also a
    // strength of 1, which replaces a painted area whole.
    void goOn(const std::string& path, imagesize::Size size);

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
    inpaint::MaskCanvas&       mask() { return mask_; }   // the window paints into it
    bool painted() const { return !mask_.empty(); }
    void clearMask() { mask_.clear(); }
    // Painting starts on the source: the canvas is made at the first time, for
    // an image of its size (MaskCanvas::sizeFor), and with nothing painted the
    // strength goes up to kBrushStartStrength.
    void startPainting();

    // The brush: its diameter, in hundredths of the image's shorter side, and
    // whether it erases; its radius on the canvas.
    double brushSize() const { return brushSize_; }
    void   setBrushSize(double size);
    bool   erases() const { return erases_; }
    void   setErases(bool erases) { erases_ = erases; }
    float  brushRadius() const;

    // What the painted area starts from, the colour of a plain one, and the
    // soft edge in pixels (inpaint::featherRadiusFor; kAutoEdge: by the size).
    MaskFill      fill() const { return fill_; }
    void          setFill(MaskFill fill) { fill_ = fill; }
    std::uint32_t fillColour() const { return fillColour_; }
    void          setFillColour(std::uint32_t colour) { fillColour_ = colour; }
    int           softEdge() const { return softEdge_; }
    void          setSoftEdge(int pixels);
    // The colour Recolour gives the painted area (no model runs: neither the
    // strength nor the fill has a part in it).
    std::uint32_t recolour() const { return recolour_; }
    void          setRecolour(std::uint32_t colour) { recolour_ = colour; }
    // Noise at a strength that leaves grain of it in the image.
    bool          noiseStays() const;

    // ── The sides to extend ───────────────────────────────────────────────────
    const outpaint::Sides& extend() const { return extend_; }
    // A side's button (0 left, 1 top, 2 right, 3 bottom): on at the amount, or
    // off. The first side turned on takes the strength up to
    // outpaint::kStartStrength.
    void toggleExtend(int side);
    // What each side that is on adds, and the next one will: a whole step of
    // kExtendRange, as a run would round it (outpaint::plan).
    int  extendAmount() const { return extendAmount_; }
    void setExtendAmount(double amount);
    // No side is on; the amount stays.
    void clearExtend() { extend_ = {}; }

private:
    void reset();

    std::string         source_;
    imagesize::Size     sourceSize_;
    float               strength_ = kStartStrength;
    inpaint::MaskCanvas mask_;
    double              brushSize_  = kBrushStartSize;
    bool                erases_     = false;
    MaskFill            fill_       = MaskFill::Original;
    std::uint32_t       fillColour_ = inpaint::kDefaultFillColour;
    int                 softEdge_   = kAutoEdge;
    std::uint32_t       recolour_   = kRecolourStart;
    outpaint::Sides     extend_;
    int                 extendAmount_ = kExtendStart;
};

} // namespace edit
