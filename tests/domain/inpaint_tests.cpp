#include "TestSupport.hpp"

#include "create/Tools.hpp"
#include "edit/EditSession.hpp"

#include "gallery/RecordSummary.hpp"
#include "headless/HeadlessArgs.hpp"
#include "sd/core/RecordParams.hpp"
#include "inpaint/InpaintMask.hpp"
#include "inpaint/MaskCanvas.hpp"
#include "outpaint/OutpaintPlan.hpp"
#include "colour/ColourPick.hpp"
#include "recolour/Recolour.hpp"
#include "text/TextEditBuffer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

// ── Noise generator ───────────────────────────────────────────────────────────
// Inpainting masks: soft edge outside the painted area, hard latent mask, the
// two blends.
void testInpaintMask() {
    CHECK(inpaint::featherRadius(512, 512) == 8);
    CHECK(inpaint::featherRadius(1024, 1024) == 16);
    CHECK(inpaint::featherRadius(1024, 512) == 8);
    CHECK(inpaint::featherRadius(64, 64) == 4);
    // A soft edge that was asked for: that number of pixels, 0 for a hard edge,
    // never more than the maximum; nothing asked = the width of the size.
    CHECK(inpaint::featherRadiusFor(1024, 1024, -1) == 16);
    CHECK(inpaint::featherRadiusFor(1024, 1024, 25) == 25);
    CHECK(inpaint::featherRadiusFor(1024, 1024, 0) == 0);
    CHECK(inpaint::featherRadiusFor(512, 512, 500) == inpaint::kMaxFeather);
    // On the command line and in the generation data.
    CHECK(headless::maskFeatherOf("25") == 25 && headless::maskFeatherOf("0") == 0);
    CHECK(throws([] { headless::maskFeatherOf("-1"); }));
    CHECK(throws([] { headless::maskFeatherOf("65"); }));
    CHECK(throws([] { headless::maskFeatherOf("12px"); }));
    {
        gallery::GenerationRecord r;
        r.img2img.enabled = true; r.img2img.inpaint = true; r.img2img.source = "a.png";
        CHECK(gallery::recordToJson(r).find("feather") == std::string::npos);   // not asked: not written
        GenerationParams p;
        p.maskFeather = 30;
        sd::applyRecord(r, p);
        CHECK(p.maskFeather == -1);
        r.img2img.feather = 25;
        const auto back = gallery::recordFromJson(gallery::recordToJson(r));
        CHECK(back && back->img2img.feather == 25);
        sd::applyRecord(*back, p);
        CHECK(p.maskFeather == 25);
        bool rowSaysIt = false;
        for (const auto& row : gallery::summarize(r, true))
            if (row.label == "SOURCE") rowSaysIt = row.value.find("inpainted, soft edge 25 px") != std::string::npos;
        CHECK(rowSaysIt);
    }

    // A 64x64 mask with a painted square from (24,24) to (39,39).
    const int w = 64, h = 64;
    std::vector<std::uint8_t> grey(static_cast<size_t>(w) * h, 0);
    for (int y = 24; y < 40; ++y)
        for (int x = 24; x < 40; ++x) grey[static_cast<size_t>(y) * w + x] = 255;
    grey[0] = 127;   // mid-grey and below: not painted
    const auto mask = inpaint::fromGrey(grey.data(), w, h);
    auto at = [&](const std::vector<float>& m, int x, int y) { return m[static_cast<size_t>(y) * w + x]; };
    CHECK(at(mask, 24, 24) == 1.0f && at(mask, 23, 24) == 0.0f && at(mask, 0, 0) == 0.0f);
    CHECK(!inpaint::isEmpty(mask));
    CHECK(inpaint::isEmpty(std::vector<float>(16, 0.0f)));

    // Soft edge of 4 px: the painted area stays at 1, the value falls outside
    // it over those 4 px, and is 0 beyond.
    const auto soft = inpaint::feather(mask, w, h, 4);
    bool paintedKept = true, monotone = true;
    for (int y = 24; y < 40; ++y)
        for (int x = 24; x < 40; ++x) paintedKept = paintedKept && at(soft, x, y) == 1.0f;
    CHECK(paintedKept);
    for (int x = 16; x < 24; ++x) monotone = monotone && at(soft, x, 32) <= at(soft, x + 1, 32);
    CHECK(monotone);
    CHECK(at(soft, 22, 32) > 0.0f && at(soft, 22, 32) < 1.0f);
    CHECK(at(soft, 19, 32) == 0.0f && at(soft, 44, 32) == 0.0f && at(soft, 32, 19) == 0.0f);
    bool inRange = true;
    for (float v : soft) inRange = inRange && v >= 0.0f && v <= 1.0f;
    CHECK(inRange);
    // No soft edge asked: the mask as it is. A mask painted to the border works.
    CHECK(inpaint::feather(mask, w, h, 0) == mask);
    const auto full = inpaint::feather(std::vector<float>(static_cast<size_t>(w) * h, 1.0f), w, h, 4);
    CHECK(std::all_of(full.begin(), full.end(), [](float v) { return v == 1.0f; }));

    // Latent mask: 8x8 cells, 1 where a pixel is painted, a part of 1 where only
    // the soft edge reaches. The square covers cells 3..4; its edge reaches cells
    // 2 and 5.
    const auto lat = inpaint::toLatent(soft, w, h);
    CHECK(lat.size() == 64);
    auto cell = [&](int cx, int cy) { return lat[static_cast<size_t>(cy) * 8 + cx]; };
    CHECK(cell(3, 3) == 1.0f && cell(4, 4) == 1.0f);
    CHECK(cell(2, 3) > 0.0f && cell(2, 3) < 1.0f && cell(5, 4) > 0.0f && cell(5, 4) < 1.0f);
    CHECK(std::abs(cell(2, 3) - cell(5, 4)) < 1e-4f);      // the same edge on both sides
    CHECK(cell(2, 2) < cell(2, 3));                        // a corner holds less of the edge
    // A hard edge: nothing between kept and regenerated.
    {
        const auto hard = inpaint::toLatent(mask, w, h);
        for (float v : hard) CHECK(v == 0.0f || v == 1.0f);
    }
    CHECK(cell(0, 0) == 0.0f && cell(7, 7) == 0.0f && cell(1, 3) == 0.0f && cell(6, 3) == 0.0f);

    // keepOutside: 2 channels of 4 cells, cells 1 and 2 are regenerated.
    {
        const std::vector<float> m{0, 1, 1, 0};
        std::vector<float> x{10, 11, 12, 13, 20, 21, 22, 23};
        const std::vector<float> src{1, 1, 1, 1, 2, 2, 2, 2};
        const std::vector<float> noise{0.5f, 0.5f, 0.5f, 0.5f, -1, -1, -1, -1};
        inpaint::keepOutside(x, src, noise, 2.0f, m, 2, 0.5f);
        CHECK((x == std::vector<float>{2, 11, 12, 2, 0, 21, 22, 0}));
        inpaint::keepOutside(x, src, noise, 0.0f, m, 2, 0.0f);   // last step: the source itself
        CHECK((x == std::vector<float>{1, 11, 12, 1, 2, 21, 22, 2}));
    }
    // A cell of the soft edge (0.3) is held while more than 30 % of the steps
    // remain, then left to the run; a regenerated cell is never held, a kept
    // one always is.
    {
        const std::vector<float> m{0.0f, 0.3f, 1.0f};
        const std::vector<float> src{1, 1, 1}, noise{1, 1, 1};
        std::vector<float> x{7, 7, 7};
        inpaint::keepOutside(x, src, noise, 2.0f, m, 1, 0.9f);
        CHECK((x == std::vector<float>{3, 3, 7}));
        x = {7, 7, 7};
        inpaint::keepOutside(x, src, noise, 2.0f, m, 1, 0.3f);    // still held at exactly 30 %
        CHECK((x == std::vector<float>{3, 3, 7}));
        x = {7, 7, 7};
        inpaint::keepOutside(x, src, noise, 2.0f, m, 1, 0.2f);
        CHECK((x == std::vector<float>{3, 7, 7}));
        x = {7, 7, 7};
        inpaint::keepOutside(x, src, noise, 0.0f, m, 1, 0.0f);    // the end: only the kept cell is the source
        CHECK((x == std::vector<float>{1, 7, 7}));
    }

    // pasteBack: 3 pixels of 3 channels; kept, half and half, regenerated.
    {
        std::vector<std::uint8_t> gen{200, 200, 200, 200, 100, 0, 9, 8, 7};
        const std::vector<std::uint8_t> src{10, 20, 30, 100, 200, 101, 1, 2, 3};
        inpaint::pasteBack(gen.data(), src.data(), {0.0f, 0.5f, 1.0f}, 3, 1, 3);
        CHECK((gen == std::vector<std::uint8_t>{10, 20, 30, 150, 150, 51, 9, 8, 7}));
    }
}

// Inpainting: the painted area filled from the colours around it.
void testMaskFill() {
    const int w = 32, h = 24;
    const auto at = [&](int x, int y) { return static_cast<size_t>(y) * w + x; };
    std::vector<float> mask(static_cast<size_t>(w) * h, 0.0f);
    for (int y = 6; y < 18; ++y)
        for (int x = 10; x < 22; ++x) mask[at(x, y)] = 1.0f;

    // Nothing painted: nothing changes.
    {
        std::vector<std::uint8_t> img(mask.size());
        for (size_t i = 0; i < img.size(); ++i) img[i] = static_cast<std::uint8_t>(i * 7);
        const auto before = img;
        inpaint::fillFromSurroundings(img.data(), std::vector<float>(mask.size(), 0.0f), w, h, 1);
        CHECK(img == before);
    }
    // A plain image with something else under the mask: the area becomes plain.
    {
        std::vector<std::uint8_t> img(mask.size(), 80);
        for (size_t i = 0; i < img.size(); ++i)
            if (mask[i] > 0.0f) img[i] = 255;
        inpaint::fillFromSurroundings(img.data(), mask, w, h, 1);
        CHECK(std::all_of(img.begin(), img.end(), [](std::uint8_t v) { return v == 80; }));
    }
    // Dark on the left, light on the right: the area goes from one to the
    // other, stays between the two, and the pixels outside are not touched.
    {
        std::vector<std::uint8_t> img(mask.size());
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) img[at(x, y)] = x < w / 2 ? 20 : 220;
        const auto before = img;
        inpaint::fillFromSurroundings(img.data(), mask, w, h, 1);
        bool outsideSame = true, between = true;
        for (size_t i = 0; i < img.size(); ++i) {
            if (mask[i] <= 0.0f) outsideSame = outsideSame && img[i] == before[i];
            else                 between     = between && img[i] >= 20 && img[i] <= 220;
        }
        CHECK(outsideSame);
        CHECK(between);
        CHECK(img[at(10, 12)] < img[at(21, 12)]);      // left edge of the area darker than its right edge
        CHECK(img[at(10, 12)] < 120 && img[at(21, 12)] > 120);
        CHECK(img[at(15, 12)] != before[at(15, 12)]);  // the middle is no longer one of the two
    }
    // Three channels, each filled from its own.
    {
        std::vector<std::uint8_t> img(mask.size() * 3);
        for (size_t i = 0; i < mask.size(); ++i) {
            const bool in = mask[i] > 0.0f;
            img[i * 3] = in ? 0 : 10; img[i * 3 + 1] = in ? 0 : 100; img[i * 3 + 2] = in ? 0 : 200;
        }
        inpaint::fillFromSurroundings(img.data(), mask, w, h, 3);
        bool ok = true;
        for (size_t i = 0; i < mask.size(); ++i)
            ok = ok && img[i * 3] == 10 && img[i * 3 + 1] == 100 && img[i * 3 + 2] == 200;
        CHECK(ok);
    }
    // Painted all over: mid-grey. An odd size goes through the same halving.
    {
        std::vector<std::uint8_t> img(7 * 5, 3);
        inpaint::fillFromSurroundings(img.data(), std::vector<float>(7 * 5, 1.0f), 7, 5, 1);
        CHECK(std::all_of(img.begin(), img.end(), [](std::uint8_t v) { return v == 128; }));
        std::vector<std::uint8_t> one(7 * 5, 60);
        std::vector<float> hole(7 * 5, 0.0f);
        hole[17] = 1.0f; one[17] = 255;
        inpaint::fillFromSurroundings(one.data(), hole, 7, 5, 1);
        CHECK(one[17] == 60);
    }

    // The setting on the command line and in the generation data.
    CHECK(headless::maskFillOf("original").fill == MaskFill::Original);
    CHECK(headless::maskFillOf("surroundings").fill == MaskFill::Surroundings);
    CHECK(headless::maskFillOf("noise").fill == MaskFill::Noise);
    CHECK(headless::maskFillOf("colour").fill == MaskFill::Colour
          && headless::maskFillOf("colour").colour == inpaint::kDefaultFillColour);
    CHECK(headless::maskFillOf("colour:FF8000").colour == 0xFF8000
          && headless::maskFillOf("colour:#ff8000").fill == MaskFill::Colour);
    CHECK(throws([] { headless::maskFillOf("blur"); }));
    CHECK(throws([] { headless::maskFillOf("colour:red"); }));
    CHECK(throws([] { headless::maskFillOf("colour:"); }));

    // A plain colour: the painted pixels only, blue-green-red in the image.
    {
        std::vector<std::uint8_t> img(4 * 2 * 3, 9);
        std::vector<float> m(4 * 2, 0.0f);
        m[1] = 1.0f; m[6] = 1.0f;
        inpaint::fillWithColour(img.data(), m, 4, 2, 3, 0x102030);
        CHECK(img[3] == 0x30 && img[4] == 0x20 && img[5] == 0x10);
        CHECK(img[18] == 0x30 && img[19] == 0x20 && img[20] == 0x10);
        CHECK(img[0] == 9 && img[6] == 9 && img[23] == 9);
        // A fourth channel is left alone.
        std::vector<std::uint8_t> rgba(2 * 4, 7);
        inpaint::fillWithColour(rgba.data(), std::vector<float>(2, 1.0f), 2, 1, 4, 0xFFFFFF);
        CHECK(rgba[0] == 255 && rgba[2] == 255 && rgba[3] == 7 && rgba[7] == 7);
    }
    // Noise: the painted pixels only, the same at each call, and not one value.
    {
        const int nw = 16, nh = 16;
        std::vector<float> m(static_cast<size_t>(nw) * nh, 0.0f);
        for (int i = 64; i < 192; ++i) m[static_cast<size_t>(i)] = 1.0f;
        std::vector<std::uint8_t> a(m.size() * 3, 9), b(m.size() * 3, 200);
        inpaint::fillWithNoise(a.data(), m, nw, nh, 3);
        inpaint::fillWithNoise(b.data(), m, nw, nh, 3);
        CHECK(std::all_of(a.begin(), a.begin() + 64 * 3, [](std::uint8_t v) { return v == 9; }));
        CHECK(std::all_of(a.begin() + 192 * 3, a.end(), [](std::uint8_t v) { return v == 9; }));
        CHECK(std::equal(a.begin() + 64 * 3, a.begin() + 192 * 3, b.begin() + 64 * 3));
        const auto [lo, hi] = std::minmax_element(a.begin() + 64 * 3, a.begin() + 192 * 3);
        CHECK(*lo < 40 && *hi > 215);
    }
    // Colours as text.
    CHECK(inpaint::colourFromHex("808080") == 0x808080u && inpaint::colourFromHex("#0a0B0c") == 0x0A0B0Cu);
    CHECK(!inpaint::colourFromHex("80808") && !inpaint::colourFromHex("gggggg") && !inpaint::colourFromHex(""));
    CHECK(inpaint::hexOfColour(0x0A0B0C) == "0a0b0c" && inpaint::hexOfColour(0xFFFFFF) == "ffffff");
    CHECK(text_input::hexDigits("09afAF") && text_input::hexDigits("") && !text_input::hexDigits("#fff")
          && !text_input::hexDigits("12g"));
    // The names in the generation data, both ways.
    for (MaskFill f : {MaskFill::Original, MaskFill::Surroundings, MaskFill::Colour, MaskFill::Noise})
        CHECK(inpaint::maskFillFromId(inpaint::maskFillId(f)) == f);
    CHECK(!inpaint::maskFillFromId("blur"));
    gallery::GenerationRecord r;
    r.img2img.enabled = true; r.img2img.inpaint = true; r.img2img.source = "a.png"; r.img2img.fill = "surroundings";
    const auto back = gallery::recordFromJson(gallery::recordToJson(r));
    CHECK(back && back->img2img.inpaint && back->img2img.fill == "surroundings");
    {
        GenerationParams p;
        sd::applyRecord(r, p);
        CHECK(p.maskFill == MaskFill::Surroundings);
    }
    bool rowSaysIt = false;
    for (const auto& row : gallery::summarize(r, true))
        if (row.label == "SOURCE") rowSaysIt = row.value.find("inpainted over its surroundings") != std::string::npos;
    CHECK(rowSaysIt);
    {
        // A colour and noise: written, read back, said in Info, restored.
        gallery::GenerationRecord c = r;
        c.img2img.fill = "colour"; c.img2img.fillColour = "ff8000";
        const auto cBack = gallery::recordFromJson(gallery::recordToJson(c));
        CHECK(cBack && cBack->img2img.fill == "colour" && cBack->img2img.fillColour == "ff8000");
        GenerationParams p;
        sd::applyRecord(*cBack, p);
        CHECK(p.maskFill == MaskFill::Colour && p.maskFillColour == 0xFF8000);
        bool said = false;
        for (const auto& row : gallery::summarize(c, true))
            if (row.label == "SOURCE") said = row.value.find("inpainted over a plain colour (#ff8000)") != std::string::npos;
        CHECK(said);
        c.img2img.fill = "noise"; c.img2img.fillColour.clear();
        CHECK(gallery::recordToJson(c).find("fillColour") == std::string::npos);
        sd::applyRecord(c, p);
        CHECK(p.maskFill == MaskFill::Noise);
        said = false;
        for (const auto& row : gallery::summarize(c, true))
            if (row.label == "SOURCE") said = row.value.find("inpainted over noise") != std::string::npos;
        CHECK(said);
        c.img2img.fill = "something newer";       // a fill this build does not know
        sd::applyRecord(c, p);
        CHECK(p.maskFill == MaskFill::Original);
    }
    r.img2img.fill.clear();                      // the source as it was: nothing more is said or written
    CHECK(gallery::recordToJson(r).find("fill") == std::string::npos);
    {
        GenerationParams p;
        sd::applyRecord(r, p);
        CHECK(p.maskFill == MaskFill::Original);
    }
}

// The mask painted in the window: size, strokes, erase, the "nothing painted"
// state the controller relies on.
void testMaskCanvas() {
    using inpaint::MaskCanvas;
    CHECK((MaskCanvas::sizeFor(512, 768) == std::pair<int, int>{512, 768}));
    CHECK((MaskCanvas::sizeFor(4096, 2048) == std::pair<int, int>{1024, 512}));
    CHECK((MaskCanvas::sizeFor(0, 10) == std::pair<int, int>{0, 0}));

    MaskCanvas c;
    CHECK(!c.hasCanvas() && c.empty());
    c.stroke(1, 1, 2, 2, 3, true);               // no canvas: nothing happens
    CHECK(c.empty());

    c.reset(64, 32);
    CHECK(c.hasCanvas() && c.empty() && c.grey().size() == 64u * 32u);
    auto at = [&](int x, int y) { return c.grey()[static_cast<size_t>(y) * 64 + x]; };

    // A dot of radius 3 at (10, 10).
    unsigned rev = c.revision();
    c.stroke(10, 10, 10, 10, 3, true);
    CHECK(!c.empty() && c.revision() != rev);
    CHECK(at(10, 10) == 255 && at(8, 10) == 255 && at(10, 12) == 255);
    CHECK(at(14, 10) == 0 && at(10, 14) == 0 && at(13, 13) == 0);

    // A line joins its two ends without holes.
    c.stroke(10, 20, 50, 20, 2, true);
    bool solid = true;
    for (int x = 10; x <= 49; ++x) solid = solid && at(x, 20) == 255;
    CHECK(solid && at(30, 23) == 0 && at(30, 16) == 0);

    // Painting the same place again changes nothing; erasing removes it.
    rev = c.revision();
    c.stroke(10, 10, 10, 10, 3, true);
    CHECK(c.revision() == rev);
    c.stroke(10, 10, 10, 10, 5, false);
    CHECK(at(10, 10) == 0 && !c.empty());       // the line is still there
    c.stroke(0, 20, 64, 20, 6, false);
    CHECK(c.empty());

    // A stroke partly or wholly outside the canvas.
    c.stroke(-5, -5, 3, 3, 2, true);
    CHECK(at(0, 0) == 255 && at(3, 3) == 255);
    rev = c.revision();
    c.stroke(200, 200, 300, 300, 4, true);
    CHECK(c.revision() == rev);

    c.clear();
    CHECK(c.empty() && at(0, 0) == 0 && c.hasCanvas());

    // Undo: a stroke of the hand at once, though drawn in parts.
    c.reset(64, 32);
    CHECK(!c.canUndo() && !c.undo());
    c.beginStroke();
    c.stroke(10, 10, 12, 10, 2, true);
    c.stroke(12, 10, 20, 10, 2, true);
    c.beginStroke();
    c.stroke(40, 10, 40, 10, 3, true);
    c.beginStroke();
    c.stroke(200, 200, 201, 200, 3, true);       // changes nothing: not kept
    const auto drawn = c.grey();
    rev = c.revision();
    CHECK(c.undo() && at(40, 10) == 0 && at(18, 10) == 255 && c.revision() != rev);
    CHECK(c.undo() && c.empty() && !c.canUndo() && !c.undo());
    // Clear is taken back too; a new canvas has no past.
    c.beginStroke();
    c.stroke(10, 10, 20, 10, 2, true);
    c.clear();
    c.clear();                                   // nothing to clear: not kept
    CHECK(c.undo() && !c.empty() && at(15, 10) == 255);
    CHECK(c.undo() && c.empty());
    c.beginStroke();
    c.stroke(10, 10, 20, 10, 2, true);
    c.reset(64, 32);
    CHECK(!c.canUndo() && drawn.size() == c.grey().size());
    // The last ones only.
    for (int i = 0; i < 25; ++i) {
        c.beginStroke();
        c.stroke(static_cast<float>(2 * i), 5, static_cast<float>(2 * i), 5, 1, true);
    }
    std::size_t undone = 0;
    while (c.undo()) ++undone;
    CHECK(undone == MaskCanvas::kUndoMost && !c.empty());

    // A stroke that goes past the column limit paints nothing from it on, and
    // erases nothing there either.
    c.stroke(50, 10, 50, 10, 3, true);
    c.stroke(10, 10, 60, 10, 3, true, 40);
    CHECK(at(39, 10) == 255 && at(40, 10) == 0 && at(45, 10) == 0 && at(50, 10) == 255);
    c.stroke(10, 10, 60, 10, 3, false, 40);
    CHECK(at(39, 10) == 0 && at(50, 10) == 255);
    c.clear();
    rev = c.revision();
    c.clear();                                   // already clear: no change
    CHECK(c.revision() == rev);
    c.reset(0, 0);
    CHECK(!c.hasCanvas());
}

// Recolour: an area takes a colour and keeps its lighting.
void testRecolour() {
    using recolour::Lab;
    // Lab and back: the known corners, and every colour of a coarse grid within one step.
    const Lab white = recolour::labOf(255, 255, 255), black = recolour::labOf(0, 0, 0);
    CHECK(std::abs(white.l - 100.0f) < 0.1f && std::abs(white.a) < 0.1f && std::abs(white.b) < 0.1f);
    CHECK(std::abs(black.l) < 0.1f);
    const Lab red = recolour::labOf(255, 0, 0);
    CHECK(std::abs(red.l - 53.2f) < 0.5f && std::abs(red.a - 80.1f) < 0.5f && std::abs(red.b - 67.2f) < 0.5f);
    bool roundTrip = true;
    for (int r = 0; r <= 255; r += 51)
        for (int g = 0; g <= 255; g += 51)
            for (int b = 0; b <= 255; b += 51) {
                const std::uint32_t back = recolour::rgbOf(recolour::labOf(static_cast<std::uint8_t>(r),
                                                                           static_cast<std::uint8_t>(g),
                                                                           static_cast<std::uint8_t>(b)));
                roundTrip = roundTrip && std::abs(static_cast<int>((back >> 16) & 0xFF) - r) <= 1
                         && std::abs(static_cast<int>((back >> 8) & 0xFF) - g) <= 1
                         && std::abs(static_cast<int>(back & 0xFF) - b) <= 1;
            }
    CHECK(roundTrip);
    // Out of range: brought back into 0..255, never wrapped.
    CHECK(recolour::rgbOf({150.0f, 0.0f, 0.0f}) == 0xFFFFFFu && recolour::rgbOf({-20.0f, 0.0f, 0.0f}) == 0u);

    // A 4x1 image (blue, green, red order): two reds, a dark and a light one,
    // then two pixels outside the area.
    std::vector<std::uint8_t> img = {20, 20, 120,   60, 60, 220,   10, 200, 10,   90, 90, 90};
    const std::vector<std::uint8_t> before = img;
    recolour::apply(img.data(), {1.0f, 1.0f, 0.0f, 0.0f}, 4, 1, 3, 0x2040C0);   // to a blue
    // Outside: untouched.
    CHECK(std::equal(img.begin() + 6, img.end(), before.begin() + 6));
    // Inside: both are blue now (blue above red), and the light one is still the lighter.
    CHECK(img[0] > img[2] && img[3] > img[5]);
    const Lab dark = recolour::labOf(img[2], img[1], img[0]), light = recolour::labOf(img[5], img[4], img[3]);
    const Lab darkBefore  = recolour::labOf(before[2], before[1], before[0]);
    const Lab lightBefore = recolour::labOf(before[5], before[4], before[3]);
    CHECK(light.l > dark.l + 10.0f);
    CHECK(std::abs((light.l - dark.l) - (lightBefore.l - darkBefore.l)) < 4.0f);
    // The mean lightness of the area is the target's, and both are on the blue
    // side (the dark one less vivid: it has less light).
    const Lab target = recolour::labOf(0x20, 0x40, 0xC0);
    CHECK(std::abs((dark.l + light.l) / 2.0f - target.l) < 3.0f);
    CHECK(dark.b < -30.0f && light.b < -30.0f);

    // A flat area becomes the colour itself; half a mask gives half the way.
    std::vector<std::uint8_t> flat(3 * 3, 100);
    recolour::apply(flat.data(), {1.0f, 1.0f, 0.5f}, 3, 1, 3, 0xFF8000);
    CHECK(flat[0] == 0x00 && std::abs(flat[1] - 0x80) <= 1 && flat[2] == 0xFF);
    CHECK(flat[6] == 50 && std::abs(flat[7] - 114) <= 1 && std::abs(flat[8] - 178) <= 1);
    // A pale area made dark: its lights are fainter, in the order they were, and
    // its mean is the colour asked. Made lighter: the whole difference is kept.
    {
        const std::vector<std::uint8_t> pale = {170, 170, 170, 230, 230, 230};
        const auto l = [](const std::vector<std::uint8_t>& i, std::size_t at) {
            return recolour::labOf(i[at + 2], i[at + 1], i[at]).l;
        };
        std::vector<std::uint8_t> navy = pale;
        recolour::apply(navy.data(), {1.0f, 1.0f}, 2, 1, 3, 0x1A2F6B);
        const Lab   asked = recolour::labOf(0x1A, 0x2F, 0x6B);
        const float was = l(pale, 3) - l(pale, 0), is = l(navy, 3) - l(navy, 0);
        CHECK(is > 4.0f && is < was * 0.6f);
        CHECK(std::abs((l(navy, 0) + l(navy, 3)) / 2.0f - asked.l) < 1.0f);

        const std::vector<std::uint8_t> dim = {60, 60, 60, 100, 100, 100};
        std::vector<std::uint8_t>       pastel = dim;
        recolour::apply(pastel.data(), {1.0f, 1.0f}, 2, 1, 3, 0xA0A0A0);
        CHECK(std::abs((l(pastel, 3) - l(pastel, 0)) - (l(dim, 3) - l(dim, 0))) < 1.0f);
    }
    // Nothing of the old colour stays, in the folds of a cloth and in the light
    // on them, with a pale wall painted beside it or not (QA pass 42: violet).
    for (const std::uint32_t colour : {0x1A2050u, 0x2040C0u, 0xC62828u, 0xF2C230u, 0x2E8B45u})
        for (const bool wall : {false, true}) {
            std::vector<std::uint8_t> cloth = {10, 17, 58, 16, 26, 89, 28, 44, 140};
            if (wall) cloth.insert(cloth.end(), 3, 170);
            const std::size_t pixels = cloth.size() / 3;
            recolour::apply(cloth.data(), std::vector<float>(pixels, 1.0f), static_cast<int>(pixels), 1, 3, colour);
            colour::Pick asked;
            asked.set(colour);
            float lower = -1.0f;
            for (std::size_t i = 0; i < 3; ++i) {
                const std::uint8_t* px = cloth.data() + 3 * i;
                colour::Pick        is;
                is.set(static_cast<std::uint32_t>(px[2]) << 16 | static_cast<std::uint32_t>(px[1]) << 8 | px[0]);
                const double off = std::abs(is.hue() - asked.hue());
                CHECK(std::min(off, 1.0 - off) < 10.0 / 360.0);
                const float l = recolour::labOf(px[2], px[1], px[0]).l;
                CHECK(l > lower);
                lower = l;
            }
        }
    // Black asked: greys, the lighting kept.
    std::vector<std::uint8_t> ink = {16, 26, 89, 28, 44, 140};
    recolour::apply(ink.data(), {1.0f, 1.0f}, 2, 1, 3, 0x000000);
    CHECK(ink[0] == ink[1] && ink[1] == ink[2] && ink[3] == ink[4] && ink[4] == ink[5] && ink[3] >= ink[0]);
    // Nothing painted, or an image that is not in colour: nothing changes.
    std::vector<std::uint8_t> same(3 * 2, 77);
    recolour::apply(same.data(), {0.0f, 0.0f}, 2, 1, 3, 0xFF0000);
    CHECK(std::all_of(same.begin(), same.end(), [](std::uint8_t v) { return v == 77; }));
    std::vector<std::uint8_t> grey(2, 77);
    recolour::apply(grey.data(), {1.0f, 1.0f}, 2, 1, 1, 0xFF0000);
    CHECK(grey[0] == 77 && grey[1] == 77);
    // A fourth channel is left as it is.
    std::vector<std::uint8_t> rgba = {100, 100, 100, 9};
    recolour::apply(rgba.data(), {1.0f}, 1, 1, 4, 0x00FF00);
    CHECK(rgba[1] == 255 && rgba[3] == 9);

    // In the generation data and the Info column.
    gallery::GenerationRecord r;
    r.recolour = {true, "a.png", "2040c0"};
    const auto back = gallery::recordFromJson(gallery::recordToJson(r));
    CHECK(back && back->recolour.enabled && back->recolour.source == "a.png" && back->recolour.colour == "2040c0");
    CHECK(gallery::recordToJson(gallery::GenerationRecord{}).find("recolour") == std::string::npos);
    bool said = false, from = false;
    for (const auto& row : gallery::summarize(r, true)) {
        said = said || (row.label == "COLOUR" && row.value == "an area recoloured in #2040c0");
        from = from || (row.label == "FROM" && row.value == "a.png");
    }
    CHECK(said && from);
}

// ── The tools beside the image (create::Toolbox) ─────────────────────────────
void testToolbox(const fs::path& tmp) {
    using create::Tool;
    const fs::path dir = tmp / "toolbox";
    fs::create_directories(dir);
    const std::string a = (dir / "a.png").string(), b = (dir / "b.png").string();
    for (const std::string& file : {a, b}) std::ofstream(file) << "x";
    const imagesize::Size size{512, 512};
    const auto dot = [](create::Toolbox& t) { t.edit().mask().stroke(50, 50, 60, 60, 8, true); };

    create::Toolbox t;
    CHECK(t.tool() == Tool::None && t.runName() == "Generate" && t.whyNotRun(ModelType::SD15).empty());
    t.paint("", {});                             // no image: nothing to paint on
    CHECK(t.tool() == Tool::None && !t.edit().active());

    // Paint takes the image shown as the source; a run waits for an area.
    t.paint(a, size);
    CHECK(t.tool() == Tool::Paint && t.edit().source() == a && t.edit().strength() == 0.75f);
    CHECK(t.paintsOn(a) && t.paintsOn(b) && !t.paintsOn(""));
    CHECK(!t.whyNotRun(ModelType::SD15).empty() && t.runName() == "Redraw painted area");
    dot(t);
    CHECK(t.whyNotRun(ModelType::SD15).empty());
    // In hand already, a result shown: nothing changes.
    t.paint(b, size);
    CHECK(t.edit().source() == a && t.edit().painted());
    // Put down: the area stays, and counts. Paint again beside a result: not lost.
    t.putDown();
    CHECK(!t.paintsOn(a) && t.edit().painted() && t.runName() == "Redraw painted area");
    t.paint(b, size);
    CHECK(t.edit().source() == a && t.edit().painted() && t.tool() == Tool::Paint);
    // With nothing painted, the image shown is the source.
    t.putDown();
    t.edit().clearMask();
    CHECK(t.runName() == "Redraw" && t.whyNotRun(ModelType::SD15).empty());
    t.paint(b, size);
    CHECK(t.edit().source() == b);

    // A stroke on a result: it is the source, on a canvas of its own, with the
    // brush and the area's choices as they were; one that erases changes
    // nothing, nor does one on the source but start a stroke.
    dot(t);
    t.edit().setBrushSize(20);
    t.edit().setFill(MaskFill::Noise);
    t.edit().setSoftEdge(12);
    t.edit().setStrength(0.6);
    t.edit().toggleExtend(2);
    t.edit().setStrength(0.6);
    CHECK(!t.beginStroke(a, size, true) && t.edit().source() == b && t.edit().painted());
    CHECK(t.beginStroke(b, size, true) && t.beginStroke(b, size, false) && t.edit().painted());
    CHECK(!t.beginStroke("", size, false));
    const imagesize::Size wide{768, 512};
    CHECK(t.beginStroke(a, wide, false) && t.edit().source() == a && t.edit().sourceSize() == wide);
    CHECK(!t.edit().painted() && t.edit().mask().hasCanvas() && !t.edit().mask().canUndo());
    CHECK(t.edit().mask().width() > t.edit().mask().height() && !t.edit().extend().any());
    CHECK(t.edit().brushSize() == 20 && t.edit().fill() == MaskFill::Noise && t.edit().softEdge() == 12);
    CHECK(t.edit().strength() == 0.6f);
    // At 1 too: the area is replaced whole, on the next result as well.
    dot(t);
    t.edit().setStrength(1.0);
    CHECK(t.beginStroke(b, size, false) && t.edit().strength() == 1.0f);
    dot(t);
    CHECK(t.beginStroke(a, wide, false) && t.edit().strength() == 1.0f);
    dot(t);
    t.putDown();
    CHECK(!t.beginStroke(b, size, false) && t.edit().source() == a);
    t.edit().clearMask();
    t.paint(b, size);
    CHECK(t.edit().source() == b && t.edit().brushSize() == edit::kBrushStartSize);

    // Redraw on another image: Paint stays in hand, on a new canvas.
    dot(t);
    t.redraw(a, size);
    CHECK(t.paintsOn(a) && !t.edit().painted() && t.edit().mask().hasCanvas());

    // The ways out: no tool in hand, no source.
    t.stop();
    CHECK(t.tool() == Tool::None && !t.edit().active() && t.runName() == "Generate");
    t.paint(a, size);
    CHECK(!t.imageDeleted(b) && t.tool() == Tool::Paint);
    CHECK(t.imageDeleted(a) && t.tool() == Tool::None && !t.edit().active());
    t.paint(b, size);
    CHECK(t.modelCannotEdit() && t.tool() == Tool::None);
    t.redraw(b, size);
    CHECK(t.tool() == Tool::None && t.runName() == "Redraw" && t.edit().strength() == 0.5f);

    // Put down with nothing done: the source the tool took goes with it, also
    // from one to the other and for a tool that needs none.
    t.stop();
    t.paint(a, size);
    t.putDown();
    CHECK(!t.edit().active() && t.runName() == "Generate" && t.edit().strength() == edit::kStartStrength);
    t.paint(a, size);
    t.extend(a, size);
    CHECK(t.edit().active());
    t.guide();
    CHECK(!t.edit().active() && t.tool() == Tool::Guide);
    t.extend(a, size);
    t.edit().toggleExtend(0);
    t.putDown();
    CHECK(t.edit().active() && t.runName() == "Extend");   // a side is something done
    // One that was asked for stays, whatever tool came after.
    t.stop();
    t.redraw(a, size);
    t.paint(b, size);
    t.regions();
    CHECK(t.edit().source() == b && t.tool() == Tool::Regions);
    t.extend(b, size);
    t.putDown();
    CHECK(t.edit().active() && t.runName() == "Redraw");

    // Extend takes the image shown; a run waits for a side.
    const ModelType sd = ModelType::SD15;
    t.stop();
    t.extend("", {});
    CHECK(t.tool() == Tool::None);
    t.extend(a, size);
    CHECK(t.tool() == Tool::Extend && t.edit().source() == a && !t.paintsOn(a) && t.edit().strength() == 0.5f);
    CHECK(t.runName() == "Extend" && !t.whyNotRun(sd).empty());
    t.edit().toggleExtend(2);
    CHECK(t.whyNotRun(sd).empty() && t.edit().strength() == outpaint::kStartStrength);
    // The sides stay and count with another tool, and keep their source; Paint
    // with nothing painted does not stop the run then.
    t.putDown();
    CHECK(t.runName() == "Extend" && t.whyNotRun(sd).empty());
    t.paint(b, size);
    CHECK(t.edit().source() == a && t.edit().extend().right == 256 && t.paintsOn(a) && t.whyNotRun(sd).empty());
    dot(t);
    t.extend(b, size);
    CHECK(t.edit().source() == a && t.edit().painted() && t.tool() == Tool::Extend);
    // A model of one size: no side, no tool in hand, and the rest stays.
    CHECK(t.modelCannotExtend() && t.tool() == Tool::None && !t.edit().extend().any());
    CHECK(t.edit().source() == a && t.edit().painted() && !t.modelCannotExtend());
    // Guide needs no source, and the ways out leave it in hand.
    t.guide();
    CHECK(t.tool() == Tool::Guide && t.runName() == "Redraw painted area" && t.whyNotRun(sd).empty() && !t.paintsOn(a));
    CHECK(t.modelCannotEdit() && t.tool() == Tool::Guide && t.runName() == "Generate");
    t.redraw(a, size);
    t.stop();
    CHECK(t.tool() == Tool::Guide);
    // An image to look at puts Guide down, and no other tool; nor does
    // Regions need a source.
    CHECK(t.lookAtImage() && t.tool() == Tool::None && !t.lookAtImage());
    t.regions();
    CHECK(!t.lookAtImage() && t.tool() == Tool::Regions && t.runName() == "Generate" && t.whyNotRun(sd).empty());
    t.stop();
    CHECK(t.tool() == Tool::Regions);
    t.putDown();
    // An image as large as the family takes, with any tool.
    t.stop();
    t.extend(b, {1024, 1024});
    t.edit().toggleExtend(0);
    CHECK(!t.whyNotRun(sd).empty() && t.whyNotRun(ModelType::SDXL).empty());
    t.putDown();
    CHECK(!t.whyNotRun(sd).empty());
}

// ── An Edit (edit::Session) ───────────────────────────────────────────────────
// The source of an Edit and what belongs to it: nothing of one source is left
// on the next.
void testEditSession(const fs::path& tmp) {
    using edit::Session;
    const fs::path dir = tmp / "edit_session";
    fs::create_directories(dir);
    const std::string a = (dir / "a.png").string(), b = (dir / "b.png").string();
    for (const std::string& file : {a, b}) std::ofstream(file) << "x";

    // A session with a mask painted, the brush on and a side to extend.
    const auto worked = [&](Session& s) {
        s.begin(a, {512, 768});
        s.setStrength(0.6);
        s.startPainting();
        s.mask().stroke(10.f, 10.f, 60.f, 60.f, 8.f, true);
        s.setStrength(0.6);
        s.setErases(true);
        s.setFill(MaskFill::Noise);
        s.setSoftEdge(20);
        s.setRecolour(0x112233);
        s.toggleExtend(2);
        CHECK(s.active() && s.painted() && s.erases() && s.extend().right == 256);
    };
    const auto clean = [](const Session& s) {
        return !s.painted() && !s.mask().hasCanvas() && !s.erases() && !s.extend().any()
               && s.fill() == MaskFill::Original && s.softEdge() == edit::kAutoEdge && s.recolour() == edit::kRecolourStart;
    };

    // Nothing at the start; an empty path starts nothing.
    {
        Session s;
        CHECK(!s.active() && s.source().empty() && clean(s) && s.sourceSize() == imagesize::Size{});
        s.begin("", {512, 512});
        CHECK(!s.active() && s.strength() == 0.5f);
        s.startPainting();
        CHECK(!s.mask().hasCanvas() && s.strength() == 0.5f);
        CHECK(!s.imageDeleted(a) && !s.modelCannotEdit());
    }
    // A new Edit: the source, its size, the middle strength; from one source to
    // another the strength stays, but for 1, at which nothing of it is kept.
    {
        Session s;
        s.begin(a, {512, 768});
        CHECK(s.active() && s.source() == a && (s.sourceSize() == imagesize::Size{512, 768}) && clean(s));
        CHECK(s.strength() == 0.5f);
        s.setStrength(0.35);
        s.begin(b, {768, 512});
        CHECK(s.strength() == 0.35f);
        s.setStrength(7.0);
        CHECK(s.strength() == 1.0f);
        s.begin(a, {512, 768});
        CHECK(s.strength() == 0.5f);
        s.setStrength(0.0);
        s.setStrength(std::nan(""));
        CHECK(s.strength() == 0.05f);
        s.leave();
        CHECK(s.strength() == 0.5f);
    }
    // Another source: no mask, the brush off, no side to extend.
    {
        Session s;
        worked(s);
        s.begin(b, {768, 512});
        CHECK(s.source() == b && (s.sourceSize() == imagesize::Size{768, 512}) && clean(s));
    }
    // The same source again: nothing is lost.
    {
        Session s;
        worked(s);
        s.setStrength(1.0);
        s.begin(a, {512, 768});
        CHECK(s.strength() == 1.0f && s.painted() && s.erases() && s.extend().right == 256);
    }
    // The ways out leave nothing, and the same image is then a new Edit.
    {
        Session s;
        worked(s);
        s.leave();
        CHECK(!s.active() && clean(s) && s.sourceSize() == imagesize::Size{});
        s.begin(a, {512, 768});
        CHECK(clean(s));

        worked(s);
        CHECK(s.modelCannotEdit() && !s.active() && clean(s));
    }
    // An image deleted: out when it was the source (however its path is
    // written), or when the source is gone; not for another image.
    {
        Session s;
        worked(s);
        CHECK(!s.imageDeleted(b) && s.active() && s.painted());
        CHECK(s.imageDeleted(dir / "." / "a.png") && !s.active() && clean(s));
        worked(s);
        fs::remove(a);
        CHECK(s.imageDeleted(b) && !s.active());   // the source is not on disk any more
        std::ofstream(a) << "x";
    }
    // Painting starts: the canvas made once, for the source's size, and the
    // strength up to 0.75 while nothing is painted.
    {
        Session s;
        s.begin(a, {2048, 1024});
        CHECK(!s.mask().hasCanvas());
        s.startPainting();
        const auto [w, h] = inpaint::MaskCanvas::sizeFor(2048, 1024);
        CHECK(s.mask().width() == w && s.mask().height() == h && !s.painted() && s.strength() == 0.75f);
        s.setStrength(0.9);
        s.startPainting();
        CHECK(s.strength() == 0.9f);                                 // already higher
        s.mask().stroke(5.f, 5.f, 50.f, 5.f, 4.f, true);
        const unsigned revision = s.mask().revision();
        s.setStrength(0.4);
        s.startPainting();
        CHECK(s.painted() && s.mask().revision() == revision && s.strength() == 0.4f);   // not made again
        s.clearMask();
        CHECK(!s.painted() && s.mask().hasCanvas());
    }
    // The brush, the soft edge, the noise that stays.
    {
        Session s;
        s.begin(a, {1000, 500});
        s.startPainting();
        CHECK(s.brushSize() == 8.0 && s.brushRadius() == 20.0f);     // 4 % of 500
        s.setBrushSize(900);
        CHECK(s.brushSize() == 30.0);
        s.setBrushSize(-1);
        s.setBrushSize(std::nan(""));
        CHECK(s.brushSize() == 2.0 && s.brushRadius() == 5.0f);
        s.setSoftEdge(900);
        CHECK(s.softEdge() == inpaint::kMaxFeather);
        s.setSoftEdge(0);
        CHECK(s.softEdge() == 0);
        s.setSoftEdge(-7);
        CHECK(s.softEdge() == edit::kAutoEdge);
        CHECK(!s.noiseStays());
        s.setFill(MaskFill::Noise);
        CHECK(s.noiseStays());
        s.setStrength(0.9);
        CHECK(!s.noiseStays());
    }
    // The sides: the first one turned on takes the strength up to 0.9.
    {
        Session s;
        const auto toggled = [&s](int side, double amount, double strength) {
            s.setStrength(strength);
            s.setExtendAmount(amount);
            s.toggleExtend(side);
            return s.strength();
        };
        s.begin(a, {512, 512});
        CHECK(toggled(0, 256, 0.5) == outpaint::kStartStrength && s.extend().left == 256);
        CHECK(toggled(3, 256, 0.5) == 0.5f && s.extend().bottom == 256);   // a second side: as it is
        s.setExtendAmount(128);
        CHECK(s.extend() == (outpaint::Sides{128, 0, 0, 128}));
        CHECK(toggled(0, 128, 0.5) == 0.5f && s.extend().left == 0);
        CHECK(toggled(3, 128, 0.5) == 0.5f && !s.extend().any());
        CHECK(toggled(7, 128, 0.5) == 0.5f && toggled(-1, 128, 0.5) == 0.5f && !s.extend().any());
        CHECK(toggled(1, 64, 0.95) == 0.95f && s.extend().top == 64);      // already higher
        s.setExtendAmount(512);
        CHECK(s.extend() == (outpaint::Sides{0, 512, 0, 0}));
        // Whole steps, within the slider's ends; what is no number changes nothing.
        s.setExtendAmount(100);
        CHECK(s.extendAmount() == 128 && s.extend().top == 128);
        s.setExtendAmount(9000);
        CHECK(s.extendAmount() == 512);
        s.setExtendAmount(1);
        s.setExtendAmount(std::nan(""));
        CHECK(s.extendAmount() == 64 && s.extend().top == 64);
        s.clearExtend();
        CHECK(!s.extend().any() && s.extendAmount() == 64);
        s.begin(b, {512, 512});
        CHECK(s.extendAmount() == edit::kExtendStart);
    }
}

// ── Outpainting ───────────────────────────────────────────────────────────────
// The canvas of an extended image: the source at the size of an Edit, what is
// added in multiples of 64, the whole within what the family takes.
void testOutpaintPlan() {
    using outpaint::Plan;
    using outpaint::Sides;
    using imagesize::Size;
    const ModelType sd = ModelType::SD15, xl = ModelType::SDXL;

    // One side: the canvas grows by it and the source stays where it was.
    {
        const Plan p = outpaint::plan(512, 512, {.right = 256}, sd);
        CHECK((p.base == Size{512, 512}) && (p.canvas == Size{768, 512}));
        CHECK(p.x == 0 && p.y == 0);
        CHECK((p.added == Sides{0, 0, 256, 0}));
        CHECK(!p.differsFrom({.right = 256}));
    }
    // Left and top move the source in the canvas.
    {
        const Plan p = outpaint::plan(512, 512, {.left = 128, .top = 64, .right = 128}, sd);
        CHECK((p.canvas == Size{768, 576}));
        CHECK(p.x == 128 && p.y == 64);
    }
    // Rounded to a multiple of 64; a side that was asked gets at least one step.
    {
        const Plan p = outpaint::plan(512, 512, {.left = 10, .right = 100, .bottom = -5}, sd);
        CHECK((p.added == Sides{64, 0, 128, 0}));
        CHECK(p.differsFrom({.left = 10, .right = 100, .bottom = -5}));
    }
    // Nothing asked: the size of an Edit, nothing added.
    {
        const Plan p = outpaint::plan(512, 768, {}, sd);
        CHECK((p.canvas == Size{512, 768}) && !p.added.any());
    }
    // A source of any size is first what an Edit runs.
    {
        const Plan p = outpaint::plan(1000, 700, {.right = 256}, xl);
        CHECK((p.base == imagesize::forSource(1000, 700, xl)));
        CHECK(p.canvas.w == p.base.w + 256 && p.canvas.h == p.base.h);
    }
    // SDXL, a square and half of it more: the most pixels the family takes.
    {
        const Plan p = outpaint::plan(1024, 1024, {.right = 512}, xl);
        CHECK((p.canvas == Size{1536, 1024}));
        // More does not fit: what is added is reduced, never the source.
        const Plan q = outpaint::plan(1024, 1024, {.left = 512, .right = 512}, xl);
        CHECK((q.base == Size{1024, 1024}));
        CHECK(q.canvas.pixels() <= imagesize::limits(xl).maxPixels);
        CHECK((q.canvas == Size{1536, 1024}) && q.added.left + q.added.right == 512);
        CHECK(q.x == q.added.left);
    }
    // The longest side of the family.
    {
        const Plan p = outpaint::plan(768, 512, {.left = 512, .right = 512}, sd);
        CHECK((p.canvas == Size{1024, 512}));
        CHECK((p.added == Sides{128, 0, 128, 0}));
    }
    // Already as large as the family takes: nothing can be added.
    {
        const Plan p = outpaint::plan(1536, 1024, {.right = 256, .bottom = 256}, xl);
        CHECK(!p.added.any() && (p.canvas == Size{1536, 1024}));
    }
    // Whatever is asked, the canvas can be run as it is and holds the source.
    for (ModelType t : {sd, xl})
        for (int w = 256; w <= 2048; w += 448)
            for (int h = 256; h <= 2048; h += 320)
                for (int e = 0; e <= 2048; e += 200) {
                    const Sides asked{e, e / 3, e / 2, 2048 - e};
                    const Plan  p = outpaint::plan(w, h, asked, t);
                    CHECK(imagesize::snap(p.canvas, t) == p.canvas);
                    CHECK(p.base == imagesize::forSource(w, h, t));
                    CHECK(p.canvas.w == p.base.w + p.added.left + p.added.right);
                    CHECK(p.canvas.h == p.base.h + p.added.top + p.added.bottom);
                    CHECK(p.x == p.added.left && p.y == p.added.top);
                    CHECK(p.added.left >= 0 && p.added.top >= 0 && p.added.right >= 0 && p.added.bottom >= 0);
                }

    // The soft edge of an extension when none is asked: wider than a painted area's.
    CHECK(outpaint::featherRadius(768, 512) == 48);
    CHECK(outpaint::featherRadius(1536, 1024) == inpaint::kMaxFeather);
    CHECK(outpaint::featherRadius(512, 512) > inpaint::featherRadius(512, 512));

    // In words, for the Info column and the history.
    CHECK(outpaint::describe({.right = 256}) == "256 px on the right");
    CHECK(outpaint::describe({.left = 128, .top = 64}) == "128 px on the left, 64 px at the top");
    CHECK(outpaint::describe({.bottom = 64}) == "64 px at the bottom");
    CHECK(outpaint::describe({}).empty());

    // In the generation data: written only for an extended image, read back,
    // said in the SOURCE row, and given again to a run made from the image
    // (whose size is then the source's and the extension's, not asked for).
    {
        gallery::GenerationRecord r;
        r.width = 768; r.height = 512;
        r.img2img.enabled = true; r.img2img.inpaint = true; r.img2img.source = "a.png";
        CHECK(gallery::recordToJson(r).find("extend") == std::string::npos);
        GenerationParams p;
        sd::applyRecord(r, p);
        CHECK(!p.extend.any() && p.width == 768);
        r.img2img.extend = {.right = 256};
        const auto back = gallery::recordFromJson(gallery::recordToJson(r));
        CHECK(back && (back->img2img.extend == Sides{0, 0, 256, 0}));
        sd::applyRecord(*back, p);
        CHECK((p.extend == Sides{0, 0, 256, 0}) && p.width == 0 && p.height == 0);
        bool rowSaysIt = false;
        for (const auto& row : gallery::summarize(r, true))
            if (row.label == "SOURCE")
                rowSaysIt = row.value.find("extended by 256 px on the right, inpainted") != std::string::npos;
        CHECK(rowSaysIt);
    }

    // On the command line.
    CHECK((headless::extendOf("left=256,right=128") == Sides{256, 0, 128, 0}));
    CHECK((headless::extendOf("bottom=64") == Sides{0, 0, 0, 64}));
    CHECK((headless::extendOf("top=0") == Sides{}));
    for (const char* bad : {"", "left", "left=", "left=abc", "left=-64", "left=4000", "side=64",
                            "left=64,left=64", "left=64,", "256"})
        CHECK(throws([bad] { headless::extendOf(bad); }));
}
