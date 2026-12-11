#include "TestSupport.hpp"

#include "detail/DetailPlan.hpp"
#include "detect/DetectorCatalog.hpp"
#include "detect/DepthFit.hpp"
#include "detect/ImageFit.hpp"
#include "detect/PoseDrawing.hpp"
#include "detect/PoseJson.hpp"
#include "detect/PoseLayout.hpp"
#include "detect/SimccDecode.hpp"
#include "detect/YoloxDecode.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

// Detectors: the catalog, the geometry between an image and a model's input,
// the two decoders, the skeleton's layout and what is drawn of it.
// The detailer's rules: what is redrawn, in which part of the image, through
// which mask (detail/DetailPlan.hpp).
void testDetailPlan() {
    using namespace detail;
    const auto throws = [](const auto& call) {
        try { call(); } catch (const std::exception&) { return true; }
        return false;
    };
    const auto near = [](float a, float b) { return std::fabs(a - b) < 0.01f; };

    // ── Regions from a pose ──
    {
        // A face whose points fill 0.40 to 0.60 across and 0.20 to 0.40 down, in
        // an image of 1000 x 500: 200 x 100 pixels from (400, 100).
        detect::Person person;
        for (std::size_t i = 0; i < detect::kFacePoints; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(detect::kFacePoints - 1);
            person.face[i] = {0.40f + 0.20f * t, i % 2 ? 0.20f : 0.40f, 0.8f};
        }
        detect::Pose pose;
        pose.people.push_back(person);
        const auto regions = regionsOf(pose, 1000, 500, {});
        CHECK(regions.size() == 1 && regions[0].kind == Kind::Face);
        // A fifth more on each side, 45 % more above (the forehead), 15 % below.
        const detect::PixelBox& b = regions[0].box;
        CHECK(near(b.x0, 360.0f) && near(b.x1, 640.0f) && near(b.y0, 55.0f) && near(b.y1, 215.0f));
        CHECK(near(b.score, 0.8f));

        // Too few points seen: no face. Points under the visible score do not count.
        detect::Pose faint = pose;
        for (std::size_t i = kMinFacePoints - 1; i < detect::kFacePoints; ++i) faint.people[0].face[i].score = 0.1f;
        CHECK(regionsOf(faint, 1000, 500, {}).empty());
        faint.people[0].face[kMinFacePoints - 1].score = 0.5f;
        CHECK(regionsOf(faint, 1000, 500, {}).size() == 1);

        // Hands only when asked; faces first, then left and right hands.
        for (std::size_t i = 0; i < detect::kHandPoints; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(detect::kHandPoints - 1);
            pose.people[0].rightHand[i] = {0.10f + 0.05f * t, 0.80f + 0.10f * t, 0.9f};
        }
        CHECK(regionsOf(pose, 1000, 500, {}).size() == 1);
        const auto both = regionsOf(pose, 1000, 500, {true, true});
        CHECK(both.size() == 2 && both[0].kind == Kind::Face && both[1].kind == Kind::Hand);
        // 50 x 50 pixels from (100, 400), 30 % more on each side, kept inside the image.
        CHECK(near(both[1].box.x0, 85.0f) && near(both[1].box.x1, 165.0f)
              && near(both[1].box.y0, 385.0f) && near(both[1].box.y1, 465.0f));
        CHECK(regionsOf(pose, 1000, 500, {false, true}).size() == 1);
        CHECK(regionsOf(pose, 1000, 500, {false, false}).empty());

        // Both hands found at nearly the same place are one hand: the better seen.
        detect::Pose twice = pose;
        for (std::size_t i = 0; i < detect::kHandPoints; ++i) {
            twice.people[0].leftHand[i] = twice.people[0].rightHand[i];
            twice.people[0].leftHand[i].x += 0.004f;
            twice.people[0].leftHand[i].score = 0.5f;
        }
        const auto once = regionsOf(twice, 1000, 500, {false, true});
        CHECK(once.size() == 1 && near(once[0].box.score, 0.9f) && near(once[0].box.x0, 85.0f));
        // Apart, they are two.
        for (auto& k : twice.people[0].leftHand) k.x += 0.3f;
        CHECK(regionsOf(twice, 1000, 500, {false, true}).size() == 2);

        // The largest face first, whatever the order of the people.
        detect::Pose crowd;
        detect::Person smallOne = person;
        for (auto& k : smallOne.face) { k.x = 0.1f + (k.x - 0.4f) * 0.25f; k.y = 0.6f + (k.y - 0.2f) * 0.25f; }
        crowd.people = {smallOne, person};
        const auto faces = regionsOf(crowd, 1000, 500, {});
        CHECK(faces.size() == 2 && near(faces[0].box.x0, 360.0f) && faces[1].box.x1 < 200.0f);

        // A box that would leave the image stops at its edge; a tiny one is no region.
        detect::Pose corner = pose;
        for (auto& k : corner.people[0].face) { k.x -= 0.40f; k.y -= 0.20f; }
        const auto atCorner = regionsOf(corner, 1000, 500, {});
        CHECK(atCorner.size() == 1 && atCorner[0].box.x0 == 0.0f && atCorner[0].box.y0 == 0.0f);
        CHECK(regionsOf(pose, 20, 10, {}).empty());
        CHECK(regionsOf(detect::Pose{}, 1000, 500, {true, true}).empty());
        CHECK(std::string(kindName(Kind::Face)) == "face" && std::string(kindName(Kind::Hand)) == "hand");
    }

    // ── The area around a box ──
    {
        // 100 x 80 around (500, 300): twice the larger side, square for a square run.
        const detect::PixelBox box{450.0f, 260.0f, 550.0f, 340.0f, 1.0f};
        CHECK(areaAround(box, 1024, 1024, 512, 512) == (Area{400, 200, 200, 200}));
        // A run that is not square gives its shape to the area.
        CHECK(areaAround(box, 1024, 1024, 768, 512) == (Area{380, 220, 240, 160}));
        CHECK(areaAround(box, 1024, 1024, 512, 768) == (Area{400, 150, 200, 300}));
        // Near an edge the area moves inside rather than shrinking.
        const detect::PixelBox edge{0.0f, 0.0f, 100.0f, 100.0f, 1.0f};
        CHECK(areaAround(edge, 1024, 1024, 512, 512) == (Area{0, 0, 200, 200}));
        const detect::PixelBox far{950.0f, 950.0f, 1024.0f, 1024.0f, 1.0f};
        CHECK(areaAround(far, 1024, 1024, 512, 512) == (Area{876, 876, 148, 148}));
        // An image too small for it: the largest area of the run's shape.
        const detect::PixelBox big{100.0f, 50.0f, 500.0f, 350.0f, 1.0f};
        CHECK(areaAround(big, 600, 400, 512, 512) == (Area{100, 0, 400, 400}));
        CHECK(areaAround(box, 1024, 1024, 512, 512, 3.0f) == (Area{350, 150, 300, 300}));
        CHECK(throws([&] { areaAround(detect::PixelBox{5.0f, 5.0f, 5.0f, 9.0f, 1.0f}, 100, 100, 512, 512); }));
        CHECK(throws([&] { areaAround(box, 0, 100, 512, 512); }));
        CHECK(throws([&] { areaAround(box, 1024, 1024, 512, 0); }));
    }

    // ── Worth redrawing ──
    {
        CHECK(gains(Area{0, 0, 200, 200}, 512, 512));
        CHECK(gains(Area{0, 0, 409, 409}, 512, 512));
        CHECK(!gains(Area{0, 0, 410, 410}, 512, 512));   // under a quarter more
        CHECK(!gains(Area{0, 0, 600, 600}, 512, 512));
        CHECK(gains(Area{0, 0, 600, 600}, 1024, 1024));
        CHECK(!gains(Area{}, 512, 512));
    }

    // ── The mask of a box in its area ──
    {
        // The box is the middle half of its area: an ellipse of radius 4 in a mask of 16.
        const Area area{400, 200, 200, 200};
        const detect::PixelBox box{450.0f, 250.0f, 550.0f, 350.0f, 1.0f};
        const auto mask = areaMask(box, area, 16, 16);
        CHECK(mask.size() == 256);
        const auto at = [&](int x, int y) { return mask[static_cast<std::size_t>(y) * 16 + x]; };
        CHECK(at(8, 8) == 255 && at(7, 7) == 255 && at(4, 8) == 255 && at(11, 7) == 255);
        CHECK(at(3, 8) == 0 && at(12, 8) == 0 && at(8, 3) == 0 && at(8, 12) == 0);
        CHECK(at(4, 4) == 0 && at(11, 11) == 0);   // the corners of the box are outside the ellipse
        CHECK(at(0, 0) == 0 && at(15, 15) == 0);
        // Stretched with the area: a mask that is not square.
        const auto wide = areaMask(box, area, 32, 16);
        CHECK(wide.size() == 512 && wide[8 * 32 + 9] == 255 && wide[8 * 32 + 7] == 0);
        // A box that leaves its area is cut at the edge, not an error.
        const auto cut = areaMask(detect::PixelBox{300.0f, 250.0f, 500.0f, 350.0f, 1.0f}, area, 16, 16);
        CHECK(cut[8 * 16 + 0] == 255 && cut[8 * 16 + 9] == 0);
        CHECK(areaMask(box, area, 0, 16).empty());
    }
}

void testDetection(const fs::path& tmp) {
    using namespace detect;
    const auto near = [](float a, float b) { return std::fabs(a - b) < 1e-3f; };
    const auto throws = [](const auto& call) {
        try { call(); } catch (const std::exception&) { return true; }
        return false;
    };

    // ── An image fitted in a detector's input, and back ──
    {
        const Letterbox fit = letterbox(1024, 512, 640, 640);
        CHECK(near(fit.ratio, 0.625f) && fit.contentW == 640 && fit.contentH == 320);
        const Letterbox tall = letterbox(300, 900, 640, 640);
        CHECK(tall.contentH == 640 && tall.contentW == 213);
        const PixelBox back = toImage(PixelBox{64.0f, 32.0f, 320.0f, 160.0f, 0.9f}, fit, 1024, 512);
        CHECK(near(back.x0, 102.4f) && near(back.y0, 51.2f) && near(back.x1, 512.0f) && near(back.y1, 256.0f));
        CHECK(back.score == 0.9f);
        const PixelBox outside = toImage(PixelBox{-20.0f, -5.0f, 700.0f, 400.0f, 0.5f}, fit, 1024, 512);
        CHECK(outside.x0 == 0.0f && outside.y0 == 0.0f && outside.x1 == 1024.0f && outside.y1 == 512.0f);
        CHECK(throws([] { letterbox(0, 10, 640, 640); }));
    }
    {
        // A box of 100 x 200 around (150, 200), shown with a quarter more, in a 288 x 384 input.
        const Crop crop = personCrop(PixelBox{100.0f, 100.0f, 200.0f, 300.0f, 1.0f}, 288, 384, 1.25f);
        CHECK(near(crop.width, 187.5f) && near(crop.height, 250.0f));
        CHECK(near(crop.left, 56.25f) && near(crop.top, 75.0f));
        const PixelPoint centre = toImage(PixelPoint{144.0f, 192.0f, 0.7f}, crop, 288, 384);
        CHECK(near(centre.x, 150.0f) && near(centre.y, 200.0f) && centre.score == 0.7f);
        const PixelPoint corner = toImage(PixelPoint{0.0f, 0.0f, 1.0f}, crop, 288, 384);
        CHECK(near(corner.x, 56.25f) && near(corner.y, 75.0f));
        // A wide box takes the input's shape by growing in height.
        const Crop wide = personCrop(PixelBox{0.0f, 0.0f, 300.0f, 100.0f, 1.0f}, 288, 384, 1.0f);
        CHECK(near(wide.width, 300.0f) && near(wide.height, 400.0f) && near(wide.top, -150.0f));
        CHECK(throws([] { personCrop(PixelBox{5.0f, 5.0f, 5.0f, 9.0f, 1.0f}, 288, 384, 1.25f); }));
    }

    // ── Person boxes from a YOLOX output ──
    {
        // An input of 64 x 64: grids of 8x8, 4x4 and 2x2 cells = 84 rows; two classes.
        constexpr std::size_t rows = 84, cols = 7;
        std::vector<float> out(rows * cols, 0.0f);
        const auto set = [&](std::size_t row, std::array<float, cols> v) {
            std::copy(v.begin(), v.end(), out.begin() + static_cast<std::ptrdiff_t>(row * cols));
        };
        // Cell (2, 3) of the first grid: centre (20, 28), 16 x 32, score 0.9 x 0.8.
        set(3 * 8 + 2, {0.5f, 0.5f, std::log(2.0f), std::log(4.0f), 0.9f, 0.8f, 0.1f});
        // The same object seen by the second grid, with a lower score.
        set(64 + 1 * 4 + 1, {0.25f, 0.75f, 0.0f, std::log(2.0f), 0.5f, 1.0f, 0.0f});
        // Another object, of the other class only.
        set(7 * 8 + 7, {0.5f, 0.5f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f});
        // A weak one elsewhere: a candidate, but under the final threshold.
        set(0, {0.5f, 0.5f, 0.0f, 0.0f, 0.5f, 0.4f, 0.0f});
        // A second person, in the last grid: centre (48, 48), 32 x 32, score 0.6.
        set(64 + 16 + 1 * 2 + 1, {0.5f, 0.5f, 0.0f, 0.0f, 1.0f, 0.6f, 0.0f});

        const std::vector<PixelBox> boxes = decodeYolox(out.data(), rows, cols, 64, 64, YoloxParams{}).orThrow();
        CHECK(boxes.size() == 2);
        if (boxes.size() == 2) {
            CHECK(near(boxes[0].score, 0.72f) && near(boxes[0].x0, 12.0f) && near(boxes[0].y0, 12.0f)
                  && near(boxes[0].x1, 28.0f) && near(boxes[0].y1, 44.0f));
            CHECK(near(boxes[1].score, 0.6f) && near(boxes[1].x0, 32.0f) && near(boxes[1].x1, 64.0f));
        }
        YoloxParams other;
        other.classIndex = 1;
        const auto others = decodeYolox(out.data(), rows, cols, 64, 64, other).orThrow();
        CHECK(others.size() == 1 && near(others[0].x0, 56.0f) && near(others[0].x1, 64.0f));
        YoloxParams all;
        all.scoreMin = 0.15f;
        CHECK(decodeYolox(out.data(), rows, cols, 64, 64, all).orThrow().size() == 3);   // the weak one too
        CHECK(!decodeYolox(out.data(), rows - 1, cols, 64, 64, YoloxParams{}));
        CHECK(!decodeYolox(out.data(), rows, 5, 64, 64, YoloxParams{}));   // no class
        other.classIndex = 2;
        CHECK(!decodeYolox(out.data(), rows, cols, 64, 64, other));
        CHECK(throws([&] { (void)decodeYolox(nullptr, rows, cols, 64, 64, YoloxParams{}); }));   // the caller's fault

        // Overlap removal keeps the best of a group and what does not overlap.
        const auto kept = nonMaxSuppression({{0, 0, 10, 10, 0.5f}, {1, 1, 11, 11, 0.9f},
                                             {50, 50, 60, 60, 0.2f}, {0, 0, 10, 10, 0.4f}}, 0.45f);
        CHECK(kept.size() == 2 && kept[0].score == 0.9f && kept[1].score == 0.2f);
        CHECK(nonMaxSuppression({}, 0.45f).empty());
    }

    // ── Joints from a SimCC output ──
    {
        // Two points, 8 bins along the width, 6 along the height, 2 bins per pixel.
        std::vector<float> xs(2 * 8, 0.0f), ys(2 * 6, 0.0f);
        xs[5] = 0.8f; ys[2] = 0.6f;            // point 0: bins 5 and 2
        xs[8 + 7] = 0.2f; ys[6 + 0] = 0.9f;    // point 1: bins 7 and 0
        const auto points = decodeSimcc(xs.data(), 8, ys.data(), 6, 2, 2.0f).orThrow();
        CHECK(points.size() == 2);
        if (points.size() == 2) {
            CHECK(near(points[0].x, 2.5f) && near(points[0].y, 1.0f) && near(points[0].score, 0.6f));
            CHECK(near(points[1].x, 3.5f) && near(points[1].y, 0.0f) && near(points[1].score, 0.2f));
        }
        xs[5] = 7.0f; ys[2] = 3.0f;            // scores above 1 are kept in 0 to 1
        CHECK(decodeSimcc(xs.data(), 8, ys.data(), 6, 2, 2.0f).orThrow()[0].score == 1.0f);
        CHECK(throws([&] { (void)decodeSimcc(xs.data(), 8, ys.data(), 6, 2, 0.0f); }));   // the caller's fault
        CHECK(throws([&] { (void)decodeSimcc(nullptr, 8, ys.data(), 6, 2, 2.0f); }));
        CHECK(!decodeSimcc(xs.data(), 0, ys.data(), 6, 2, 2.0f));                         // the model's
    }

    // ── The model's 133 points as a person ──
    Person everyone;
    {
        std::vector<Keypoint> points(kCocoWholeBodyPoints);
        for (std::size_t i = 0; i < points.size(); ++i)
            points[i] = {static_cast<float>(i) / 200.0f, static_cast<float>(i) / 400.0f, 0.9f};
        const auto at = [](std::size_t i) { return static_cast<float>(i) / 200.0f; };
        const Person p = personFromCocoWholeBody(points).orThrow();
        everyone = p;
        CHECK(near(p.body[Nose].x, at(0)) && near(p.body[RightShoulder].x, at(6)) && near(p.body[LeftShoulder].x, at(5)));
        CHECK(near(p.body[RightElbow].x, at(8)) && near(p.body[RightWrist].x, at(10)));
        CHECK(near(p.body[LeftElbow].x, at(7)) && near(p.body[LeftWrist].x, at(9)));
        CHECK(near(p.body[RightHip].x, at(12)) && near(p.body[RightKnee].x, at(14)) && near(p.body[RightAnkle].x, at(16)));
        CHECK(near(p.body[LeftHip].x, at(11)) && near(p.body[LeftKnee].x, at(13)) && near(p.body[LeftAnkle].x, at(15)));
        CHECK(near(p.body[RightEye].x, at(2)) && near(p.body[LeftEye].x, at(1)));
        CHECK(near(p.body[RightEar].x, at(4)) && near(p.body[LeftEar].x, at(3)));
        // The neck: the middle of the two shoulders.
        CHECK(near(p.body[Neck].x, 5.5f / 200.0f) && near(p.body[Neck].y, 5.5f / 400.0f) && near(p.body[Neck].score, 0.9f));
        CHECK(near(p.feet[0].x, at(17)) && near(p.feet[5].x, at(22)));
        CHECK(near(p.face[0].x, at(23)) && near(p.face[67].x, at(90)));
        CHECK(near(p.leftHand[0].x, at(91)) && near(p.leftHand[20].x, at(111)));
        CHECK(near(p.rightHand[0].x, at(112)) && near(p.rightHand[20].x, at(132)));

        points[5].score = 0.5f;                          // the neck is as sure as the less sure shoulder
        CHECK(near(personFromCocoWholeBody(points).orThrow().body[Neck].score, 0.5f));
        points[6].score = 0.1f;                          // one shoulder not seen: no neck
        CHECK(personFromCocoWholeBody(points).orThrow().body[Neck].score == 0.0f);
        points.pop_back();
        CHECK(!personFromCocoWholeBody(points));
        CHECK(knownLayout("coco-wholebody-133") && !knownLayout("coco-17") && !knownLayout(""));
    }

    // ── What is drawn of a pose ──
    {
        CHECK(thicknessFor(499, 300) == 1.0f && thicknessFor(512, 512) == 2.0f);
        CHECK(thicknessFor(1024, 768) == 3.0f && thicknessFor(600, 2000) == 4.0f);

        Pose pose;
        pose.people.push_back(everyone);
        const PoseDrawing body = layoutPose(pose, 1024, 1024);
        CHECK(body.limbs.size() == 17 && body.joints.size() == 18);
        CHECK(body.handLines.empty() && body.handDots.empty() && body.faceDots.empty());
        if (body.limbs.size() == 17 && body.joints.size() == 18) {
            // Neck to right shoulder, in the darkened first colour, 12 pixels of half width at 1024.
            const Limb& first = body.limbs[0];
            CHECK(near(first.x0, everyone.body[Neck].x * 1024.0f) && near(first.x1, everyone.body[RightShoulder].x * 1024.0f));
            CHECK((first.color == Rgb{153, 0, 0}) && first.halfWidth == 12.0f);
            CHECK((body.limbs[16].color == Rgb{153, 0, 102}));
            CHECK((body.joints[0].color == Rgb{255, 0, 0}) && body.joints[0].radius == 12.0f);
            CHECK((body.joints[17].color == Rgb{255, 0, 85}));
            CHECK(near(body.joints[Nose].y, everyone.body[Nose].y * 1024.0f));
        }
        CHECK(layoutPose(pose, 400, 400).limbs[0].halfWidth == 4.0f);          // the original thickness
        DrawOptions thin;
        thin.thickness = 1.5f;
        CHECK(layoutPose(pose, 1024, 1024, thin).limbs[0].halfWidth == 6.0f);  // set by the caller

        // A wrist that is not seen takes its limb with it, and nothing else.
        pose.people[0].body[RightWrist].score = 0.1f;
        const PoseDrawing noWrist = layoutPose(pose, 512, 512);
        CHECK(noWrist.limbs.size() == 16 && noWrist.joints.size() == 17);
        // No neck: the five limbs that start from it go.
        pose.people[0].body[Neck].score = 0.0f;
        CHECK(layoutPose(pose, 512, 512).limbs.size() == 11);

        DrawOptions withHands;
        withHands.hands = true;
        const PoseDrawing hands = layoutPose(pose, 512, 512, withHands);
        CHECK(hands.handLines.size() == 40 && hands.handDots.size() == 42 && hands.faceDots.empty());
        if (hands.handLines.size() == 40) {
            CHECK((hands.handLines[0].color == Rgb{255, 0, 0}) && hands.handLines[0].width == 4.0f);
            CHECK((hands.handLines[10].color == Rgb{0, 255, 255}));       // half way round the colours
        }
        DrawOptions withFace;
        withFace.face = true;
        CHECK(layoutPose(pose, 512, 512, withFace).faceDots.size() == 68);

        pose.people.push_back(everyone);                                   // two people
        CHECK(layoutPose(pose, 512, 512).limbs.size() == 11 + 17);
        CHECK(layoutPose(Pose{}, 512, 512).limbs.empty());
        CHECK(throws([&] { layoutPose(pose, 0, 512); }));
    }

    // ── A pose as JSON ──
    {
        Pose pose;
        pose.personFound = false;
        everyone.box = {0.1f, 0.2f, 0.9f, 0.95f, 0.76f};
        pose.people.push_back(everyone);
        const nlohmann::json j = poseToJson(pose);
        CHECK(j.at("personFound") == false && j.at("people").size() == 1);
        CHECK(j.at("people")[0].at("body").size() == 18 && j.at("people")[0].at("leftHand").size() == 21);
        CHECK(j.at("people")[0].at("face").size() == 68 && j.at("people")[0].at("feet").size() == 6);
        const auto back = poseFromJson(j);
        CHECK(back.has_value());
        if (back) {
            CHECK(!back->personFound && back->people.size() == 1);
            CHECK(near(back->people[0].box.x1, 0.9f) && near(back->people[0].box.score, 0.76f));
            CHECK(near(back->people[0].body[Neck].x, everyone.body[Neck].x));
            CHECK(near(back->people[0].rightHand[20].y, everyone.rightHand[20].y));
            CHECK(poseToJson(*back) == j);                 // written the same again
        }
        CHECK(poseToJson(Pose{}).dump() == R"({"people":[],"personFound":true})");
        CHECK(!poseFromJson(nlohmann::json::parse("[]")));
        CHECK(!poseFromJson(nlohmann::json::parse(R"({"people": 3})")));
        nlohmann::json broken = j;
        broken["people"][0]["body"].erase(0);              // 17 points
        CHECK(!poseFromJson(broken));
        broken = j;
        broken["people"][0]["box"] = {0.1, 0.2};
        CHECK(!poseFromJson(broken));
    }

    // ── Depth: the size the model is given, and its output as 0 to 1 ──
    {
        CHECK((depthInputSize(512, 512, 518, 14, 1036) == InputSize{518, 518}));
        CHECK((depthInputSize(1024, 1024, 518, 14, 1036) == InputSize{518, 518}));
        CHECK((depthInputSize(1024, 768, 518, 14, 1036) == InputSize{686, 518}));     // 690.7 -> 49 x 14
        CHECK((depthInputSize(768, 1024, 518, 14, 1036) == InputSize{518, 686}));
        CHECK((depthInputSize(4000, 1000, 518, 14, 1036) == InputSize{1036, 266}));   // long side held at maxSide: 259 -> 19 x 14
        CHECK((depthInputSize(100, 5000, 518, 14, 1036) == InputSize{14, 1036}));     // 20.7 -> 1 x 14
        CHECK((depthInputSize(5000, 20, 518, 14, 1036) == InputSize{1036, 14}));      // never under one multiple
        CHECK((depthInputSize(640, 480, 384, 32, 768) == InputSize{512, 384}));
        CHECK((depthInputSize(300, 200, 100, 1, 1000) == InputSize{150, 100}));
        CHECK(throws([] { depthInputSize(0, 10, 518, 14, 1036); }));
        CHECK(throws([] { depthInputSize(10, 10, 518, 0, 1036); }));
        CHECK(throws([] { depthInputSize(10, 10, 518, 14, 500); }));

        std::vector<float> values{2.0f, 4.0f, 3.0f, 6.0f};
        normalizeNearness(values);
        CHECK(values[0] == 0.0f && near(values[1], 0.5f) && near(values[2], 0.25f) && values[3] == 1.0f);
        std::vector<float> flat{5.0f, 5.0f, 5.0f};
        normalizeNearness(flat);
        CHECK(flat[0] == 0.0f && flat[1] == 0.0f && flat[2] == 0.0f);
        std::vector<float> broken{1.0f, std::nanf(""), 3.0f, std::numeric_limits<float>::infinity()};
        normalizeNearness(broken);
        CHECK(broken[0] == 0.0f && broken[1] == 0.0f && broken[2] == 1.0f && broken[3] == 0.0f);
        std::vector<float> none;
        normalizeNearness(none);
        CHECK(none.empty());
    }

    // ── The detectors installed ──
    {
        const fs::path root = tmp / "detectors";
        fs::remove_all(root);
        const auto write = [](const fs::path& p, const std::string& body) {
            fs::create_directories(p.parent_path());
            std::ofstream f(p, std::ios::binary);
            f << body;
        };
        const auto reason = [&](const fs::path& dir) {
            if (const auto described = describe(dir); !described) return described.failure().userText;
            return std::string("no error");
        };
        const std::string good = R"({"kind": "detector", "task": "pose", "name": "Test pose",
            "person": {"onnx": "p.onnx", "format": "yolox", "size": [640, 320], "channels": "bgr",
                       "mean": [0, 0, 0], "scale": [1, 1, 1], "scoreMin": 0.5},
            "keypoints": {"onnx": "k.onnx", "format": "simcc", "size": [192, 256], "channels": "rgb",
                          "mean": [1, 2, 3], "scale": [4, 5, 6], "layout": "coco-wholebody-133"},
            "license": "Apache-2.0"})";
        const auto make = [&](const std::string& id, const std::string& description, bool withModels = true) {
            write(root / id / "detector.json", description);
            if (withModels) { write(root / id / "p.onnx", "x"); write(root / id / "k.onnx", "x"); }
            return root / id;
        };
        const auto edited = [&](const std::string& from, const std::string& to) {
            std::string s = good;
            const auto at = s.find(from);
            CHECK(at != std::string::npos);
            if (at != std::string::npos) s.replace(at, from.size(), to);
            return s;
        };

        const DetectorInfo info = describe(make("b_good", good)).orThrow();
        const StageInfo& person    = poseModels(info).person;
        const StageInfo& keypoints = poseModels(info).keypoints;
        CHECK(info.id == "b_good" && info.name == "Test pose" && info.task == Task::Pose);
        CHECK(info.license == "Apache-2.0" && info.description.empty());
        CHECK(person.format == "yolox" && person.inputW == 640 && person.inputH == 320);
        CHECK(!person.rgb && person.scoreMin == 0.5f && person.nms == 0.45f && person.pad == 114);
        CHECK(fs::path(person.onnxFile) == root / "b_good" / "p.onnx");
        CHECK(keypoints.format == "simcc" && keypoints.inputW == 192 && keypoints.inputH == 256);
        CHECK(keypoints.rgb && keypoints.split == 2.0f && keypoints.boxPadding == 1.25f);
        CHECK((keypoints.mean == std::array<float, 3>{1.0f, 2.0f, 3.0f}));
        CHECK((keypoints.scale == std::array<float, 3>{4.0f, 5.0f, 6.0f}));
        CHECK(describe(root / "b_good" / "").orThrow().id == "b_good");          // a separator at the end

        // Each of these says what is wrong, and names the folder.
        CHECK(reason(make("no_models", good, false)).find("no_models: person: the model file p.onnx is not there")
              != std::string::npos);
        CHECK(reason(make("other_format", edited(R"("format": "yolox")", R"("format": "yolov8")")))
              .find("format \"yolov8\" is not one this version reads") != std::string::npos);
        CHECK(reason(make("other_layout", edited("coco-wholebody-133", "coco-17")))
              .find("layout \"coco-17\"") != std::string::npos);
        CHECK(reason(make("other_task", edited(R"("task": "pose")", R"("task": "faces")")))
              .find("task \"faces\" is not one this version knows") != std::string::npos);
        CHECK(reason(make("not_detector", edited(R"("kind": "detector")", R"("kind": "controlnet")")))
              .find("\"kind\" is not \"detector\"") != std::string::npos);
        CHECK(reason(make("bad_size", edited("[640, 320]", "[640, 330]"))).find("not a multiple of 32") != std::string::npos);
        CHECK(reason(make("no_size", edited(R"("size": [192, 256], )", ""))).find("keypoints: \"size\" is missing")
              != std::string::npos);
        CHECK(reason(make("bad_channels", edited(R"("channels": "bgr")", R"("channels": "grb")")))
              .find("neither \"rgb\" nor \"bgr\"") != std::string::npos);
        CHECK(reason(make("zero_scale", edited("[4, 5, 6]", "[4, 0, 6]"))).find("not positive") != std::string::npos);
        CHECK(reason(make("bad_threshold", edited(R"("scoreMin": 0.5)", R"("scoreMin": 1.5)")))
              .find("\"scoreMin\" is out of range") != std::string::npos);
        CHECK(reason(make("path_out", edited(R"("onnx": "p.onnx")", R"("onnx": "../b_good/p.onnx")")))
              .find("file name inside the folder") != std::string::npos);
        CHECK(reason(make("no_keypoints", edited(R"("keypoints")", R"("joints")"))).find("\"keypoints\" is missing")
              != std::string::npos);
        CHECK(reason(make("not_json", "{ not json")).find("not a JSON object") != std::string::npos);
        CHECK(reason(root / "nowhere").find("no detector.json") != std::string::npos);

        // A depth detector: one model, no fixed size.
        const std::string depthGood = R"({"kind": "detector", "task": "depth", "name": "Test depth",
            "depth": {"onnx": "k.onnx", "format": "depth-map", "side": 518, "multiple": 14, "maxSide": 1036,
                      "channels": "rgb", "mean": [1, 2, 3], "scale": [4, 5, 6]}})";
        const auto depthEdited = [&](const std::string& from, const std::string& to) {
            std::string s = depthGood;
            const auto at = s.find(from);
            CHECK(at != std::string::npos);
            if (at != std::string::npos) s.replace(at, from.size(), to);
            return s;
        };
        {
            const DetectorInfo d = describe(make("c_depth", depthGood)).orThrow();
            CHECK(d.task == Task::Depth && d.name == "Test depth");
            const StageInfo& stage = depthModel(d).depth;
            CHECK(stage.format == "depth-map" && stage.side == 518 && stage.multiple == 14 && stage.maxSide == 1036);
            CHECK(stage.rgb && (stage.mean == std::array<float, 3>{1.0f, 2.0f, 3.0f}));
            CHECK(fs::path(stage.onnxFile) == root / "c_depth" / "k.onnx");
            CHECK(throws([&] { poseModels(d); }) && !throws([&] { poseModels(info); }) && throws([&] { depthModel(info); }));
            // maxSide left out: twice the side.
            CHECK(depthModel(describe(make("c_depth_defaults", depthEdited(R"("maxSide": 1036,)", ""))).orThrow()).depth.maxSide == 1036);
        }
        CHECK(reason(make("depth_no_side", depthEdited(R"("side": 518, )", ""))).find("depth: \"side\" is missing")
              != std::string::npos);
        CHECK(reason(make("depth_bad_side", depthEdited(R"("side": 518)", R"("side": 520)")))
              .find("\"side\" is not a multiple of \"multiple\"") != std::string::npos);
        CHECK(reason(make("depth_as_pose", depthEdited(R"("task": "depth")", R"("task": "pose")")))
              .find("\"person\" is missing") != std::string::npos);
        CHECK(std::string(taskName(Task::Pose)) == "pose" && std::string(taskName(Task::Depth)) == "depth");

        make("a_good", edited("Test pose", "First"));
        fs::create_directories(root / "not_a_detector");               // no detector.json: left out silently
        write(root / "a_file.txt", "x");
        const Catalog catalog = scan(root);
        CHECK(catalog.detectors.size() == 4 && catalog.rejected.size() == 16);
        if (catalog.detectors.size() == 4) {
            CHECK(catalog.detectors[0].id == "a_good" && catalog.detectors[1].id == "b_good");
            CHECK(catalog.detectors[2].id == "c_depth" && catalog.detectors[3].id == "c_depth_defaults");
            CHECK(select(catalog.detectors, Task::Pose, "b_good") == &catalog.detectors[1]);
            CHECK(select(catalog.detectors, Task::Pose, "") == &catalog.detectors[0]);
            CHECK(select(catalog.detectors, Task::Pose, "gone") == &catalog.detectors[0]);
            // By task: a depth detector is never the answer for a pose, and the other way.
            CHECK(select(catalog.detectors, Task::Depth, "") == &catalog.detectors[2]);
            CHECK(select(catalog.detectors, Task::Depth, "b_good") == &catalog.detectors[2]);
            CHECK(select(catalog.detectors, Task::Pose, "c_depth") == &catalog.detectors[0]);
        }
        if (!catalog.rejected.empty()) CHECK(catalog.rejected[0].id == "bad_channels");
        CHECK(select({}, Task::Pose, "x") == nullptr);
        const Catalog none = scan(root / "nowhere");
        CHECK(none.detectors.empty() && none.rejected.empty());

        // The description file the repository ships is a usable one.
        const fs::path shipped = fs::path(DETECTORS_SOURCE_DIR) / "dwpose" / "detector.json";
        std::ifstream f(shipped, std::ios::binary);
        const std::string body((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        CHECK(!body.empty());
        write(root / "dwpose" / "detector.json", body);
        write(root / "dwpose" / "yolox_l.onnx", "x");
        write(root / "dwpose" / "dw-ll_ucoco_384.onnx", "x");
        CHECK(reason(root / "dwpose") == "no error");
        if (reason(root / "dwpose") == "no error") {
            const DetectorInfo dw = describe(root / "dwpose").orThrow();
            const PoseModels& m = poseModels(dw);
            CHECK(m.person.inputW == 640 && m.person.inputH == 640 && !m.person.rgb && m.person.classIndex == 0);
            CHECK(m.keypoints.inputW == 288 && m.keypoints.inputH == 384 && m.keypoints.rgb);
            CHECK(near(m.keypoints.mean[0], 123.675f) && near(m.keypoints.scale[2], 57.375f));
            CHECK(throws([&] { depthModel(dw); }));
            // A detector of the other task is the caller's mistake: every path
            // picks its detector by task (detect::select).
            CHECK(throwsLogicError([&] { (void)depthModel(dw); }));
            CHECK(!dw.license.empty() && !dw.source.empty());
        }
        const fs::path shippedDepth = fs::path(DETECTORS_SOURCE_DIR) / "depth_anything_v2_small" / "detector.json";
        std::ifstream fd(shippedDepth, std::ios::binary);
        const std::string depthBody((std::istreambuf_iterator<char>(fd)), std::istreambuf_iterator<char>());
        CHECK(!depthBody.empty());
        write(root / "depth_anything_v2_small" / "detector.json", depthBody);
        write(root / "depth_anything_v2_small" / "depth_anything_v2_vits.onnx", "x");
        CHECK(reason(root / "depth_anything_v2_small") == "no error");
        if (reason(root / "depth_anything_v2_small") == "no error") {
            const DetectorInfo da = describe(root / "depth_anything_v2_small").orThrow();
            CHECK(da.task == Task::Depth && depthModel(da).depth.side == 518 && depthModel(da).depth.multiple == 14);
            CHECK(depthModel(da).depth.rgb && near(depthModel(da).depth.mean[0], 123.675f) && !da.license.empty());
        }
    }
}
