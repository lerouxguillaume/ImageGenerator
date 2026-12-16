#include "TestSupport.hpp"

#include "gallery/ImageFile.hpp"
#include "gallery/OutputGallery.hpp"
#include "gallery/RecordHistory.hpp"
#include "gallery/RecordSummary.hpp"
#include "gallery/ThumbCache.hpp"
#include "gallery/Trash.hpp"
#include "gallery/WorkQueue.hpp"
#include "gallery/Favourites.hpp"
#include "library/Compare.hpp"
#include "library/Filter.hpp"
#include "library/ImageList.hpp"
#include "library/Selection.hpp"
#include "library/View.hpp"
#include "platform/ExecutablePath.hpp"
#include "sampling/SdSampler.hpp"
#include "sd/core/RecordParams.hpp"
#include "zoom/ImageZoom.hpp"
#include "prompt/PromptJson.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

void testGallery(const fs::path& tmp) {
    const fs::path out = tmp / "gallery_out";
    fs::create_directories(out / "sub");
    const auto touch = [](const fs::path& p, int ageSeconds) {
        { std::ofstream f(p); f << "x"; }
        fs::last_write_time(p, fs::file_time_type::clock::now() - std::chrono::seconds(ageSeconds));
    };
    touch(out / "img_old.png", 300);
    touch(out / "img_new.png", 10);
    touch(out / "photo.jpg", 100);
    touch(out / "scan.jpeg", 200);
    touch(out / "notes.txt", 1);          // not an image
    touch(out / ".gitkeep", 1);
    touch(out / "sub" / "nested.png", 1); // the scan is flat
    fs::create_directories(out / "folder.png");   // a directory named like an image

    const auto entries = gallery::scan(out);
    CHECK(entries.size() == 4);
    if (entries.size() == 4) {
        CHECK(entries[0].filename == "img_new.png" && entries[1].filename == "photo.jpg");
        CHECK(entries[2].filename == "scan.jpeg"   && entries[3].filename == "img_old.png");
        CHECK(fs::path(entries[0].path) == out / "img_new.png");
    }
    CHECK(gallery::scan(tmp / "does_not_exist").empty());

    // The extension in any case; files of the same time in one order at every
    // scan (by name, descending), whatever order the directory gives them in.
    {
        const fs::path caps = tmp / "gallery_caps";
        fs::create_directories(caps);
        const auto stamp = fs::file_time_type::clock::now() - std::chrono::seconds(50);
        for (const char* name : {"img_7_1.png", "img_7_3.png", "img_7_2.png", "PHOTO.JPG", "Scan.Jpeg", "x.PNG"}) {
            { std::ofstream f(caps / name); f << "x"; }
            fs::last_write_time(caps / name, stamp);
        }
        { std::ofstream f(caps / "NOTES.TXT"); f << "x"; }
        std::vector<std::string> names;
        for (const auto& e : gallery::scan(caps)) names.push_back(e.filename);
        CHECK(names == std::vector<std::string>({"x.PNG", "img_7_3.png", "img_7_2.png", "img_7_1.png",
                                                 "Scan.Jpeg", "PHOTO.JPG"}));
    }

    CHECK(gallery::outputFileName(1796146278229130900LL) == "img_1796146278229130900.png");

    // Single image: the path itself. Batch: _N for every image, the first included.
    CHECK(gallery::batchImagePath("out/img_7.png", 1, 1) == "out/img_7.png");
    CHECK(gallery::batchImagePath("out/img_7.png", 1, 3) == "out/img_7_1.png");
    CHECK(gallery::batchImagePath("out/img_7.png", 3, 3) == "out/img_7_3.png");
    CHECK(gallery::batchImagePath("out/img_7", 2, 3) == "out/img_7_2");

    // A batch stopped part-way: the last image it wrote; none: empty.
    {
        const fs::path part = tmp / "gallery_part";
        fs::create_directories(part);
        const std::string base = (part / "img_9.png").string();
        CHECK(gallery::lastWrittenBatchImage(base, 4).empty());
        for (const char* name : {"img_9_1.png", "img_9_2.png"}) { std::ofstream f(part / name); f << "x"; }
        CHECK(gallery::lastWrittenBatchImage(base, 4) == (part / "img_9_2.png").string());
        CHECK(gallery::lastWrittenBatchImage(base, 1).empty());   // a single run writes img_9.png
        { std::ofstream f(part / "img_9.png"); f << "x"; }
        CHECK(gallery::lastWrittenBatchImage(base, 1) == base);
    }
    CHECK(gallery::batchImagePath("out.dir/img_7", 2, 3) == "out.dir/img_7_2");   // dot in a folder name
    CHECK(gallery::batchImagePath("C:\\out.dir\\img", 2, 2) == "C:\\out.dir\\img_2");

    // Selection after a refresh / after a delete.
    CHECK(gallery::findSelection(entries, (out / "scan.jpeg").string()) == 2);
    CHECK(gallery::findSelection(entries, "gone.png") == 0);
    CHECK(gallery::findSelection(std::vector<gallery::ImageEntry>{}, "x") == -1);
    // After the folder is read again: the image shown stays, nothing selected
    // stays nothing (a file from outside does not take the view), but for the
    // first read of the folder, which shows the newest.
    {
        using gallery::selectionAfterRefresh;
        const std::string shown = (out / "scan.jpeg").string();
        CHECK(selectionAfterRefresh(entries, shown, false) == 2 && selectionAfterRefresh(entries, shown, true) == 2);
        CHECK(selectionAfterRefresh(entries, "", false) == -1);
        CHECK(selectionAfterRefresh(entries, "", true) == 0);
        CHECK(selectionAfterRefresh(entries, "gone.png", false) == 0);   // the image shown was deleted
        CHECK(selectionAfterRefresh(std::vector<gallery::ImageEntry>{}, "", true) == -1);
    }
    if (entries.size() == 4) {
        CHECK(gallery::neighbourPath(entries, 2) == entries[1].path);   // previous (newer) first
        CHECK(gallery::neighbourPath(entries, 0) == entries[1].path);   // no previous: the next
        CHECK(gallery::neighbourPath(entries, -1).empty());
    }
    CHECK(gallery::neighbourPath(std::vector<gallery::ImageEntry>(1), 0).empty());

    // The keys of the gallery. The strip (cols 0): Left / Right, no wrap at the
    // ends, Up / Down move nothing.
    using gallery::Step;
    using gallery::moveSelection;
    CHECK(moveSelection(3, 10, 0, Step::Previous) == 2);
    CHECK(moveSelection(3, 10, 0, Step::Next) == 4);
    CHECK(moveSelection(0, 10, 0, Step::Previous) == 0);
    CHECK(moveSelection(9, 10, 0, Step::Next) == 9);
    CHECK(moveSelection(3, 10, 0, Step::RowUp) == 3);
    CHECK(moveSelection(3, 10, 0, Step::RowDown) == 3);
    CHECK(moveSelection(3, 10, 0, Step::First) == 0);
    CHECK(moveSelection(3, 10, 0, Step::Last) == 9);
    // The grid, 4 in a row: 10 images are rows 0-3, 4-7, 8-9.
    CHECK(moveSelection(5, 10, 4, Step::RowUp) == 1);
    CHECK(moveSelection(1, 10, 4, Step::RowUp) == 1);      // first row: stays
    CHECK(moveSelection(1, 10, 4, Step::RowDown) == 5);
    CHECK(moveSelection(5, 10, 4, Step::RowDown) == 9);
    CHECK(moveSelection(7, 10, 4, Step::RowDown) == 9);    // nothing under it: the last image
    CHECK(moveSelection(8, 10, 4, Step::RowDown) == 8);    // last row: stays
    CHECK(moveSelection(3, 10, 4, Step::Next) == 4);       // Right goes on to the next row
    // Nothing selected: Right and Home select the newest, the others nothing.
    CHECK(moveSelection(-1, 10, 0, Step::Next) == 0);
    CHECK(moveSelection(-1, 10, 4, Step::First) == 0);
    CHECK(moveSelection(-1, 10, 0, Step::Previous) == -1);
    CHECK(moveSelection(-1, 10, 4, Step::RowDown) == -1);
    CHECK(moveSelection(-1, 10, 0, Step::Last) == -1);
    CHECK(moveSelection(0, 0, 0, Step::Next) == -1);       // an empty gallery

    // Delete guard: only a direct child of the output directory.
    CHECK(gallery::isDirectChild(out / "img_new.png", out));
    CHECK(gallery::isDirectChild(out / "sub" / ".." / "img_new.png", out));
    CHECK(gallery::isDirectChild(out / "already_deleted.png", out));     // need not exist
    CHECK(!gallery::isDirectChild(out / "sub" / "nested.png", out));
    CHECK(!gallery::isDirectChild(out / ".." / "registry.json", out));
    CHECK(!gallery::isDirectChild(tmp / "elsewhere.png", out));
    CHECK(!gallery::isDirectChild(out, out));
    CHECK(!gallery::isDirectChild({}, out) && !gallery::isDirectChild(out / "img_new.png", {}));

    // The output directory never depends on the working directory: a relative
    // one is taken from the folder given, an absolute one is kept as typed.
    CHECK(gallery::absoluteOutputDir("assets/generated", out)
          == (out / "assets" / "generated").string());
    CHECK(gallery::absoluteOutputDir("./assets/../shots", out) == (out / "shots").string());
    CHECK(std::filesystem::path(gallery::absoluteOutputDir("assets/generated", out)).is_absolute());
    CHECK(gallery::absoluteOutputDir(out.string(), tmp) == out.string());
    CHECK(gallery::absoluteOutputDir("", out).empty());
    // The system's separators, given where a path enters the app: only Windows
    // has two forms, and only its build can show the change.
    CHECK(platform::systemPath("").empty());
#ifdef _WIN32
    CHECK(platform::systemPath("C:/a/b\\c d/e.png") == "C:\\a\\b\\c d\\e.png");
    CHECK(gallery::absoluteOutputDir("C:/a/b", out) == "C:\\a\\b");
#else
    CHECK(platform::systemPath("/a/b c/e.png") == "/a/b c/e.png");
#endif
}

// ── Gallery thumbnails: bounded worker queue + reuse across refreshes ─────────
// ── Generation data in the PNG ────────────────────────────────────────────────
// A PNG with the smallest valid layout: header chunk, one (fake) image data
// chunk, end chunk. The text chunk code never looks inside the image data.
std::vector<unsigned char> tinyPng() {
    std::vector<unsigned char> png{0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
    const auto chunk = [&png](const char* type, const std::vector<unsigned char>& data) {
        const auto be32 = [&png](std::uint32_t v) {
            for (int shift = 24; shift >= 0; shift -= 8)
                png.push_back(static_cast<unsigned char>(v >> shift));
        };
        std::vector<unsigned char> body(type, type + 4);
        body.insert(body.end(), data.begin(), data.end());
        be32(static_cast<std::uint32_t>(data.size()));
        png.insert(png.end(), body.begin(), body.end());
        be32(gallery::crc32(body.data(), body.size()));
    };
    chunk("IHDR", {0, 0, 0, 1, 0, 0, 0, 1, 8, 2, 0, 0, 0});
    chunk("IDAT", {1, 2, 3, 4, 5});
    chunk("IEND", {});
    return png;
}

void testImageMetadata(const fs::path& tmp) {
    using Bytes = std::vector<unsigned char>;

    // CRC-32: the standard check value, and the CRC every PNG ends with.
    CHECK(gallery::crc32(reinterpret_cast<const unsigned char*>("123456789"), 9) == 0xCBF43926u);
    CHECK(gallery::crc32(reinterpret_cast<const unsigned char*>("IEND"), 4) == 0xAE426082u);

    const Bytes plain = tinyPng();
    CHECK(!gallery::readPngText(plain, "parameters"));

    // ASCII text: a tEXt chunk, right after the header, the rest untouched.
    {
        Bytes png = plain;
        CHECK(gallery::insertPngText(png, "parameters", "a cat\nSteps: 20"));
        CHECK(std::string(png.begin() + 37, png.begin() + 41) == "tEXt");
        CHECK(png.size() == plain.size() + 12 + std::string("parameters").size() + 1 + 15);
        CHECK(Bytes(png.begin(), png.begin() + 33) == Bytes(plain.begin(), plain.begin() + 33));
        CHECK(Bytes(png.end() - static_cast<std::ptrdiff_t>(plain.size() - 33), png.end())
              == Bytes(plain.begin() + 33, plain.end()));
        CHECK(gallery::readPngText(png, "parameters") == std::string("a cat\nSteps: 20"));
        CHECK(!gallery::readPngText(png, "param"));          // a prefix is another keyword
        CHECK(!gallery::readPngText(png, "image_generator"));
    }
    // Accents: an iTXt chunk, read back byte for byte.
    {
        Bytes png = plain;
        const std::string text = "un château, été — 夜";
        CHECK(gallery::insertPngText(png, "image_generator", text));
        CHECK(std::string(png.begin() + 37, png.begin() + 41) == "iTXt");
        CHECK(gallery::readPngText(png, "image_generator") == text);
        // A second chunk goes in front; both stay readable.
        CHECK(gallery::insertPngText(png, "parameters", "x"));
        CHECK(gallery::readPngText(png, "image_generator") == text);
        CHECK(gallery::readPngText(png, "parameters") == std::string("x"));

        // One flipped bit in the text: the chunk is refused, not returned.
        Bytes damaged = png;
        damaged[damaged.size() - (plain.size() - 33) - 6] ^= 0x01;
        CHECK(!gallery::readPngText(damaged, "image_generator"));
        // Cut anywhere: no crash, and no text unless the chunk is whole.
        for (std::size_t cut = 0; cut < png.size(); ++cut) {
            const Bytes part(png.begin(), png.begin() + static_cast<std::ptrdiff_t>(cut));
            const auto got = gallery::readPngText(part, "image_generator");
            CHECK(!got || *got == text);
        }
    }
    // Not a PNG, or a bad keyword: refused and left untouched.
    {
        Bytes jpeg{0xFF, 0xD8, 0xFF, 0xE0, 0, 16, 'J', 'F', 'I', 'F'};
        const Bytes before = jpeg;
        CHECK(!gallery::insertPngText(jpeg, "parameters", "x"));
        CHECK(jpeg == before);
        CHECK(!gallery::readPngText(jpeg, "parameters"));
        Bytes png = plain;
        CHECK(!gallery::insertPngText(png, "", "x"));
        CHECK(!gallery::insertPngText(png, std::string(80, 'k'), "x"));
        CHECK(!gallery::insertPngText(png, "clé", "x"));
        CHECK(png == plain);
        Bytes empty;
        CHECK(!gallery::insertPngText(empty, "parameters", "x"));
        CHECK(!gallery::readPngText(empty, "parameters"));
    }

    // The record: JSON round trip.
    gallery::GenerationRecord r;
    r.prompt.subject  = Token{"a knight", 1.0f};
    r.prompt.positive = {{"château", 1.3f}, {"night", 1.0f}};
    r.prompt.negative = {{"blurry", 1.0f}};
    r.modelId = "dreamshaper-8";
    r.modelName = "DreamShaper 8, pruned";
    r.modelType = "sd15";
    r.compiledPrompt = "a knight, (château:1.3), night, masterpiece";
    r.compiledNegative = "blurry";
    r.seed = 4611686018427387903LL;   // past 2^53: must not go through a double
    r.steps = 28;
    r.cfg = 7.5f;
    r.cfgRescale = 0.7f;
    r.width = 512;
    r.height = 768;
    r.loras = {{"Warrior_Couture.safetensors", 0.8f}};
    r.hires = {true, "pixel", 1.5f, 0.45f, 0, 768, 1152, {}, {}};

    const std::string json = gallery::recordToJson(r);
    // Numbers as set, not as a float prints (0.800000011920929, 1.2999999523162842).
    CHECK(json.find(R"("scale":0.8})") != std::string::npos);
    CHECK(json.find(R"("weight":1.3})") != std::string::npos);
    const auto back = gallery::recordFromJson(json);
    CHECK(back.has_value());
    if (back) {
        CHECK(back->version == gallery::kRecordVersion);
        CHECK(back->prompt.subject && back->prompt.subject->value == "a knight");
        CHECK(back->prompt.positive.size() == 2 && back->prompt.positive[0].value == "château");
        CHECK(back->prompt.positive.size() == 2
              && std::fabs(back->prompt.positive[0].weight - 1.3f) < 1e-4f);
        CHECK(back->prompt.negative.size() == 1);
        CHECK(back->modelId == "dreamshaper-8" && back->modelName == "DreamShaper 8, pruned");
        CHECK(back->modelType == "sd15");
        CHECK(back->compiledPrompt == r.compiledPrompt && back->compiledNegative == "blurry");
        CHECK(back->seed == 4611686018427387903LL);
        CHECK(back->steps == 28 && back->width == 512 && back->height == 768);
        CHECK(back->cfg == 7.5f && back->negativeCfg == 0.0f);
        CHECK(std::fabs(back->cfgRescale - 0.7f) < 1e-4f);
        CHECK(back->loras.size() == 1 && back->loras[0].file == "Warrior_Couture.safetensors");
        CHECK(back->loras.size() == 1 && std::fabs(back->loras[0].scale - 0.8f) < 1e-4f);
        CHECK(back->hires.enabled && back->hires.mode == "pixel");
        CHECK(back->hires.width == 768 && back->hires.height == 1152 && back->hires.steps == 0);
        CHECK(back->hires.source.empty());
        // Given to a finished image: which one.
        auto sharpened = *back;
        sharpened.hires.source = "fox.png";
        const auto again = gallery::recordFromJson(gallery::recordToJson(sharpened));
        CHECK(again && again->hires.source == "fox.png");
        CHECK(std::fabs(back->hires.strength - 0.45f) < 1e-4f);
        CHECK(!back->img2img.enabled);
    }

    // Lenient read; refused only when it is not a record at all.
    CHECK(!gallery::recordFromJson("not json"));
    CHECK(!gallery::recordFromJson("[1,2]"));
    CHECK(!gallery::recordFromJson(R"({"steps":20})"));              // no version
    {
        const auto odd = gallery::recordFromJson(
            R"({"version":1,"steps":"many","seed":7,"loras":[3,{"scale":1},{"file":"a.safetensors"}],
                "model":"x","img2img":{"source":"img_1.png","strength":0.6}})");
        CHECK(odd.has_value());
        if (odd) {
            CHECK(odd->steps == 0 && odd->seed == 7 && odd->modelId.empty());
            CHECK(odd->loras.size() == 1 && odd->loras[0].scale == 1.0f);
            CHECK(!odd->hires.enabled);
            CHECK(odd->img2img.enabled && odd->img2img.source == "img_1.png");
            CHECK(!odd->img2img.inpaint);
        }
        // An inpainted image says so, and the flag survives the round trip.
        gallery::GenerationRecord painted;
        painted.img2img = {true, "img_1.png", 0.75f, true, {}, -1, {}, {}, {}};
        const auto back2 = gallery::recordFromJson(gallery::recordToJson(painted));
        CHECK(back2 && back2->img2img.enabled && back2->img2img.inpaint);
        CHECK(back2 && !back2->control.enabled);
        CHECK(gallery::recordToJson(painted).find("controlnet") == std::string::npos);

        // ControlNet: written only when used, and read back.
        gallery::GenerationRecord controlled;
        controlled.steps = 20;
        controlled.control = {true, "control_v11p_sd15_canny", "canny", "photo.png",
                              controlnet::CannyEdges{0, 0}, 0.8f};
        const auto back3 = gallery::recordFromJson(gallery::recordToJson(controlled));
        CHECK(back3.has_value());
        if (back3) {
            CHECK(back3->control.enabled && back3->control.model == "control_v11p_sd15_canny");
            CHECK(back3->control.modelName == "canny" && back3->control.source == "photo.png");
            CHECK(controlnet::recordName(back3->control.image) == "canny"
                  && std::fabs(back3->control.strength - 0.8f) < 1e-4f);
        }
        CHECK(gallery::recordToParametersText(controlled).find("ControlNet: canny, ControlNet strength: 0.8")
              != std::string::npos);
        // Info row and Reuse note.
        bool row = false;
        for (const auto& line : gallery::summarize(controlled, true))
            if (line.label == "CONTROL") row = line.value == "canny, strength 0.8, edges of photo.png";
        CHECK(row);
        controlled.control.image = controlnet::AsGiven{};
        row = false;
        for (const auto& line : gallery::summarize(controlled, true))
            if (line.label == "CONTROL") row = line.value == "canny, strength 0.8, photo.png";
        CHECK(row);
        controlled.control.image = controlnet::PoseOf{"dwpose", false};
        row = false;
        for (const auto& line : gallery::summarize(controlled, true))
            if (line.label == "CONTROL") row = line.value == "canny, strength 0.8, pose of photo.png";
        CHECK(row);
        {
            const auto posed = gallery::recordFromJson(gallery::recordToJson(controlled));
            CHECK(posed && (posed->control.image == controlnet::ImageSpec{controlnet::PoseOf{"dwpose", false}}));
        }
        // Reuse of a pose: its detector is looked for among those installed.
        {
            const auto with = gallery::planReuse(controlled, {}, 0, {}, {{"control_v11p_sd15_canny"}, true, {"dwpose"}, {}});
            const auto poseNotes = [](const gallery::ReusePlan& p) {
                return std::count_if(p.notes.begin(), p.notes.end(), [](const std::string& n) {
                    return n.rfind("Pose detector", 0) == 0; });
            };
            CHECK(with.controlOn && !with.controlOtherDetector && poseNotes(with) == 0);
            const auto without = gallery::planReuse(controlled, {}, 0, {}, {{"control_v11p_sd15_canny"}, true, {"other"}, {}});
            CHECK(without.controlOn && without.controlOtherDetector);
            CHECK(poseNotes(without) == 1 && without.notes.back() == "Pose detector not installed: dwpose");
            controlled.control.image = controlnet::DepthOf{"da"};
            const auto depthGone = gallery::planReuse(controlled, {}, 0, {}, {{"control_v11p_sd15_canny"}, true, {"da"}, {}});
            CHECK(depthGone.controlOtherDetector && depthGone.notes.back() == "Depth detector not installed: da");
            CHECK(!gallery::planReuse(controlled, {}, 0, {}, {{"control_v11p_sd15_canny"}, true, {}, {"da"}}).controlOtherDetector);
            bool depthRow = false;
            for (const auto& line : gallery::summarize(controlled, true))
                if (line.label == "CONTROL")
                    depthRow = line.value == "canny, strength 0.8, depth of photo.png, cut to the image's shape";
            CHECK(depthRow);
            // An image of before 2026-12-08 (black bars): the row as it was.
            controlled.control.image = controlnet::DepthOf{"da", true};
            depthRow = false;
            for (const auto& line : gallery::summarize(controlled, true))
                if (line.label == "CONTROL") depthRow = line.value == "canny, strength 0.8, depth of photo.png";
            CHECK(depthRow);
            // A depth map given as it is and cut to the shape says so too; with bars, nothing.
            for (const bool crop : {true, false}) {
                controlled.control.image = controlnet::AsGiven{crop};
                std::string said;
                for (const auto& line : gallery::summarize(controlled, true))
                    if (line.label == "CONTROL") said = line.value;
                CHECK(said == std::string("canny, strength 0.8, photo.png") + (crop ? ", cut to the image's shape" : ""));
            }
            controlled.control.image = controlnet::PoseOf{};      // no detector recorded: nothing to look for
            CHECK(!gallery::planReuse(controlled, {}, 0, {}, {{"control_v11p_sd15_canny"}, true, {}, {}}).controlOtherDetector);
        }
        // Reuse: on only with the ControlNet installed and the image found.
        controlled.control.image = controlnet::CannyEdges{60, 120};
        const auto back4 = gallery::recordFromJson(gallery::recordToJson(controlled));
        CHECK((back4 && back4->control.image == controlnet::ImageSpec{controlnet::CannyEdges{60, 120}}));
        const auto has = [](const gallery::ReusePlan& p, const std::string& text) {
            return std::find(p.notes.begin(), p.notes.end(), text) != p.notes.end();
        };
        const gallery::ReusePlan none = gallery::planReuse(controlled, {}, 0, {});
        CHECK(!none.controlOn && has(none, "ControlNet not installed: canny")
              && has(none, "ControlNet image not found: photo.png"));
        const gallery::ReusePlan noImage =
            gallery::planReuse(controlled, {}, 0, {}, {{"control_v11p_sd15_canny"}, false, {}, {}});
        CHECK(!noImage.controlOn && !has(noImage, "ControlNet not installed: canny")
              && has(noImage, "ControlNet image not found: photo.png"));
        const gallery::ReusePlan all =
            gallery::planReuse(controlled, {}, 0, {}, {{"other", "control_v11p_sd15_canny"}, true, {}, {}});
        CHECK(all.controlOn);
        for (const auto& n : all.notes) CHECK(n.find("ControlNet") == std::string::npos);
        CHECK(!gallery::planReuse(gallery::GenerationRecord{}, {}, 0, {}, {{"x"}, true, {}, {}}).controlOn);
    }
    // A file name that is not UTF-8 must not throw.
    {
        gallery::GenerationRecord bad;
        bad.loras = {{std::string("caf\xE9.safetensors"), 1.0f}};
        CHECK(!throws([&] { (void)gallery::recordToJson(bad); }));
        CHECK(gallery::recordFromJson(gallery::recordToJson(bad)).has_value());
    }

    // The text other tools read.
    {
        const std::string text = gallery::recordToParametersText(r);
        CHECK(text == "a knight, (château:1.3), night, masterpiece <lora:Warrior_Couture:0.8>\n"
                      "Negative prompt: blurry\n"
                      "Steps: 28, Sampler: DPM++ 2M Karras, CFG scale: 7.5, "
                      "Seed: 4611686018427387903, Size: 512x768, Model: DreamShaper 8  pruned, "
                      "CFG Rescale: 0.7, Denoising strength: 0.45, Hires upscale: 1.5, "
                      "Hires steps: 28, Hires upscaler: Bicubic");
        // Hires mode "upscaler": the upscaler is recorded and named; the other
        // modes do not write the two fields.
        CHECK(gallery::recordToJson(r).find("upscalerName") == std::string::npos);
        gallery::GenerationRecord up = r;
        up.hires.mode = "upscaler";
        up.hires.upscaler = "realesrgan_x4plus";
        up.hires.upscalerName = "Real-ESRGAN x4plus, big";
        const auto upBack = gallery::recordFromJson(gallery::recordToJson(up));
        CHECK(upBack && upBack->hires.mode == "upscaler" && upBack->hires.upscaler == "realesrgan_x4plus"
              && upBack->hires.upscalerName == "Real-ESRGAN x4plus, big");
        CHECK(gallery::recordToParametersText(up).ends_with(", Hires upscaler: Real-ESRGAN x4plus  big"));
        bool hiresRow = false;
        for (const auto& row : gallery::summarize(up, true))
            if (row.value.find("upscaler Real-ESRGAN x4plus, big, strength 0.45") != std::string::npos) hiresRow = true;
        CHECK(hiresRow);
        up.hires.upscalerName.clear();
        CHECK(gallery::recordToParametersText(up).ends_with("Hires upscaler: realesrgan_x4plus"));
        gallery::GenerationRecord edit;
        edit.compiledPrompt = "a cat";
        edit.steps = 20; edit.cfg = 7.0f; edit.seed = 1; edit.width = 512; edit.height = 512;
        edit.img2img = {true, "img_1.png", 0.6f, false, {}, -1, {}, {}, {}};
        CHECK(gallery::recordToParametersText(edit)
              == "a cat\nNegative prompt: \nSteps: 20, Sampler: DPM++ 2M Karras, CFG scale: 7, "
                 "Seed: 1, Size: 512x512, Denoising strength: 0.6");
    }

    // On disk: both chunks, read without loading the picture.
    {
        Bytes png = plain;
        CHECK(gallery::embedRecord(png, r));
        const fs::path file = tmp / "with_data.png";
        std::ofstream(file, std::ios::binary)
            .write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
        const auto fromFile = gallery::readRecord(file);
        CHECK(fromFile && fromFile->seed == r.seed && fromFile->modelId == r.modelId);
        CHECK(gallery::readPngText(file, gallery::kParametersKeyword)
              == gallery::recordToParametersText(r));
        CHECK(gallery::readPngText(file, gallery::kRecordKeyword) == gallery::recordToJson(r));

        const fs::path bare = tmp / "without_data.png";
        std::ofstream(bare, std::ios::binary)
            .write(reinterpret_cast<const char*>(plain.data()), static_cast<std::streamsize>(plain.size()));
        CHECK(!gallery::readRecord(bare));
        CHECK(!gallery::readRecord(tmp / "missing.png"));

        // A file cut in the middle of the record.
        const fs::path cut = tmp / "cut.png";
        std::ofstream(cut, std::ios::binary).write(reinterpret_cast<const char*>(png.data()), 80);
        CHECK(!gallery::readRecord(cut));

        Bytes notPng{'h', 'e', 'l', 'l', 'o'};
        CHECK(!gallery::embedRecord(notPng, r));
        CHECK(notPng.size() == 5);
    }

    // The rows of the Info column.
    {
        const auto text = [](const std::vector<gallery::InfoRow>& rows) {
            std::string out;
            for (const auto& row : rows)
                out += row.label + (row.block ? "*" : "") + "=" + row.value + "\n";
            return out;
        };
        // The prompt as typed (no "masterpiece" booster), the model's saved name.
        CHECK(text(gallery::summarize(r, true)) ==
              "PROMPT*=a knight, (château:1.3), night\n"
              "NEGATIVE*=blurry\n"
              "MODEL=DreamShaper 8, pruned\n"
              "SEED=4611686018427387903\n"
              "STEPS=28\n"
          "SAMPLER=DPM++ 2M Karras\n"
              "CFG=7.5, rescale 0.7\n"
              "SIZE=512 \xc3\x97 768\n"
              "HIRES=768 \xc3\x97 1152, pixel, strength 0.45\n"
              "LORA=Warrior_Couture  0.8\n");
        CHECK(text(gallery::summarize(r, false)).find("MODEL=DreamShaper 8, pruned (not installed)\n")
              != std::string::npos);

        // No typed prompt in the record: the compiled strings; rows that do not
        // apply are left out.
        gallery::GenerationRecord edit;
        edit.compiledPrompt = "a cat";
        edit.modelId = "some-model";
        edit.steps = 20; edit.cfg = 7.0f; edit.negativeCfg = 5.0f; edit.seed = 1;
        edit.width = 512; edit.height = 512;
        edit.img2img = {true, "img_1.png", 0.6f, false, {}, -1, {}, {}, {}};
        CHECK(text(gallery::summarize(edit, true)) ==
              "PROMPT*=a cat\n"
              "MODEL=some-model\n"
              "SEED=1\n"
              "STEPS=20\n"
          "SAMPLER=DPM++ 2M Karras\n"
              "CFG=7, negative 5\n"
              "SIZE=512 \xc3\x97 512\n"
              "SOURCE=img_1.png, strength 0.6\n");
        CHECK(text(gallery::summarize(gallery::GenerationRecord{}, true)).find("PROMPT*=(empty)\nMODEL=(unknown)\n") == 0);

        // An upscaled copy: the source's data, plus what the upscale did.
        gallery::GenerationRecord up = edit;
        up.img2img = {};
        up.upscale = {true, "realesrgan_x4plus", "Real-ESRGAN x4plus", 2, "img_7.png", 1024, 1024};
        CHECK(text(gallery::summarize(up, true)) ==
              "PROMPT*=a cat\n"
              "MODEL=some-model\n"
              "SEED=1\n"
              "STEPS=20\n"
          "SAMPLER=DPM++ 2M Karras\n"
              "CFG=7, negative 5\n"
              "SIZE=512 \xc3\x97 512, as generated\n"
              "UPSCALE=\xc3\x97" "2 to 1024 \xc3\x97 1024, Real-ESRGAN x4plus\n"
              "FROM=img_7.png\n");
        CHECK(gallery::recordToParametersText(up).ends_with(
              "Size: 512x512, Postprocess upscale by: 2, Postprocess upscaler: Real-ESRGAN x4plus"));
        const auto upBack = gallery::recordFromJson(gallery::recordToJson(up));
        CHECK(upBack && upBack->upscale.enabled && upBack->upscale.model == "realesrgan_x4plus"
              && upBack->upscale.modelName == "Real-ESRGAN x4plus" && upBack->upscale.scale == 2
              && upBack->upscale.source == "img_7.png"
              && upBack->upscale.width == 1024 && upBack->upscale.height == 1024);
        // A record written before the upscaler existed has no such block.
        const auto editBack = gallery::recordFromJson(gallery::recordToJson(edit));
        CHECK(editBack && !editBack->upscale.enabled);
        CHECK(gallery::recordToJson(edit).find("upscale") == std::string::npos);

        // A detailed copy: the source's data, plus what the detailer did.
        gallery::GenerationRecord det = edit;
        det.img2img = {};
        det.detail  = {true, "img_7.png", "dwpose", 0.4f, 2, 1};
        CHECK(text(gallery::summarize(det, true)).ends_with(
              "SIZE=512 \xc3\x97 512\n"
              "DETAIL=2 faces, 1 hand redrawn, strength 0.4\n"
              "FROM=img_7.png\n"));
        const auto detBack = gallery::recordFromJson(gallery::recordToJson(det));
        CHECK(detBack && detBack->detail.enabled && detBack->detail.source == "img_7.png"
              && detBack->detail.detector == "dwpose" && std::fabs(detBack->detail.strength - 0.4f) < 1e-4f
              && detBack->detail.faces == 2 && detBack->detail.hands == 1);
        CHECK(editBack && !editBack->detail.enabled);
        CHECK(gallery::recordToJson(edit).find("detail") == std::string::npos);
    }

    // Reuse: what goes back in the settings panel.
    {
        using Models = std::vector<gallery::ReuseModel>;
        const Models models{{"other-model", true}, {"dreamshaper-8", true}, {"no-lora-model", false}};
        const std::vector<std::string> loraFiles{
            "loras/goblin.safetensors", "C:\\loras\\Warrior_Couture.safetensors"};

        // Everything is there: the image's model, its LoRA, no note.
        auto plan = gallery::planReuse(r, models, 0, loraFiles);
        CHECK(plan.positive == "a knight, (château:1.3), night");   // as typed: no booster
        CHECK(plan.negative == "blurry");
        CHECK(plan.modelIndex == 1);
        CHECK(plan.loras.size() == 1 && plan.loras[0].index == 1);
        CHECK(plan.loras.size() == 1 && std::fabs(plan.loras[0].scale - 0.8f) < 1e-6f);
        CHECK(plan.notes.empty());

        // A classic prompt is not in blocks; one written in blocks says so, keeps
        // its cut through the record's JSON, and reads as the same one text.
        CHECK(!plan.inBlocks);
        {
            gallery::GenerationRecord blocks = r;
            prompt_blocks::Texts t; t[0] = "a knight"; t[3] = "(château:1.3), night";
            blocks.prompt = prompt_blocks::fromTexts(t, "blurry");
            const auto blocksBack = gallery::recordFromJson(gallery::recordToJson(blocks));
            CHECK(blocksBack && prompt_blocks::valid(blocksBack->prompt) && prompt_blocks::toTexts(blocksBack->prompt) == t);
            const auto bp = gallery::planReuse(*blocksBack, models, 0, loraFiles);
            CHECK(bp.inBlocks && bp.positive == "a knight, (château:1.3), night" && bp.negative == "blurry");
        }

        // The LoRA file is gone: named, not ticked.
        plan = gallery::planReuse(r, models, 0, {"loras/goblin.safetensors"});
        CHECK(plan.modelIndex == 1 && plan.loras.empty());
        CHECK(plan.notes == std::vector<std::string>{"LoRA not found: Warrior_Couture"});

        // The model is gone: the current one stays and is named.
        const Models without{{"other-model", true}, {"no-lora-model", false}};
        plan = gallery::planReuse(r, without, 0, loraFiles);
        CHECK(plan.modelIndex == 0 && plan.loras.size() == 1);
        CHECK(plan.notes == std::vector<std::string>{"Model not installed: DreamShaper 8, pruned"});
        // ... and when the current one takes no LoRA, none is ticked.
        plan = gallery::planReuse(r, without, 1, loraFiles);
        CHECK(plan.modelIndex == 1 && plan.loras.empty());
        CHECK(plan.notes == (std::vector<std::string>{
            "Model not installed: DreamShaper 8, pruned",
            "LoRAs not applied: the selected model takes none"}));
        // No model at all.
        plan = gallery::planReuse(r, {}, -1, loraFiles);
        CHECK(plan.modelIndex == -1 && plan.loras.empty() && plan.notes.size() == 2);

        // Made with Edit, no typed prompt: compiled strings, the source is named.
        gallery::GenerationRecord edit;
        edit.compiledPrompt = "a cat, masterpiece";
        edit.compiledNegative = "blurry";
        edit.modelId = "other-model";
        edit.img2img = {true, "img_1.png", 0.6f, false, {}, -1, {}, {}, {}};
        plan = gallery::planReuse(edit, models, 2, loraFiles);
        CHECK(plan.positive == "a cat, masterpiece" && plan.negative == "blurry");
        CHECK(plan.modelIndex == 0 && plan.loras.empty());
        CHECK(plan.notes == std::vector<std::string>{
            "Made with Edit from img_1.png: the source is not restored"});
        edit.img2img.inpaint = true;
        plan = gallery::planReuse(edit, models, 2, loraFiles);
        CHECK(plan.notes == std::vector<std::string>{
            "Inpainted from img_1.png: the source and the mask are not restored"});
        bool sourceRow = false;
        for (const auto& row : gallery::summarize(edit, true))
            if (row.label == "SOURCE") sourceRow = row.value == "img_1.png, strength 0.6, inpainted";
        CHECK(sourceRow);
    }
}

// Another tool's "parameters" text read back (ParametersText.cpp).
void testParametersText(const fs::path& tmp) {
    using gallery::recordFromParametersText;

    // This app's own text gives back every setting it holds.
    {
        gallery::GenerationRecord r;
        r.compiledPrompt   = "a red fox, (forest:1.2)";
        r.compiledNegative = "blurry, lowres";
        r.seed = 42; r.steps = 25; r.cfg = 7.5f; r.cfgRescale = 0.7f;
        r.width = 512; r.height = 768;
        r.modelName = "dream shaper";
        r.loras = {{"goblin_v0.1a.safetensors", 0.8f}, {"style.safetensors", 1.0f}};
        r.hires.enabled = true; r.hires.mode = "latent"; r.hires.scale = 1.5f; r.hires.strength = 0.45f;
        const auto back = recordFromParametersText(gallery::recordToParametersText(r));
        CHECK(back.has_value());
        if (back) {
            CHECK(back->otherTool.enabled && back->otherTool.sampler.empty() && back->modelId.empty());
            CHECK(back->compiledPrompt == r.compiledPrompt && back->compiledNegative == r.compiledNegative);
            CHECK(back->seed == 42 && back->steps == 25 && back->cfg == 7.5f && back->cfgRescale == 0.7f);
            CHECK(back->width == 512 && back->height == 768 && back->modelName == "dream shaper");
            CHECK(back->sampler == "dpmpp_2m" && back->schedule == "karras");
            CHECK(back->loras.size() == 2 && back->loras[0].file == "goblin_v0.1a.safetensors"
                  && back->loras[0].scale == 0.8f && back->loras[1].file == "style.safetensors");
            CHECK(back->hires.enabled && back->hires.mode == "latent" && back->hires.scale == 1.5f
                  && back->hires.strength == 0.45f && back->hires.steps == 25
                  && back->hires.width == 768 && back->hires.height == 1152);
            CHECK(!back->img2img.enabled);
        }
        // Each sampler and schedule of the app, by the name it writes.
        for (Sampler s : sd::kSamplers)
            for (NoiseSchedule n : sd::kSchedules) {
                r.sampler = sd::samplerId(s); r.schedule = sd::scheduleId(n);
                const auto again = recordFromParametersText(gallery::recordToParametersText(r));
                CHECK(again && again->sampler == r.sampler && again->schedule == r.schedule);
            }
        // An upscaler pass, an Edit.
        r.hires.mode = "upscaler"; r.hires.upscalerName = "4x-UltraSharp";
        auto up = recordFromParametersText(gallery::recordToParametersText(r));
        CHECK(up && up->hires.mode == "upscaler" && up->hires.upscalerName == "4x-UltraSharp");
        r.hires = {};
        r.img2img.enabled = true; r.img2img.strength = 0.55f;
        up = recordFromParametersText(gallery::recordToParametersText(r));
        CHECK(up && up->img2img.enabled && up->img2img.strength == 0.55f && up->img2img.source.empty());
    }

    // A1111 from 1.9 (the schedule apart, quoted hashes, keys the app has no
    // setting for, a prompt of two lines with a LoRA tag in it).
    {
        const auto r = recordFromParametersText(
            "masterpiece, 1girl, <lora:goblin_v0.1a:0.7>, forest\nbackground\n"
            "Negative prompt: lowres, bad hands\n"
            "Steps: 28, Sampler: DPM++ 2M, Schedule type: Karras, CFG scale: 6.5, Seed: 3141592653, "
            "Size: 832x1216, Model hash: 1a2b3c, Model: juggernautXL_v9, Denoising strength: 0.4, Clip skip: 2, "
            "Hires upscale: 1.5, Hires steps: 15, Hires upscaler: 4x-UltraSharp, "
            "Lora hashes: \"goblin_v0.1a: abc123, other: def456\", Version: v1.9.4");
        CHECK(r.has_value());
        if (r) {
            CHECK(r->compiledPrompt == "masterpiece, 1girl, forest\nbackground");
            CHECK(r->compiledNegative == "lowres, bad hands");
            CHECK(r->loras.size() == 1 && r->loras[0].file == "goblin_v0.1a.safetensors" && r->loras[0].scale == 0.7f);
            CHECK(r->steps == 28 && r->cfg == 6.5f && r->seed == 3141592653LL);
            CHECK(r->width == 832 && r->height == 1216 && r->modelName == "juggernautXL_v9");
            CHECK(r->sampler == "dpmpp_2m" && r->schedule == "karras" && r->otherTool.sampler.empty());
            CHECK(r->hires.enabled && r->hires.scale == 1.5f && r->hires.steps == 15 && r->hires.strength == 0.4f
                  && r->hires.mode == "upscaler" && r->hires.upscalerName == "4x-UltraSharp");
        }
    }
    // Samplers: one the app does not have is never read as the nearest one.
    {
        const auto sampler = [](const std::string& line) {
            const auto r = recordFromParametersText("a cat\n" + line);
            return r ? r->sampler + "/" + r->schedule + "/" + r->otherTool.sampler : std::string("none");
        };
        CHECK(sampler("Steps: 20, Sampler: DPM++ 2M SDE Karras") == "dpmpp_2m/karras/DPM++ 2M SDE Karras");
        CHECK(sampler("Steps: 20, Sampler: Euler a, Schedule type: Automatic") == "euler_a/normal/");
        CHECK(sampler("Steps: 20, Sampler: DPM++ 2M, Schedule type: Automatic") == "dpmpp_2m/karras/");
        CHECK(sampler("Steps: 20, Sampler: euler") == "euler/normal/");
        CHECK(sampler("Steps: 20, Sampler: DPM++ 2M, Schedule type: Exponential")
              == "dpmpp_2m/karras/DPM++ 2M, schedule Exponential");
        CHECK(sampler("Steps: 20") == "dpmpp_2m/karras/");
    }
    // A size of the second pass instead of a scale; no upscaler named: latent.
    {
        const auto r = recordFromParametersText("x\nSteps: 20, Size: 512x512, Hires resize: 1024x768");
        CHECK(r && r->hires.enabled && r->hires.width == 1024 && r->hires.height == 768 && r->hires.scale == 2.0f
              && r->hires.mode == "latent" && r->hires.strength == 0.7f && r->cfg == 7.0f);
    }
    // A strength without a hires pass: made from an image; at 0 from the prompt alone.
    {
        const auto from = recordFromParametersText("x\nSteps: 20, Denoising strength: 0.4");
        const auto none = recordFromParametersText("x\nSteps: 20, Denoising strength: 0");
        CHECK(from && from->img2img.enabled && from->img2img.strength == 0.4f);
        CHECK(none && !none->img2img.enabled && !none->hires.enabled);
    }
    // The tags taken out of the prompt, the commas and spaces left tidy.
    {
        const auto prompt = [](const std::string& text, float* weight = nullptr) {
            const auto r = recordFromParametersText(text + "\nSteps: 1");
            if (weight && r && !r->loras.empty()) *weight = r->loras[0].scale;
            return r ? r->compiledPrompt : std::string("none");
        };
        float w = 0.0f;
        CHECK(prompt("<lora:a:1>, a cat") == "a cat");
        CHECK(prompt("a cat <lora:a:1>") == "a cat");
        CHECK(prompt("a cat, <lora:a:0.5:0.3>, sitting", &w) == "a cat, sitting" && w == 0.5f);
        CHECK(prompt("a<lora:x>b", &w) == "a b" && w == 1.0f);
        CHECK(prompt("a cat, <lora:x:1>") == "a cat");
        CHECK(prompt("a cat <lyco:loc:0.6> <lora:y:0.4>, night") == "a cat, night");
        CHECK(prompt("a cat <hypernet:h:1>") == "a cat <hypernet:h:1>");
    }
    // Not this format: nothing.
    CHECK(!recordFromParametersText(""));
    CHECK(!recordFromParametersText("just a prompt"));
    CHECK(!recordFromParametersText("a cat\nSteps: abc, Seed: 1"));
    CHECK(!recordFromParametersText("a cat\nSteps: 0"));
    CHECK(recordFromParametersText("Steps: 12\n\n").has_value());

    // In a file: the app's record first, the other tool's text otherwise.
    {
        const fs::path dir = tmp / "parameters_text";
        fs::create_directories(dir);
        const auto write = [&](const fs::path& file, const std::vector<unsigned char>& png) {
            std::ofstream(file, std::ios::binary).write(reinterpret_cast<const char*>(png.data()),
                                                        static_cast<std::streamsize>(png.size()));
        };
        auto other = tinyPng();
        CHECK(gallery::insertPngText(other, "parameters", "a cat\nSteps: 20, Seed: 7, Model: someModel"));
        write(dir / "other.png", other);
        auto own = tinyPng();
        gallery::GenerationRecord mine;
        mine.compiledPrompt = "a dog"; mine.steps = 9; mine.modelId = "m1";
        CHECK(gallery::embedRecord(own, mine));
        write(dir / "own.png", own);

        CHECK(!gallery::readRecord(dir / "other.png"));
        const auto any = gallery::readAnyRecord(dir / "other.png");
        CHECK(any && any->otherTool.enabled && any->seed == 7 && any->compiledPrompt == "a cat");
        const auto ownAny = gallery::readAnyRecord(dir / "own.png");
        CHECK(ownAny && !ownAny->otherTool.enabled && ownAny->modelId == "m1" && ownAny->steps == 9);
        CHECK(!gallery::readAnyRecord(dir / "missing.png"));

        // Info and Reuse on it: said to be another tool's, its model a name
        // the selected model stays with, its sampler kept when unknown.
        if (any) {
            const auto rows = gallery::summarize(*any, false);
            CHECK(!rows.empty() && rows[0].label == "MADE BY");
            bool modelRow = false;
            for (const auto& row : rows)
                if (row.label == "MODEL") modelRow = row.value == "someModel (as the other tool names it)";
            CHECK(modelRow);
            const std::vector<gallery::ReuseModel> models = {{"someModel", true}, {"other", true}};
            const auto plan = gallery::planReuse(*any, models, 1, {});
            CHECK(plan.modelIndex == 1 && !plan.keepSampler && plan.keepSize);
            CHECK(plan.notes == std::vector<std::string>{"Model of the image: someModel (the selected one is kept)"});
            auto odd = *any;
            odd.otherTool.sampler = "Heun";
            odd.width = 512; odd.height = 512;
            odd.img2img.enabled = true;
            const auto oddPlan = gallery::planReuse(odd, models, 0, {});
            CHECK(oddPlan.keepSampler && !oddPlan.keepSize);
            CHECK(std::find(oddPlan.notes.begin(), oddPlan.notes.end(),
                            "Sampler not in the app: Heun (DPM++ 2M Karras is used)") != oddPlan.notes.end());
            CHECK(std::find(oddPlan.notes.begin(), oddPlan.notes.end(),
                            "Made from an image the text does not name: it is not restored") != oddPlan.notes.end());
        }
    }
}

void testThumbnailQueue() {
    using Queue = gallery::WorkQueue<int, int>;
    const auto waitFor = [](const auto& done) {
        for (int i = 0; i < 4000 && !done(); ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        return done();
    };

    // Never more jobs at once than workers; every result is delivered once.
    {
        Queue q(3);
        CHECK(q.workerCount() == 3);
        std::atomic<int> running{0}, peak{0};
        for (int i = 0; i < 40; ++i)
            q.submit(i, [&running, &peak, i] {
                const int now = ++running;
                int seen = peak.load();
                while (now > seen && !peak.compare_exchange_weak(seen, now)) {}
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                --running;
                return i * 2;
            });
        std::vector<std::pair<int, int>> got;
        CHECK(waitFor([&] {
            for (auto& r : q.takeResults()) got.push_back(r);
            return got.size() == 40;
        }));
        CHECK(peak.load() <= 3 && peak.load() >= 1);
        CHECK(q.pending() == 0 && q.takeResults().empty());
        std::vector<bool> seen(40, false);
        for (const auto& [k, v] : got) { CHECK(v == k * 2 && !seen[k]); seen[k] = true; }
    }

    // One worker runs jobs in submission order (newest-first = display order).
    {
        Queue q(1);
        for (int i = 0; i < 10; ++i) q.submit(i, [i] { return i; });
        std::vector<int> order;
        CHECK(waitFor([&] {
            for (auto& r : q.takeResults()) order.push_back(r.first);
            return order.size() == 10;
        }));
        for (int i = 0; i < static_cast<int>(order.size()); ++i) CHECK(order[i] == i);
    }

    // clear() returns at once and drops what has not started; a throwing job
    // delivers nothing and does not take the pool down; destruction does not
    // run the jobs still queued.
    std::atomic<int>  started{0};
    std::atomic<bool> release{false};   // outlive the queue: its jobs read them
    std::thread       releaser;
    {
        Queue q(1);
        const auto blocker = [&] {
            ++started;
            while (!release) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            return 1;
        };
        q.submit(0, blocker);
        CHECK(waitFor([&] { return started.load() == 1; }));
        for (int i = 1; i <= 20; ++i) q.submit(i, [&started] { ++started; return 0; });
        CHECK(q.pending() == 21);
        q.clear();                                   // must not wait for the blocker
        CHECK(q.pending() == 1);
        q.submit(100, []() -> int { throw std::runtime_error("decode failed"); });
        q.submit(101, [] { return 7; });
        release = true;
        std::vector<std::pair<int, int>> got;
        CHECK(waitFor([&] {
            for (auto& r : q.takeResults()) got.push_back(r);
            return got.size() == 2;                  // the blocker and job 101
        }));
        CHECK(started.load() == 1);                  // none of the 20 cleared jobs ran
        CHECK(got.size() == 2 && got[0].first == 0 && got[1] == std::make_pair(101, 7));

        release = false;
        q.submit(200, blocker);
        CHECK(waitFor([&] { return started.load() == 2; }));
        for (int i = 0; i < 20; ++i) q.submit(300 + i, [&started] { ++started; return 0; });
        // Let the running job end only once the destructor is already waiting
        // on it, so the 20 queued jobs can only be skipped by the destructor.
        releaser = std::thread([&release] {
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
            release = true;
        });
    }   // ~WorkQueue: drops the queue, waits for the running job only
    releaser.join();
    CHECK(started.load() == 2);

    // Reuse across refreshes: same path AND same file time keeps its thumbnail.
    struct Item {
        std::string path;
        fs::file_time_type modified{};
        std::shared_ptr<int> thumbnail;
    };
    const fs::file_time_type t0{}, t1 = t0 + std::chrono::seconds(5);
    std::vector<Item> old = {
        {"kept.png",    t0, std::make_shared<int>(1)},
        {"changed.png", t0, std::make_shared<int>(2)},
        {"deleted.png", t0, std::make_shared<int>(3)},
        {"loading.png", t0, nullptr},               // was still queued
    };
    std::vector<Item> fresh = {
        {"new.png", t1, nullptr}, {"kept.png", t0, nullptr},
        {"changed.png", t1, nullptr}, {"loading.png", t0, nullptr},
    };
    const std::vector<std::size_t> missing = gallery::carryOverThumbnails(old, fresh);
    CHECK(fresh[1].thumbnail && *fresh[1].thumbnail == 1);
    CHECK(!fresh[0].thumbnail && !fresh[2].thumbnail && !fresh[3].thumbnail);
    CHECK((missing == std::vector<std::size_t>{0, 2, 3}));
    std::vector<Item> none;
    CHECK(gallery::carryOverThumbnails(none, none).empty());
}

// A finished image is written under a temporary name, then renamed.
void testImageFile(const fs::path& tmp) {
    const fs::path out = tmp / "image_file";
    fs::create_directories(out);
    const std::string first = "first image", second = "the second one";
    const auto bytes = [](const std::string& s) { return reinterpret_cast<const unsigned char*>(s.data()); };
    const auto binary = [](const fs::path& p) {
        std::ifstream f(p, std::ios::binary);
        return std::string{std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
    };

    const fs::path file = out / "img_1.png";
    CHECK(gallery::temporaryImagePath(file) == out / "img_1.png.tmp");
    CHECK(gallery::writeImageFile(file, bytes(first), first.size()).ok());
    CHECK(binary(file) == first);
    CHECK(!fs::exists(gallery::temporaryImagePath(file)));

    // A file of that name is replaced, and bytes that look like text stay as they are.
    const std::string raw("\x89PNG\r\n\x1a\n\0\0", 10);
    CHECK(gallery::writeImageFile(file, bytes(raw), raw.size()).ok());
    CHECK(binary(file) == raw);
    CHECK(gallery::writeImageFile(file, bytes(second), second.size()).ok());
    CHECK(binary(file) == second);

    // A leftover of an interrupted write is not an image for the gallery, and
    // the next write of that name goes over it.
    { std::ofstream f(gallery::temporaryImagePath(file)); f << "half"; }
    CHECK(gallery::scan(out).size() == 1);
    CHECK(gallery::writeImageFile(file, bytes(first), first.size()).ok());
    CHECK(binary(file) == first && !fs::exists(gallery::temporaryImagePath(file)));

    // The file cannot be written: an error, nothing left behind.
    const fs::path missing = out / "no_such_folder" / "img_2.png";
    CHECK(!gallery::writeImageFile(missing, bytes(first), first.size()));
    CHECK(!fs::exists(missing) && !fs::exists(gallery::temporaryImagePath(missing)));

    // The final name cannot be taken (a folder is there): an error, the
    // temporary file is removed and the folder is untouched.
    const fs::path taken = out / "img_3.png";
    fs::create_directories(taken / "kept");
    CHECK(!gallery::writeImageFile(taken, bytes(first), first.size()));
    CHECK(fs::is_directory(taken / "kept") && !fs::exists(gallery::temporaryImagePath(taken)));
}

// The history of an image: its sources followed back to the first.
void testRecordHistory() {
    using namespace gallery;
    std::map<std::string, std::optional<GenerationRecord>> files;
    const HistoryReader read = [&files](const std::string& name) {
        HistoryFile f;
        const auto it = files.find(name);
        f.exists = it != files.end();
        if (f.exists) f.record = it->second;
        return f;
    };
    auto whats = [&](const std::string& name) {
        std::vector<std::string> out;
        for (const auto& s : history(name, read)) out.push_back(s.file + ": " + s.what);
        return out;
    };

    // Made from the prompt: one step, and no rows for the Info column.
    GenerationRecord first;
    first.seed = 41;
    files["a.png"] = first;
    CHECK(whats("a.png") == std::vector<std::string>({"a.png: from the prompt, seed 41"}));
    CHECK(historyRows(history("a.png", read)).empty());

    // An inpainting run on it, then an upscale of that, then a detail of the upscale.
    GenerationRecord inpaint;
    inpaint.seed = 42;
    inpaint.img2img = {true, "a.png", 0.75f, true, "noise", 25, {}, "m.png", {}};
    files["b.png"] = inpaint;
    GenerationRecord up = inpaint;       // an upscale copies its source's data
    up.upscale.enabled = true; up.upscale.source = "b.png"; up.upscale.scale = 2;
    files["c.png"] = up;
    GenerationRecord det = up;           // and so does a detail
    det.detail.enabled = true; det.detail.source = "c.png"; det.detail.faces = 2; det.detail.strength = 0.5f;
    files["d.png"] = det;
    CHECK(whats("d.png") == std::vector<std::string>({
        "d.png: 2 faces redrawn, strength 0.5",
        "c.png: upscaled \xc3\x97" "2",
        "b.png: inpainted over noise, strength 0.75, soft edge 25 px, mask m.png, seed 42",
        "a.png: from the prompt, seed 41"}));
    const auto rows = historyRows(history("d.png", read));
    CHECK(rows.size() == 5 && rows[0].label == "HISTORY" && !rows[0].block);
    CHECK(rows[1].label == "d.png" && rows[1].block && rows[4].value == "from the prompt, seed 41");

    // The other order: detailed, then upscaled.
    GenerationRecord det2 = first;
    det2.detail.enabled = true; det2.detail.source = "a.png"; det2.detail.faces = 1; det2.detail.strength = 0.4f;
    files["e.png"] = det2;
    GenerationRecord up2 = det2;
    up2.upscale.enabled = true; up2.upscale.source = "e.png"; up2.upscale.scale = 4;
    files["f.png"] = up2;
    CHECK(whats("f.png") == std::vector<std::string>({
        "f.png: upscaled \xc3\x97" "4", "e.png: 1 face redrawn, strength 0.4", "a.png: from the prompt, seed 41"}));

    // A recolour of the detailed upscale: the last thing done.
    GenerationRecord rec = det;
    rec.recolour = {true, "d.png", "2040c0"};
    files["h.png"] = rec;
    CHECK(whats("h.png").size() == 5 && whats("h.png")[0] == "h.png: an area recoloured in #2040c0"
          && whats("h.png")[1] == "d.png: 2 faces redrawn, strength 0.5");
    // And an upscale of that recolour.
    GenerationRecord up3 = rec;
    up3.upscale.source = "h.png";
    files["i.png"] = up3;
    CHECK(whats("i.png").size() == 6 && whats("i.png")[0] == "i.png: upscaled \xc3\x97" "2"
          && whats("i.png")[1] == "h.png: an area recoloured in #2040c0");

    // Sharpen detail, which names its source; not a pass made during the run.
    GenerationRecord sharp = first;
    sharp.hires.enabled = true; sharp.hires.source = "a.png"; sharp.hires.strength = 0.35f;
    sharp.hires.width = 768; sharp.hires.height = 1152;
    files["s.png"] = sharp;
    CHECK(whats("s.png") == std::vector<std::string>({
        "s.png: sharpened to 768 \xc3\x97 1152, strength 0.35", "a.png: from the prompt, seed 41"}));
    GenerationRecord during = sharp;
    during.hires.source.clear();
    files["t.png"] = during;
    CHECK(whats("t.png").size() == 1);
    // Then its faces fixed.
    GenerationRecord sharpDet = sharp;
    sharpDet.detail.enabled = true; sharpDet.detail.source = "s.png"; sharpDet.detail.faces = 1;
    sharpDet.detail.strength = 0.4f;
    files["u.png"] = sharpDet;
    CHECK(whats("u.png").size() == 3 && whats("u.png")[0] == "u.png: 1 face redrawn, strength 0.4"
          && whats("u.png")[1].starts_with("s.png: sharpened"));

    // A plain Edit; a source that is gone; a source without data; two files
    // that name each other.
    GenerationRecord edit;
    edit.seed = 7;
    edit.img2img = {true, "gone.png", 0.5f, false, {}, -1, {}, {}, {}};
    files["g.png"] = edit;
    CHECK(whats("g.png") == std::vector<std::string>({"g.png: edited, strength 0.5, seed 7",
                                                      "gone.png: not in this folder"}));
    files["gone.png"] = std::nullopt;
    CHECK(whats("g.png")[1] == "gone.png: no generation data");
    GenerationRecord loopA = edit, loopB = edit;
    loopA.img2img.source = "y.png"; loopB.img2img.source = "x.png";
    files["x.png"] = loopA; files["y.png"] = loopB;
    const auto loop = whats("x.png");
    CHECK(loop.size() == 3 && loop[2] == "x.png: already above: the files name each other");
    // Never longer than the limit.
    for (int i = 0; i < 100; ++i) {
        GenerationRecord link = edit;
        link.img2img.source = "n" + std::to_string(i + 1) + ".png";
        files["n" + std::to_string(i) + ".png"] = link;
    }
    CHECK(static_cast<int>(history("n0.png", read).size()) == kHistoryMaxSteps);

    // The mask's name in the data: written when there is one.
    const auto back = recordFromJson(recordToJson(inpaint));
    CHECK(back && back->img2img.mask == "m.png");
    CHECK(recordToJson(edit).find("mask") == std::string::npos);
}

// The output folder before a job writes into it (gallery::outputDirProblem).
// The plain settings of a record: what Reuse puts in the panel and what
// --from-image and Detail start from (sd::applyRecordedSettings, sd::applyRecord).
void testRecordedSettings() {
    CHECK(sd::hiresModeFromId("pixel") == UpscaleMode::Pixel && sd::hiresModeFromId("latent") == UpscaleMode::Latent
          && sd::hiresModeFromId("upscaler") == UpscaleMode::Upscaler);
    CHECK(!sd::hiresModeFromId("Latent") && !sd::hiresModeFromId(""));

    gallery::GenerationRecord r;
    r.seed = 1234;
    r.steps = 0;   // read as 1
    r.sampler = "euler_a";
    r.schedule = "normal";
    r.cfg = 6.5f;
    r.negativeCfg = 2.0f;
    r.cfgRescale = 0.3f;
    r.width = 832;
    r.height = 1216;
    r.hires.enabled = true;
    r.hires.mode = "latent";
    r.hires.scale = 1.5f;
    r.hires.strength = 0.45f;
    r.hires.steps = 12;

    GenerationParams own;
    own.sampler = Sampler::DpmPp2M;
    own.schedule = NoiseSchedule::Karras;
    own.width = 512;
    own.height = 768;
    own.hires.enabled = true;
    own.hires.mode = UpscaleMode::Upscaler;
    own.hires.scale = 2.0f;
    own.hires.strength = 0.3f;
    own.hires.steps = 20;

    GenerationParams p = own;
    sd::applyRecordedSettings(r, p);
    CHECK(p.seed == 1234 && p.numSteps == 1 && p.guidanceScale == 6.5f && p.negativeGuidanceScale == 2.0f
          && p.cfgRescale == 0.3f);
    CHECK(p.sampler == sd::samplerFromId("euler_a") && p.schedule == sd::scheduleFromId("normal"));
    CHECK(p.width == 832 && p.height == 1216);
    CHECK(p.hires.enabled && p.hires.mode == UpscaleMode::Latent && p.hires.scale == 1.5f
          && p.hires.strength == 0.45f && p.hires.steps == 12);

    // What the panel keeps of its own.
    p = own;
    sd::applyRecordedSettings(r, p, {.sampler = true, .size = true});
    CHECK(p.sampler == Sampler::DpmPp2M && p.schedule == NoiseSchedule::Karras && p.width == 512 && p.height == 768);
    CHECK(p.guidanceScale == 6.5f && p.hires.mode == UpscaleMode::Latent);

    // Hires off: the values stay for the next time it is turned on; a mode
    // this build does not know is run as Pixel.
    gallery::GenerationRecord off = r;
    off.hires = {};
    p = own;
    sd::applyRecordedSettings(off, p);
    CHECK(!p.hires.enabled && p.hires.mode == UpscaleMode::Upscaler && p.hires.scale == 2.0f && p.hires.steps == 20);
    gallery::GenerationRecord unknown = r;
    unknown.hires.mode = "nearest";
    p = own;
    sd::applyRecordedSettings(unknown, p);
    CHECK(p.hires.mode == UpscaleMode::Pixel);

    // Reuse (keeping nothing) and --from-image give the same plain values.
    GenerationParams reuse = own, cli = own;
    sd::applyRecordedSettings(r, reuse);
    sd::applyRecord(r, cli);
    CHECK(reuse.seed == cli.seed && reuse.numSteps == cli.numSteps && reuse.sampler == cli.sampler
          && reuse.schedule == cli.schedule && reuse.guidanceScale == cli.guidanceScale
          && reuse.negativeGuidanceScale == cli.negativeGuidanceScale && reuse.cfgRescale == cli.cfgRescale
          && reuse.width == cli.width && reuse.height == cli.height && reuse.hires.enabled == cli.hires.enabled
          && reuse.hires.mode == cli.hires.mode && reuse.hires.scale == cli.hires.scale
          && reuse.hires.strength == cli.hires.strength && reuse.hires.steps == cli.hires.steps);
}

void testOutputDirProblem(const fs::path& tmp) {
    using gallery::outputDirProblem;
    const fs::path base = tmp / "out_dir_problem";
    fs::create_directories(base);
    // Missing: created, usable. Relative: taken from the base, not the working directory.
    CHECK(outputDirProblem((base / "a" / "b").string(), "/nowhere").empty());
    CHECK(fs::is_directory(base / "a" / "b"));
    CHECK(outputDirProblem("rel/out", base).empty());
    CHECK(fs::is_directory(base / "rel" / "out"));
    // There already: usable.
    CHECK(outputDirProblem((base / "a").string(), "/nowhere").empty());
    // Under a file: not usable, and the text names the folder as typed.
    { std::ofstream(base / "afile") << "x"; }
    const std::string typed = (base / "afile" / "out").string();
    const std::string problem = outputDirProblem(typed, "/nowhere");
    CHECK(problem == "Output directory is not usable: '" + typed + "' \xe2\x80\x94 fix it in Settings.");
    // Empty setting: never usable.
    CHECK(outputDirProblem("", base) == "Output directory is not usable: '' \xe2\x80\x94 fix it in Settings.");
}

// Delete in the gallery (Trash.hpp): to the trash of the output folder, with a
// line in the record of deletions; Undo; the trash emptied after a time.
void testTrash(const fs::path& tmp) {
    using namespace gallery;
    using nlohmann::json;
    using Clock = std::chrono::system_clock;
    const fs::path out = tmp / "trash_out";
    fs::create_directories(out / "sub");
    const Clock::time_point t0 = Clock::time_point(std::chrono::seconds(1800000000));
    const auto days = [](int n) { return std::chrono::hours(24 * n); };

    // An image of the app (with its data), one of elsewhere, and what Delete
    // must never touch.
    const auto writeBytes = [](const fs::path& file, const std::vector<unsigned char>& bytes) {
        std::ofstream(file, std::ios::binary).write(reinterpret_cast<const char*>(bytes.data()),
                                                    static_cast<std::streamsize>(bytes.size()));
    };
    GenerationRecord record;
    record.modelId        = "m1";
    record.compiledPrompt = "a knight";
    record.steps          = 31;
    record.seed           = 77;
    std::vector<unsigned char> own = tinyPng();
    CHECK(embedRecord(own, record));
    writeBytes(out / "img_1.png", own);
    writeBytes(out / "photo.png", tinyPng());
    writeBytes(out / "sub" / "nested.png", tinyPng());
    writeBytes(tmp / "trash_elsewhere.png", tinyPng());
    // The name of what Undo would bring back; "" when nothing.
    const auto lastName = [&] {
        const auto last = lastDeleted(out);
        return last ? last->name : std::string();
    };
    const auto lines = [&] {
        std::vector<json> all;
        std::ifstream in(trashDir(out) / kDeletionsFile);
        std::string text;
        while (std::getline(in, text)) all.push_back(json::parse(text));
        return all;
    };

    // Refused: nothing is touched, no trash is made.
    CHECK(deleteImage(out / "sub" / "nested.png", out, t0).refused);
    CHECK(deleteImage(tmp / "trash_elsewhere.png", out, t0).refused);
    CHECK(deleteImage(out, out, t0).refused);
    CHECK(fs::exists(out / "sub" / "nested.png") && fs::exists(tmp / "trash_elsewhere.png"));
    CHECK(!fs::exists(trashDir(out)));
    CHECK(!lastDeleted(out));
    CHECK(!restoreLastDeleted(out, t0).ok);
    CHECK(emptyTrash(out, t0) == 0);
    // A file that is not there: an error, not a refusal.
    {
        const Deleted gone = deleteImage(out / "no_such.png", out, t0);
        CHECK(!gone.ok && !gone.refused && !gone.error.empty());
        // Outside the output folder too: nothing is there to refuse.
        const Deleted nowhere = deleteImage(tmp / "no_such_elsewhere.png", out, t0);
        CHECK(!nowhere.ok && !nowhere.refused && nowhere.error == gone.error);
    }

    // Deleted: in the trash, out of the scan, one line with its data.
    const auto fileTime = fs::last_write_time(out / "img_1.png");
    {
        const Deleted d = deleteImage(out / "img_1.png", out, t0);
        CHECK(d.ok && !d.refused && d.recorded && d.name == "img_1.png");
        CHECK(d.trashed == (trashDir(out) / "img_1.png").string());
        CHECK(!fs::exists(out / "img_1.png") && fs::exists(trashDir(out) / "img_1.png"));
        const auto scanned = scan(out);
        CHECK(scanned.size() == 1 && scanned[0].filename == "photo.png");
        const auto all = lines();
        CHECK(all.size() == 1);
        if (all.size() == 1) {
            const json& l = all[0];
            CHECK(l["action"] == "deleted" && l["file"] == "img_1.png" && l["trashed"] == "img_1.png");
            CHECK(l["unix"] == 1800000000 && l["time"] == "2027-01-15T08:00:00Z");
            CHECK(l["fileTime"].is_number_integer() && l["fileTime"].get<std::int64_t>() > 0);
            CHECK(l["record"]["model"]["id"] == "m1" && l["record"]["steps"] == 31 && l["record"]["seed"] == 77);
        }
    }

    // Undo: back under its name with its own date, a "restored" line.
    {
        CHECK(lastName() == "img_1.png");
        const Restored r = restoreLastDeleted(out, t0 + std::chrono::seconds(5));
        CHECK(r.ok && r.path == (out / "img_1.png").string());
        CHECK(fs::exists(out / "img_1.png") && !fs::exists(trashDir(out) / "img_1.png"));
        CHECK(fs::last_write_time(out / "img_1.png") == fileTime);
        CHECK(readRecord(out / "img_1.png").has_value());
        const auto all = lines();
        CHECK(all.size() == 2 && all.back()["action"] == "restored" && all.back()["file"] == "img_1.png");
        CHECK(!all.back().contains("record"));
        CHECK(!lastDeleted(out));                           // nothing more to take back
        CHECK(!restoreLastDeleted(out, t0).ok);
    }

    // An image without data has no "record"; two deletions are taken back
    // from the last one.
    {
        CHECK(deleteImage(out / "photo.png", out, t0 + days(1)).ok);
        CHECK(!lines().back().contains("record"));
        CHECK(deleteImage(out / "img_1.png", out, t0 + days(2)).ok);
        CHECK(lastName() == "img_1.png");
        CHECK(restoreLastDeleted(out, t0 + days(2)).ok);
        CHECK(lastName() == "photo.png");

        // An image of that name made meanwhile is never replaced.
        writeBytes(out / "photo.png", own);
        const Restored taken = restoreLastDeleted(out, t0 + days(2));
        CHECK(!taken.ok && !taken.error.empty());
        CHECK(fs::exists(trashDir(out) / "photo.png") && readRecord(out / "photo.png").has_value());

        // The same name deleted again: a number in the trash, and Undo gives
        // the last one back under its own name.
        const Deleted again = deleteImage(out / "photo.png", out, t0 + days(3));
        CHECK(again.ok && again.trashed == (trashDir(out) / "photo_2.png").string());
        CHECK(lines().back()["file"] == "photo.png" && lines().back()["trashed"] == "photo_2.png");
        const Restored r = restoreLastDeleted(out, t0 + days(3));
        CHECK(r.ok && r.path == (out / "photo.png").string() && readRecord(out / "photo.png").has_value());
        CHECK(fs::exists(trashDir(out) / "photo.png"));     // the first one is still there
    }

    // Emptied: what was deleted longer ago than the time kept, by the record.
    // In the trash now: photo.png, deleted at t0 + 1 day.
    {
        CHECK(deleteImage(out / "img_1.png", out, t0 + days(20)).ok);
        writeBytes(trashDir(out) / "by_hand.png", tinyPng());
        CHECK(emptyTrash(out, t0 + days(30)) == 0);                        // 29 days: kept
        CHECK(emptyTrash(out, t0 + days(31) + std::chrono::hours(1)) == 1);   // photo.png goes
        CHECK(!fs::exists(trashDir(out) / "photo.png"));
        CHECK(fs::exists(trashDir(out) / "img_1.png"));     // 11 days
        CHECK(fs::exists(trashDir(out) / "by_hand.png"));   // not in the record
        CHECK(fs::exists(trashDir(out) / kDeletionsFile));
        CHECK(lastName() == "img_1.png");
        CHECK(emptyTrash(out, t0 + days(60)) == 1);
        CHECK(!lastDeleted(out));
        CHECK(emptyTrash(out, t0 + days(60), std::chrono::seconds(0)) == 0);
    }

    // A record with lines that are not its own is read past them, and a name
    // with a folder in it reaches nothing.
    {
        writeBytes(out / "keep.png", tinyPng());
        std::ofstream(trashDir(out) / kDeletionsFile, std::ios::app)
            << "not json\n"
            << R"({"action":"deleted","file":"keep.png","trashed":"../keep.png","unix":1})" << "\n"
            << R"({"action":"deleted","file":"../x.png","trashed":"by_hand.png","unix":1})" << "\n";
        CHECK(!lastDeleted(out));
        CHECK(emptyTrash(out, t0 + days(90)) == 0);
        CHECK(fs::exists(out / "keep.png") && fs::exists(trashDir(out) / "by_hand.png"));
    }
}

// The thumbnails kept on disk (ThumbCache.hpp): where one lives, when it is
// the image's, which ones go.
// The Library's list: when the folder is read again, and the steps from one
// read to the next, which must give the fresh list whatever changed.
// The hearts of an output folder (gallery::Favourites).
void testFavourites(const fs::path& tmp) {
    using gallery::readFavourites;
    using gallery::setFavourite;
    using Names = std::set<std::string>;
    const fs::path dir  = tmp / "favourites";
    const fs::path file = dir / gallery::kFavouritesFile;
    fs::create_directories(dir);
    CHECK(readFavourites(dir).names.empty() && readFavourites(dir).error.empty());
    // Taking one that is not there writes nothing.
    CHECK(setFavourite(dir, "a.png", false).error.empty() && !fs::exists(file));
    CHECK((setFavourite(dir, "a.png", true).names == Names{"a.png"}));
    CHECK((setFavourite(dir, "\xc3\xa9 #1.jpg", true).names == Names{"a.png", "\xc3\xa9 #1.jpg"}));
    CHECK((readFavourites(dir).names == Names{"a.png", "\xc3\xa9 #1.jpg"}));
    // What another instance wrote meanwhile stays.
    std::ofstream(file) << R"({"version":1,"favourites":["b.png",3]})";
    CHECK((setFavourite(dir, "c.png", true).names == Names{"b.png", "c.png"}));
    CHECK((setFavourite(dir, "b.png", false).names == Names{"c.png"}));
    // Not an image of the gallery, nor is its backup.
    CHECK(gallery::scan(dir).empty());
    // A broken file is said, and never written over.
    for (const char* broken : {"{\"favourites\": [\"a.png\"", "[]", "{}", ""}) {
        std::ofstream(file) << broken;
        CHECK(!readFavourites(dir).error.empty() && !setFavourite(dir, "a.png", true).error.empty());
        std::ifstream in(file);
        CHECK(std::string(std::istreambuf_iterator<char>(in), {}) == broken);
    }
    // A folder that cannot be written: said, and no heart.
    std::ofstream(tmp / "notafolder") << "x";
    const auto none = setFavourite(tmp / "notafolder", "a.png", true);
    CHECK(!none.error.empty() && none.names.empty());
}

void testLibraryList(const fs::path& tmp) {
    using namespace library;
    const auto now = fs::file_time_type::clock::now();
    CHECK(due({}, "out", now) && due({}, "out", std::nullopt));
    const Seen seen{true, "out", now};
    CHECK(!due(seen, "out", now));
    CHECK(due(seen, "out", now + std::chrono::seconds(1)) && due(seen, "out", now - std::chrono::seconds(1)));
    CHECK(due(seen, "other", now));
    CHECK(!due(seen, "out", std::nullopt));          // it does not answer: the list stays
    CHECK(due({true, "out", std::nullopt}, "out", now));   // it was not there, and is

    using Images = std::vector<gallery::ImageEntry>;
    const auto image = [now](const std::string& name, int age) {
        return gallery::ImageEntry{"out/" + name, name, now - std::chrono::seconds(age)};
    };
    const auto same = [](const Images& a, const Images& b) {
        return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](const auto& x, const auto& y) {
            return x.path == y.path && x.modified == y.modified;
        });
    };
    // As the window does them.
    const auto applied = [](Images list, const Images& fresh) {
        for (const Step& step : stepsBetween(list, fresh)) {
            const auto at = list.begin() + step.at;
            if (step.came) list.insert(at, fresh.begin() + step.at, fresh.begin() + step.at + step.count);
            else list.erase(at, at + step.count);
        }
        return list;
    };
    const Images three{image("c", 1), image("b", 2), image("a", 3)};
    CHECK(stepsBetween(three, three).empty() && stepsBetween({}, {}).empty());
    CHECK((stepsBetween({}, three) == std::vector<Step>{{true, 0, 3}}));
    CHECK((stepsBetween(three, {}) == std::vector<Step>{{false, 0, 3}}));
    // Two made, one deleted: the others do not move.
    const Images later{image("e", -1), image("d", 0), image("c", 1), image("a", 3)};
    CHECK((stepsBetween(three, later) == std::vector<Step>{{true, 0, 2}, {false, 3, 1}}));
    // Written again under its name; the same date, another name; another folder.
    const std::vector<Images> lists{{}, three, later, {image("a", -2), image("c", 1), image("b", 2)},
                                    {image("z", 2), image("b", 2), image("a2", 2)},
                                    {{"other/b", "b", now - std::chrono::seconds(2)}}};
    for (const Images& from : lists)
        for (const Images& to : lists) CHECK(same(applied(from, to), to));

    // The steps take the order of a scan.
    const fs::path out = tmp / "library_out";
    fs::create_directories(out);
    for (const char* name : {"a.png", "b.png", "c.jpg"}) {
        { std::ofstream(out / name) << "x"; }
        fs::last_write_time(out / name, now);
    }
    const Images before = gallery::scan(out);
    fs::remove(out / "b.png");
    { std::ofstream(out / "d.png") << "x"; }
    fs::last_write_time(out / "d.png", now);
    const Images after = gallery::scan(out);
    CHECK(before.size() == 3 && after.size() == 3 && same(applied(before, after), after));

    // Which image is looked at (library::View).
    View view;
    CHECK(view.name().empty() && view.row() == -1 && !view.large());
    view.follow(three);
    CHECK(view.row() == -1);
    CHECK(!view.step(gallery::Step::RowDown, 2, three) && view.step(gallery::Step::First, 2, three));
    CHECK(view.name() == "c" && view.row() == 0 && !view.large());
    CHECK(view.step(gallery::Step::RowDown, 2, three) && view.name() == "a" && !view.step(gallery::Step::Next, 2, three));
    View keyed;
    CHECK(keyed.move("down", 2, three) && keyed.name() == "c" && keyed.move("end", 2, three) && keyed.name() == "a");
    CHECK(!keyed.move("sideways", 2, three) && keyed.move("left", 2, three) && keyed.name() == "b");
    view.open("b", three);
    CHECK(view.large() && view.row() == 1 && view.step(gallery::Step::Previous, 0, three) && view.name() == "c");
    // Two come before it: its row moves, the image does not.
    view.follow(later);
    CHECK(view.large() && view.name() == "c" && view.row() == 2);
    // It goes: the older one takes its row; at the end the last; none left, none.
    view.follow({later[0], later[1], later[3]});
    CHECK(view.large() && view.name() == "a" && view.row() == 2);
    view.follow({later[0], later[1]});
    CHECK(view.name() == "d" && view.row() == 1);
    view.close();
    CHECK(view.name() == "d" && !view.large());
    view.open("d", later);
    view.follow({});
    CHECK(view.name().empty() && !view.large());
    // One the list does not have yet: found at the next read, or let go.
    view.open("e", three);
    CHECK(view.large() && view.row() == -1);
    view.follow(later);
    CHECK(view.large() && view.name() == "e" && view.row() == 0);
    view.open("nowhere", three);
    // Waited for until the folder is read.
    view.follow(later, false);
    CHECK(view.large() && view.name() == "nowhere" && view.row() == -1);
    view.follow(later);
    CHECK(!view.large() && view.name().empty());

    CHECK(countText(0) == "No images" && countText(1) == "1 image" && countText(305) == "305 images");
}

// The search and the filters of the Library (library::Filter).
void testLibraryFilter() {
    using namespace library;
    const auto now   = fs::file_time_type::clock::now();
    const auto image = [now](const std::string& name, int age) {
        return gallery::ImageEntry{"out/" + name, name, now - std::chrono::seconds(age)};
    };
    const auto names = [](const Images& images) {
        std::string out;
        for (const auto& one : images) out += (out.empty() ? "" : " ") + one.filename;
        return out;
    };

    gallery::GenerationRecord cat;
    cat.prompt.subject   = Token{"a Cat", 1.2f};
    cat.prompt.positive  = {{"red-haired \xc3\x89lodie", 1.0f}, {"education", 1.0f}};
    cat.prompt.negative  = {{"blurry", 1.0f}};
    cat.compiledPrompt   = "masterpiece, a cat";
    cat.compiledNegative = "blurry";
    cat.modelId          = "dream-1";
    cat.modelName        = "Dream";
    cat.loras            = {{"goblin_v0.1a.safetensors", 0.8f}, {"lcm.safetensors", 1.0f}, {"lcm.safetensors", 0.5f}};
    cat.regions          = {{0.0f, 0.0f, 0.5f, 1.0f, "a lighthouse"}};
    gallery::GenerationRecord other;
    other.compiledPrompt    = "cats on a roof";
    other.modelName         = "someMix_v3";
    other.loras             = {{"lcm.safetensors", 1.0f}};
    other.otherTool.enabled = true;

    const Facts facts = factsOf("img_12.png", cat);
    const auto  found = [](const Facts& in, const std::string& typed) {
        Filter filter;
        filter.search(typed);
        return filter.takes("img_12.png", &in, false);
    };
    for (const char* typed : {"cat", "CAT", "ca", "hair", "cat red", "red cat", "red-hair", "\xc3\xa9lodie",
                              "\xc3\x89LO", "lighthouse", "img_12", "12", "", "  ", " ,"})
        CHECK(found(facts, typed));
    // Not in the middle of a word; not what the model adds nor what is kept
    // out; every word is needed; not the file's extension.
    for (const char* typed : {"at", "ducation", "masterpiece", "blurry", "cat dog", "png", "cats"})
        CHECK(!found(facts, typed));
    CHECK((facts.model == Maker{"dream-1", "Dream"}) && !facts.otherTool && facts.loras.size() == 2);
    CHECK((facts.loras[0] == Maker{"goblin_v0.1a.safetensors", "goblin_v0.1a"}));
    const Facts theirs = factsOf("x.png", other);
    CHECK(found(theirs, "roof cat") && theirs.otherTool && (theirs.model == Maker{"someMix_v3", "someMix_v3"}));
    const Facts bare = factsOf("photo.jpg", std::nullopt);
    CHECK(found(bare, "photo") && bare.model.key.empty() && bare.loras.empty() && !bare.otherTool);

    // What was read, by name and date.
    const Images all{image("new.png", 0), image("cat.png", 1), image("other.png", 2), image("photo.jpg", 3)};
    Index        index;
    CHECK(index.missing(all).size() == 4);
    index.put(all[1], factsOf("cat.png", cat));
    index.put(all[2], theirs);
    index.put(all[3], bare);
    CHECK(names(index.missing(all)) == "new.png" && !index.find(all[0]) && index.find(all[1]));
    CHECK(!index.find(image("cat.png", 9)));   // written again
    const auto shown = [&](const Filter& filter, const std::set<std::string>& hearts = {}, const std::string& held = {}) {
        return names(shownOf(all, index, filter, hearts, held));
    };

    Filter filter;
    CHECK(!filter.on() && shown(filter) == "new.png cat.png other.png photo.jpg");
    filter.search(" , ");
    CHECK(!filter.on() && filter.typed() == " , ");
    filter.search("cat");
    CHECK(filter.on() && shown(filter) == "cat.png other.png");
    // One not read yet is found by its name, and its heart.
    filter.search("new");
    CHECK(shown(filter) == "new.png");
    filter = {};
    filter.setFavourites(true);
    CHECK(shown(filter).empty() && shown(filter, {"new.png", "photo.jpg"}) == "new.png photo.jpg");
    // The open one stays at its place, not one that is not in the folder.
    CHECK(shown(filter, {"new.png", "photo.jpg"}, "cat.png") == "new.png cat.png photo.jpg");
    CHECK(shown(filter, {}, "gone.png").empty());
    filter = {};
    filter.setOtherTools(true);
    CHECK(shown(filter) == "other.png");
    filter = {};
    filter.setLora({"lcm.safetensors", "lcm"});
    CHECK(shown(filter) == "cat.png other.png");
    filter.setModel({"dream-1", "Dream"});   // both
    CHECK(shown(filter) == "cat.png");
    filter.setModel({});
    filter.setLora({});
    CHECK(!filter.on());

    // The menus: by name, capitals or not; the chosen one stays at 0.
    CHECK((modelsOf(all, index, {}) == std::vector<Choice>{{{"dream-1", "Dream"}, 1}, {{"someMix_v3", "someMix_v3"}, 1}}));
    CHECK((lorasOf(all, index, {}) == std::vector<Choice>{{{"goblin_v0.1a.safetensors", "goblin_v0.1a"}, 1},
                                                          {{"lcm.safetensors", "lcm"}, 2}}));
    const Maker gone{"gone", "a model"};
    CHECK((modelsOf(all, index, gone).front() == Choice{gone, 0}) && modelsOf(all, index, gone).size() == 3);

    index.keepOnly({all[2]});
    CHECK(!index.find(all[1]) && index.find(all[2]));

    CHECK(countText(38, 305, true) == "38 of 305 images" && countText(305, 305, false) == "305 images");
    CHECK(countText(0, 1, true) == "0 of 1 image" && countText(0, 0, true) == "No images");
}

// The images ticked in the Library (library::Selection).
void testLibraryCompare() {
    using namespace library;
    using Images = std::vector<std::optional<InfoRows>>;
    // Every row as "LABEL:first|second;", what is lit between brackets, with a
    // star before one that differs.
    const auto said = [](const std::vector<ComparedRow>& rows) {
        std::string out;
        for (const ComparedRow& row : rows) {
            out += (row.differs ? "*" : "") + row.label + ":";
            for (std::size_t i = 0; i < row.sides.size(); ++i) {
                if (i > 0) out += "|";
                for (const Part& part : row.sides[i]) out += part.lit ? "[" + part.text + "]" : part.text;
            }
            out += ";";
        }
        return out;
    };
    const InfoRows one = {{"PROMPT", "a lighthouse at dusk", true}, {"MODEL", "Perfect"}, {"SEED", "1"},
                          {"SIZE", "512 x 512"}, {"LORA", "ink  0.8"}, {"LORA", "kael  1"}};
    // The same ones: every row, nothing lit.
    const auto twins = compare(Images{one, one});
    CHECK(twins.size() == one.size() && said(twins).find_first_of("*[") == std::string::npos);
    CHECK(twins[0].block && !twins[1].block);
    // An enlarged image was generated at the same size.
    InfoRows enlarged = one;
    enlarged[3].value += ", as generated";
    enlarged.push_back({"UPSCALE", "x2 to 1024 x 1024"});
    CHECK(said(compare(Images{one, enlarged}))
          == "PROMPT:a lighthouse at dusk|a lighthouse at dusk;MODEL:Perfect|Perfect;SEED:1|1;"
             "SIZE:512 x 512|512 x 512, as generated;LORA:ink  0.8|ink  0.8;LORA:kael  1|kael  1;"
             "*UPSCALE:|[x2 to 1024 x 1024];");

    // In the order of the data; a LoRA is known by its name, whatever its
    // place, and a comma is not a part of a word.
    const InfoRows two = {{"PROMPT", "a small lighthouse at dusk, sharp", true}, {"NEGATIVE", "blurry", true},
                          {"MODEL", "Perfect"}, {"SEED", "2"}, {"SIZE", "512 x 512"},
                          {"LORA", "gold  1"}, {"LORA", "ink  0.6"}};
    CHECK(said(compare(Images{one, two}))
          == "*PROMPT:a lighthouse at dusk|a[ small] lighthouse at dusk[, sharp];*NEGATIVE:|[blurry];"
             "MODEL:Perfect|Perfect;*SEED:[1]|[2];SIZE:512 x 512|512 x 512;"
             "*LORA:[ink  0.8]|[ink  0.6];*LORA:[kael  1]|;*LORA:|[gold  1];");
    // A word moved is lit on both sides.
    const std::string moved =
        said(compare(Images{InfoRows{{"PROMPT", "red fox", true}}, InfoRows{{"PROMPT", "fox red", true}}}));
    CHECK(moved == "*PROMPT:[red] fox|fox[ red];" || moved == "*PROMPT:red[ fox]|[fox] red;");

    // Three: a word is lit when one of the others does not have it; a value is,
    // in all of them, when one is another.
    const auto with = [](const char* prompt, const char* seed) {
        return InfoRows{{"PROMPT", prompt, true}, {"SEED", seed}};
    };
    CHECK(said(compare(Images{with("a red fox", "1"), with("a red cat", "1"), with("a red fox", "2")}))
          == "*PROMPT:a red[ fox]|a red[ cat]|a red[ fox];*SEED:[1]|[1]|[2];");
    // The same region is on one line, whatever its place; the others by their order.
    const InfoRows elf{{"REGION", "elf", true}, {"REGION", "wolf", true}}, wolf{{"REGION", "wolf", true}, {"REGION", "owl", true}};
    CHECK(said(compare(Images{elf, wolf})) == "*REGION:[elf]|[owl];REGION:wolf|wolf;");

    // A file without data: the others are compared without it.
    CHECK(said(compare(Images{std::nullopt, InfoRows{{"SEED", "2"}}})) == "SEED:|2;");
    CHECK(said(compare(Images{with("a", "1"), std::nullopt, with("a", "2")})) == "PROMPT:a||a;*SEED:[1]||[2];");
    CHECK(compare(Images{std::nullopt, std::nullopt}).empty());

    CHECK(whyNoCompare(2).empty() && whyNoCompare(3).empty() && whyNoCompare(4).empty());
    CHECK(!whyNoCompare(0).empty() && !whyNoCompare(1).empty() && !whyNoCompare(5).empty());
}

void testImageZoom() {
    using namespace zoom;
    const auto near = [](double a, double b) { return std::abs(a - b) < 1e-9; };
    const Size pane{400, 300}, picture{512, 512}, twice{1024, 1024};
    CHECK(near(fitted(picture, pane).w, 300) && near(fitted({800, 200}, pane).h, 100));
    CHECK(fitted({0, 0}, pane).w == 0.0 && near(fullFactor(twice, pane, 1.0), 1024.0 / 300.0));
    CHECK(near(fullFactor(twice, pane, 2.0), 512.0 / 300.0));

    Zoom zoom;
    const Rect whole = zoom.of(picture, pane);
    CHECK(zoom.whole() && near(whole.x, 50) && near(whole.y, 0) && near(whole.w, 300));
    // The place under the mouse stays under it.
    const double px = 250, py = 130;
    const double before = (py - whole.y) / whole.h;
    zoom.wheel(4, px, py, picture, pane);
    const Rect nearer = zoom.of(picture, pane);
    CHECK(!zoom.whole() && nearer.w > 400 && near((py - nearer.y) / nearer.h, before));
    // An image and its enlargement are drawn at the same place.
    const Rect other = zoom.of(twice, pane);
    CHECK(near(other.x, nearer.x) && near(other.y, nearer.y) && near(other.w, nearer.w));
    // No empty band, however far it is dragged; a wider picture is held by its own edges.
    zoom.drag(10000, 10000, picture, pane);
    CHECK(near(zoom.of(picture, pane).x, 0) && near(zoom.of(picture, pane).y, 0));
    const Rect wide = zoom.of({800, 200}, pane);
    CHECK(wide.x <= 1e-9 && wide.x + wide.w >= 400 - 1e-9);
    zoom.drag(-10000, -10000, picture, pane);
    CHECK(near(zoom.of(picture, pane).x + zoom.of(picture, pane).w, 400));
    // Back to whole, and no further; not past the most.
    zoom.wheel(-100, px, py, picture, pane);
    CHECK(zoom.whole() && near(zoom.of(picture, pane).x, whole.x));
    zoom.wheel(1000, px, py, picture, pane);
    CHECK(near(zoom.factor(), Zoom::kMost));
    // A double click, and another one; a picture smaller than its pane is doubled.
    zoom.toggle(px, py, picture, pane, 1.7);
    CHECK(zoom.whole());
    zoom.toggle(px, py, picture, pane, 1.7);
    CHECK(near(zoom.factor(), 1.7));
    zoom.reset();
    zoom.toggle(px, py, {64, 64}, pane, 0.2);
    CHECK(near(zoom.factor(), 2.0));
    // Without a picture nothing moves.
    zoom.reset();
    zoom.wheel(3, px, py, {}, pane);
    CHECK(zoom.whole() && zoom.of({}, pane).w == 0.0);
}

void testLibrarySelection() {
    using namespace library;
    const auto now = fs::file_time_type::clock::now();
    Selection::Images images;
    for (const char* name : {"a", "b", "c", "d", "e"}) images.push_back({std::string("out/") + name, name, now});
    const auto text = [&images](const Selection& selection) {
        std::string out;
        for (const std::string& name : selection.inOrder(images)) out += name;
        return out;
    };
    Selection selection;
    CHECK(!selection.toggle("z", images) && selection.count() == 0);
    // In the order of the list, not of the ticks.
    CHECK(selection.toggle("d", images) && selection.toggle("b", images) && text(selection) == "bd");
    CHECK(selection.toggle("d", images) && text(selection) == "b" && selection.has("b") && !selection.has("d"));
    // A range starts at the one ticked (or unticked) last, both ways.
    CHECK(selection.extendTo("e", "a", images) && text(selection) == "bde");
    CHECK(selection.extendTo("c", "a", images) && text(selection) == "bcde");
    CHECK(!selection.extendTo("z", "a", images));
    selection.clear();
    CHECK(selection.count() == 0);
    // With none ticked, at the marked one; without it, the one alone.
    CHECK(selection.extendTo("c", "b", images) && text(selection) == "bc");
    selection.clear();
    CHECK(selection.extendTo("c", "", images) && text(selection) == "c");
    selection.all(images);
    CHECK(text(selection) == "abcde");
    // Hidden or gone: let go of, and not ticked again when it is back.
    const Selection::Images fewer{images[0], images[3]};
    CHECK(selection.follow(fewer) && selection.count() == 2 && text(selection) == "ad");
    CHECK(!selection.follow(images) && text(selection) == "ad");
    CHECK(selection.follow({}) && selection.count() == 0 && !selection.follow({}));

    using std::chrono::seconds;
    CHECK(agoText(seconds(-50)) == "just now" && agoText(seconds(59)) == "just now");
    CHECK(agoText(seconds(60)) == "1 minute ago" && agoText(seconds(3599)) == "59 minutes ago");
    CHECK(agoText(seconds(3600)) == "1 hour ago" && agoText(seconds(86399)) == "23 hours ago");
    CHECK(agoText(seconds(86400)) == "1 day ago" && agoText(seconds(30 * 86400)) == "30 days ago");
    CHECK(selectedText(3) == "3 selected");
    CHECK(!whyNoSheet(0).empty() && !whyNoSheet(1).empty() && whyNoSheet(2).empty());
    CHECK(whyNoSheet(64).empty() && whyNoSheet(65) == "A sheet takes 64 images at most.");
}

// One given image out of the trash (gallery::restore).
void testTrashRestore(const fs::path& tmp) {
    using namespace gallery;
    const fs::path out = tmp / "trash_one";
    fs::create_directories(out);
    const auto make = [&out](const char* name) { std::ofstream(out / name) << name; };
    for (const char* name : {"a.png", "b.png", "c.png"}) {
        make(name);
        CHECK(deleteImage(out / name, out).ok);
    }
    CHECK(!lastDeleted(out, "z.png"));
    // Not the last one deleted; the others stay there.
    const auto a = lastDeleted(out, "a.png");
    CHECK(a && a->name == "a.png" && restore(*a, out).ok && fs::exists(out / "a.png"));
    CHECK(!lastDeleted(out, "a.png") && lastDeleted(out)->name == "c.png" && !fs::exists(out / "b.png"));
    CHECK(!restore(*a, out).ok);   // it is no longer there
    // Its name taken meanwhile: the other is not replaced.
    make("b.png");
    const auto b = lastDeleted(out, "b.png");
    CHECK(b && !restore(*b, out).ok && fs::exists(b->trashed));
    // What can be restored, the last deleted first; not a file put there by hand.
    {
        const auto t0 = std::chrono::system_clock::now() + std::chrono::hours(1);
        make("d.png");
        CHECK(deleteImage(out / "d.png", out, t0).ok);
        std::ofstream(trashDir(out) / "byhand.png") << "x";
        const std::vector<InTrash> all = inTrash(out);
        CHECK(all.size() == 3 && all[0].name == "d.png" && all[0].image.filename == "d.png");
        CHECK(all[1].name != "a.png" && all[2].name != "a.png");
        const auto off = std::chrono::file_clock::to_sys(all[0].image.modified) - t0;
        CHECK(off > std::chrono::seconds(-2) && off < std::chrono::seconds(2));
        CHECK(inTrash(tmp / "trash_none").empty());
    }
    // Deleted under the same name: the last one is the one found.
    CHECK(deleteImage(out / "b.png", out).ok && lastDeleted(out, "b.png")->trashed != b->trashed);
}

void testThumbCache(const fs::path& tmp) {
    using namespace gallery;
    const fs::path data = tmp / "thumb_data";
    const fs::path out  = tmp / "thumb_out";
    fs::create_directories(out);

    // One folder of the cache per output folder, the same at every call, under
    // the data folder; a path written another way is the same folder.
    const fs::path cache = thumbCacheDir(data, out);
    CHECK(cache.parent_path() == data / "thumbs");
    CHECK(cache.filename().string().size() == 16);
    CHECK(cache == thumbCacheDir(data, out));
    CHECK(cache == thumbCacheDir(data, out / "sub" / ".."));
    CHECK(cache != thumbCacheDir(data, tmp / "thumb_other"));
    fs::create_directories(cache);

    // The image's whole file name, so a.png and a.jpg do not share one.
    CHECK(thumbPath(cache, out / "img_1.png") == cache / "img_1.png.png");
    CHECK(thumbPath(cache, out / "photo.JPG") == cache / "photo.JPG.png");

    const auto touch = [](const fs::path& file) { std::ofstream(file) << "x"; };
    touch(out / "img_1.png");
    touch(out / "img_2.png");
    const fs::path thumb = thumbPath(cache, out / "img_1.png");

    // Fresh: there, with the image's date.
    CHECK(!thumbFresh(thumb, out / "img_1.png"));           // not made yet
    touch(thumb);
    const auto imageTime = fs::last_write_time(out / "img_1.png");
    fs::last_write_time(thumb, imageTime + std::chrono::hours(1));
    CHECK(!thumbFresh(thumb, out / "img_1.png"));           // another date
    CHECK(stampThumb(thumb, out / "img_1.png"));
    CHECK(fs::last_write_time(thumb) == imageTime && thumbFresh(thumb, out / "img_1.png"));
    // The image written again under its name: stale, both ways in time.
    fs::last_write_time(out / "img_1.png", imageTime + std::chrono::seconds(5));
    CHECK(!thumbFresh(thumb, out / "img_1.png"));
    fs::last_write_time(out / "img_1.png", imageTime - std::chrono::seconds(5));
    CHECK(!thumbFresh(thumb, out / "img_1.png"));
    // A disk that keeps dates less finely: under two seconds apart is the same.
    fs::last_write_time(out / "img_1.png", imageTime + std::chrono::milliseconds(900));
    CHECK(thumbFresh(thumb, out / "img_1.png"));
    CHECK(!thumbFresh(thumb, out / "no_such.png"));
    CHECK(!stampThumb(thumb, out / "no_such.png"));
    CHECK(!thumbFresh(cache, out / "img_1.png"));           // a folder is not a thumbnail

    // Pruned: the thumbnails of images that are gone, and a cut write; a
    // folder there is left.
    touch(thumbPath(cache, out / "img_2.png"));
    touch(thumbPath(cache, out / "deleted.png"));
    touch(cache / "img_9.png.png.tmp");
    fs::create_directories(cache / "kept_folder");
    CHECK(pruneThumbs(cache, scan(out)) == 2);
    CHECK(fs::exists(thumb) && fs::exists(thumbPath(cache, out / "img_2.png")));
    CHECK(!fs::exists(thumbPath(cache, out / "deleted.png")) && !fs::exists(cache / "img_9.png.png.tmp"));
    CHECK(fs::exists(cache / "kept_folder"));
    CHECK(pruneThumbs(cache, scan(out)) == 0);
    CHECK(pruneThumbs(cache, {}) == 2);                     // an empty folder: none is wanted
    CHECK(pruneThumbs(tmp / "thumb_no_cache", scan(out)) == 0);   // no such folder
}
