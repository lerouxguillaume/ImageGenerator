#include "TestSupport.hpp"

#include "sd/core/GenerationParams.hpp"
#include "controlnet/ControlNetInfo.hpp"
#include "config/AppConfig.hpp"
#include "controlnet/ControlNetCatalog.hpp"
#include "controlnet/ControlCardState.hpp"
#include "controlnet/ControlJson.hpp"
#include "presets/PresetManager.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

// ── model.json ────────────────────────────────────────────────────────────────
// controlnet.json of an exported ControlNet (ControlNetInfo.hpp).
// How a control image is made and what the CONTROLNET card holds: one
// description for the run, the PNG's data, config.json and the presets.
void testControlImageSpec(const fs::path& tmp) {
    using namespace controlnet;
    using nlohmann::json;

    // The "Edge detail" slider and the two thresholds, both ways.
    CHECK(cannyFromDetail(0.4f) == (CannyEdges{kCannyLow, kCannyHigh}));   // the default position
    CHECK(cannyFromDetail(0.0f) == (CannyEdges{150, 300}));
    CHECK(cannyFromDetail(1.0f) == (CannyEdges{25, 50}));
    for (int step = 0; step <= 20; ++step) {                               // the slider moves by 5 %
        const float detail = static_cast<float>(step) * 0.05f;
        CHECK(std::fabs(detailFromCanny(cannyFromDetail(detail)) - detail) < 0.005f);
    }
    CHECK(detailFromCanny({0, 1000}) == 0.0f && detailFromCanny({0, 1}) == 1.0f);   // kept in 0 to 1

    // The card as a run reads it.
    CardSettings card;
    CHECK(card.method == ImageMethod::Canny && card.edgeDetail == 0.4f && card.strength == 1.0f);
    CHECK((imageSpec(card) == ImageSpec{CannyEdges{100, 200}}));
    card.edgeDetail = 0.8f;
    CHECK((imageSpec(card) == ImageSpec{CannyEdges{50, 100}}));
    card.method = ImageMethod::AsGiven;
    CHECK(imageSpec(card) == ImageSpec{AsGiven{}});
    // A control image given as it is: cut to the run's shape for a depth
    // ControlNet, bars for the others (decided 2026-12-08, as a photo's depth).
    {
        CardSettings given = card;
        given.id = "control_v11f1p_sd15_depth";
        CHECK(imageSpec(given) == ImageSpec{AsGiven{true}});
        given.id = "control_v11p_sd15_canny";
        CHECK(imageSpec(given) == ImageSpec{AsGiven{false}});
        given.id = "control_sdxl_openpose";
        CHECK(imageSpec(given) == ImageSpec{AsGiven{false}});
        CHECK(givenFor(Reads::Depth, AsGiven{}) == ImageSpec{AsGiven{true}});
        CHECK(givenFor(Reads::Unknown, AsGiven{true}) == ImageSpec{AsGiven{false}});
        CHECK(givenFor(Reads::Depth, CannyEdges{}) == ImageSpec{CannyEdges{}});      // a made image: as it is
        CHECK((givenFor(Reads::Depth, DepthOf{"da", true}) == ImageSpec{DepthOf{"da", true}}));
        // In the generation data: the key of a photo's depth, without "preprocess";
        // an image of before has none and reads as bars.
        nlohmann::json block = nlohmann::json::object();
        writeRecordFields(block, ImageSpec{AsGiven{true}});
        CHECK(block.value("depthCrop", false) && !block.contains("preprocess"));
        CHECK(readRecordFields(block) == ImageSpec{AsGiven{true}});
        CHECK(readRecordFields(nlohmann::json::object()) == ImageSpec{AsGiven{false}});
        nlohmann::json plain = nlohmann::json::object();
        writeRecordFields(plain, ImageSpec{AsGiven{}});
        CHECK(!plain.contains("depthCrop"));
    }

    // A record's image put back on the card (Reuse).
    applyImageSpec(CannyEdges{100, 200}, card);
    CHECK(card.method == ImageMethod::Canny && std::fabs(card.edgeDetail - 0.4f) < 1e-4f);
    card.edgeDetail = 0.65f;
    applyImageSpec(CannyEdges{0, 0}, card);            // thresholds not recorded: the card keeps its own
    CHECK(card.method == ImageMethod::Canny && card.edgeDetail == 0.65f);
    applyImageSpec(AsGiven{}, card);
    CHECK(card.method == ImageMethod::AsGiven && card.edgeDetail == 0.65f);

    CHECK(recordName(AsGiven{}).empty() && recordName(CannyEdges{}) == "canny");
    CHECK(sourcePhrase(AsGiven{}).empty() && sourcePhrase(CannyEdges{}) == "edges of ");
    CHECK((withDefaults(CannyEdges{0, 0}) == ImageSpec{CannyEdges{100, 200}}));
    CHECK((withDefaults(CannyEdges{60, 0}) == ImageSpec{CannyEdges{60, 200}}));
    CHECK(withDefaults(AsGiven{}) == ImageSpec{AsGiven{}});

    // A pose: its name, its phrase, the card and the generation data.
    CHECK(recordName(PoseOf{}) == "pose" && sourcePhrase(PoseOf{}) == "pose of ");
    CHECK((withDefaults(PoseOf{"dwpose", true}) == ImageSpec{PoseOf{"dwpose", true}}));
    {
        CardSettings poseCard;
        poseCard.edgeDetail = 0.65f;
        applyImageSpec(PoseOf{"dwpose", true}, poseCard);
        CHECK(poseCard.method == ImageMethod::Pose && poseCard.edgeDetail == 0.65f);
        CHECK((imageSpec(poseCard) == ImageSpec{PoseOf{"dwpose", false}}));   // the detector, never the hands
        CHECK(std::string(methodName(ImageMethod::Pose)) == "pose");
        ImageMethod m = ImageMethod::AsGiven;
        CHECK(methodFromName("pose", m) && m == ImageMethod::Pose);
        int skipped = 0;
        CardSettings back;
        cardFromJson(cardToJson(poseCard), back, skipped);
        CHECK(back == poseCard && skipped == 0 && back.detector == "dwpose");
        CHECK(cardToJson(poseCard).at("detector") == "dwpose");
        CHECK(!cardToJson(CardSettings{}).contains("detector"));   // none chosen: not written
        applyImageSpec(PoseOf{}, poseCard);                         // a record without a detector
        CHECK(poseCard.detector.empty() && (imageSpec(poseCard) == ImageSpec{PoseOf{}}));

        // What a ControlNet reads, from its name.
        CHECK(readsFromName("control_v11p_sd15_openpose") == Reads::Pose);
        CHECK(readsFromName("control_sdxl_OpenPose") == Reads::Pose && readsFromName("dw_pose_xl") == Reads::Pose);
        CHECK(readsFromName("control_v11p_sd15_canny") == Reads::Edges && readsFromName("control_sdxl_canny_mid") == Reads::Edges);
        CHECK(readsFromName("control_v11f1p_sd15_depth") == Reads::Depth && readsFromName("control_sdxl_depth_mid") == Reads::Depth);
        CHECK(readsFromName("control_v11p_sd15_lineart") == Reads::Unknown && readsFromName("") == Reads::Unknown);

        // An image used as it is: a word for a pose or a depth ControlNet only,
        // and none once a method makes the image.
        CHECK(asGivenWarning(Reads::Pose, AsGiven{}).find("--control-pose") != std::string::npos);
        CHECK(asGivenWarning(Reads::Depth, AsGiven{}).find("--control-depth") != std::string::npos);
        CHECK(asGivenWarning(Reads::Edges, AsGiven{}).empty() && asGivenWarning(Reads::Unknown, AsGiven{}).empty());
        CHECK(asGivenWarning(Reads::Pose, PoseOf{}).empty() && asGivenWarning(Reads::Depth, DepthOf{}).empty());

        // Few steps with a strong ControlNet: a word on the card.
        CHECK(!fewStepsNote(4, 1.0f).empty() && !fewStepsNote(8, 0.55f).empty() && !fewStepsNote(1, 2.0f).empty());
        CHECK(fewStepsNote(4, 0.5f).empty() && fewStepsNote(4, 0.25f).empty());
        CHECK(fewStepsNote(9, 1.0f).empty() && fewStepsNote(25, 2.0f).empty());

        // The ways to read a picture for each kind.
        using M = ImageMethod;
        CHECK((methodsFor(Reads::Edges) == std::vector<M>{M::Canny, M::AsGiven}));
        CHECK((methodsFor(Reads::Pose) == std::vector<M>{M::Pose, M::AsGiven}));
        CHECK((methodsFor(Reads::Depth) == std::vector<M>{M::Depth, M::AsGiven}));
        CHECK((methodsFor(Reads::Unknown) == std::vector<M>{M::Canny, M::Pose, M::Depth, M::AsGiven}));

        // Another ControlNet chosen: a photo method follows its kind.
        CHECK(methodForNet(Reads::Pose, M::Canny) == M::Pose && methodForNet(Reads::Edges, M::Pose) == M::Canny);
        CHECK(methodForNet(Reads::Pose, M::AsGiven) == M::AsGiven && methodForNet(Reads::Edges, M::AsGiven) == M::AsGiven);
        CHECK(methodForNet(Reads::Unknown, M::Canny) == M::Canny && methodForNet(Reads::Unknown, M::Pose) == M::Pose);
        CHECK(methodForNet(Reads::Depth, M::Canny) == M::Depth && methodForNet(Reads::Pose, M::Depth) == M::Pose);
        CHECK(methodForNet(Reads::Depth, M::AsGiven) == M::AsGiven && methodForNet(Reads::Unknown, M::Depth) == M::Depth);

        // An image of another shape than the run keeps its shape, with bars.
        // The part of an image that has the box's shape (a depth photo).
        CHECK((cropToShape(1000, 1000, 768, 512) == Placement{0, 166, 1000, 667}));   // square in Wide: top and bottom cut
        CHECK((cropToShape(1000, 1000, 512, 768) == Placement{166, 0, 667, 1000}));   // square in Portrait: the sides
        CHECK((cropToShape(1500, 1000, 512, 512) == Placement{250, 0, 1000, 1000}));
        CHECK((cropToShape(2048, 3072, 512, 768) == Placement{0, 0, 2048, 3072}));    // the same shape: whole
        CHECK((cropToShape(832, 1216, 512, 768) == Placement{0, 0, 832, 1216}) == (fitInside(832, 1216, 512, 768).h == 768));
        CHECK((cropToShape(0, 0, 10, 10) == Placement{0, 0, 1, 1}));
        CHECK((fitInside(512, 512, 512, 512) == Placement{0, 0, 512, 512}));
        CHECK((fitInside(2048, 3072, 512, 768) == Placement{0, 0, 512, 768}));       // the same shape, larger
        CHECK((fitInside(1000, 1000, 768, 512) == Placement{128, 0, 512, 512}));     // square in Wide: bars left and right
        CHECK((fitInside(1000, 1000, 512, 768) == Placement{0, 128, 512, 512}));     // square in Portrait: above and below
        CHECK((fitInside(832, 1216, 512, 768) == Placement{0, 10, 512, 748}));
        CHECK((fitInside(1023, 1024, 512, 512) == Placement{0, 0, 512, 512}));       // a pixel of rounding is no bar
        CHECK((fitInside(4000, 10, 512, 512) == Placement{0, 255, 512, 1}));         // never under a pixel
        CHECK((fitInside(0, -3, 64, 64) == Placement{0, 0, 64, 64}));
        CHECK((padToShape(640, 640, 512, 512) == Padding{640, 640, 0, 0}));          // its own canvas
        CHECK((padToShape(1000, 1000, 768, 512) == Padding{1500, 1000, 250, 0}));
        CHECK((padToShape(1000, 1000, 512, 768) == Padding{1000, 1500, 0, 250}));
        CHECK((padToShape(1023, 1024, 512, 512) == Padding{1023, 1024, 0, 0}));

        json block = json::object();
        writeRecordFields(block, PoseOf{"dwpose", true});
        CHECK(block.at("preprocess") == "pose" && block.at("detector") == "dwpose" && block.at("poseHands") == true);
        CHECK(!block.contains("poseDetector"));
        CHECK(!block.contains("cannyLow"));
        CHECK((readRecordFields(block) == ImageSpec{PoseOf{"dwpose", true}}));
        block = json::object();
        writeRecordFields(block, PoseOf{});
        CHECK(block.size() == 1 && (readRecordFields(block) == ImageSpec{PoseOf{}}));
        CHECK((readRecordFields(json::parse(R"({"preprocess": "pose", "detector": 3, "poseHands": "yes"})"))
               == ImageSpec{PoseOf{}}));                        // values of the wrong type are left out
        // The key of the first hours of 2026-12-05 is still read.
        CHECK((readRecordFields(json::parse(R"({"preprocess": "pose", "poseDetector": "dwpose"})"))
               == ImageSpec{PoseOf{"dwpose", false}}));

        // Depth: the same things.
        CHECK(recordName(DepthOf{}) == "depth" && sourcePhrase(DepthOf{}) == "depth of ");
        CHECK(detectorOf(DepthOf{"da"}) == "da" && detectorOf(PoseOf{"dw", true}) == "dw" && detectorOf(CannyEdges{}).empty());
        CHECK((withDefaults(DepthOf{"da"}) == ImageSpec{DepthOf{"da"}}));
        CardSettings depthCard;
        applyImageSpec(DepthOf{"da"}, depthCard);
        CHECK(depthCard.method == ImageMethod::Depth && depthCard.detector == "da");
        CHECK((imageSpec(depthCard) == ImageSpec{DepthOf{"da"}}));
        ImageMethod dm = ImageMethod::AsGiven;
        CHECK(methodFromName("depth", dm) && dm == ImageMethod::Depth);
        CardSettings depthBack;
        cardFromJson(cardToJson(depthCard), depthBack, skipped);
        CHECK(depthBack == depthCard && skipped == 0);
        block = json::object();
        writeRecordFields(block, DepthOf{"da"});
        // A photo of another shape is cut to the run's, and the record says so;
        // an image made before had black bars, and is read back that way.
        CHECK(block.size() == 3 && block.at("preprocess") == "depth" && block.at("detector") == "da"
              && block.at("depthCrop") == true);
        CHECK((readRecordFields(block) == ImageSpec{DepthOf{"da"}}) && !DepthOf{}.bars);
        CHECK((readRecordFields(json::parse(R"({"preprocess": "depth"})")) == ImageSpec{DepthOf{"", true}}));
        block = json::object();
        writeRecordFields(block, DepthOf{"da", true});
        CHECK(block.size() == 2 && (readRecordFields(block) == ImageSpec{DepthOf{"da", true}}));
    }

    const CardSettings wild = clamped({"id", "img", ImageMethod::Canny, 3.0f, -1.0f, {}});
    CHECK(wild.edgeDetail == 1.0f && wild.strength == 0.0f && wild.id == "id" && wild.image == "img");

    // The card's JSON: one writer and reader.
    {
        const CardSettings saved{"control_v11p_sd15_canny", "out/photo.png", ImageMethod::AsGiven, 0.25f, 1.5f, {}};
        const json j = cardToJson(saved);
        CHECK(j.size() == 5 && j.at("method") == "none" && j.at("id") == "control_v11p_sd15_canny");
        CHECK(!j.contains("detectEdges"));
        CardSettings back;
        int skipped = 0;
        cardFromJson(j, back, skipped);
        CHECK(back == saved && skipped == 0);
        CHECK(cardToJson(CardSettings{}).at("method") == "canny");
    }
    // A file written before "method" existed: the switch "detectEdges".
    {
        CardSettings back;
        int skipped = 0;
        cardFromJson(json::parse(R"({"id": "c", "image": "p.png", "detectEdges": false,
                                     "edgeDetail": 0.25, "strength": 1.5})"), back, skipped);
        CHECK(back == (CardSettings{"c", "p.png", ImageMethod::AsGiven, 0.25f, 1.5f, {}}) && skipped == 0);
        CardSettings edges;
        edges.method = ImageMethod::AsGiven;
        cardFromJson(json::parse(R"({"detectEdges": true})"), edges, skipped);
        CHECK(edges.method == ImageMethod::Canny && skipped == 0);
        // "method" wins over an old key left in the file.
        cardFromJson(json::parse(R"({"method": "none", "detectEdges": true})"), edges, skipped);
        CHECK(edges.method == ImageMethod::AsGiven && skipped == 0);
    }
    // Nothing about the method: the card keeps what it has. A method this
    // version does not know, or of the wrong type, costs only itself.
    {
        CardSettings back;
        back.method = ImageMethod::AsGiven;
        int skipped = 0;
        cardFromJson(json::parse(R"({"id": "c"})"), back, skipped);
        CHECK(back.method == ImageMethod::AsGiven && back.id == "c" && skipped == 0);
        cardFromJson(json::parse(R"({"method": "something new", "strength": 0.5})"), back, skipped);
        CHECK(back.method == ImageMethod::AsGiven && back.strength == 0.5f && skipped == 1);
        cardFromJson(json::parse(R"({"method": 3, "detectEdges": "yes"})"), back, skipped);
        CHECK(back.method == ImageMethod::AsGiven && skipped == 2);
        cardFromJson(json::parse(R"({"detectEdges": "yes"})"), back, skipped);
        CHECK(back.method == ImageMethod::AsGiven && skipped == 3);
    }

    // The spec in a PNG's generation data: the keys of before 2026-12-05.
    {
        json block = {{"model", "m"}};
        writeRecordFields(block, AsGiven{});
        CHECK(block.dump() == R"({"model":"m"})");
        writeRecordFields(block, CannyEdges{60, 120});
        CHECK(block.dump() == R"({"cannyHigh":120,"cannyLow":60,"model":"m","preprocess":"canny"})");
        CHECK((readRecordFields(block) == ImageSpec{CannyEdges{60, 120}}));
        CHECK((readRecordFields(json::parse(R"({"preprocess": "canny"})")) == ImageSpec{CannyEdges{0, 0}}));
        CHECK((readRecordFields(json::parse(R"({"preprocess": "canny", "cannyLow": "x", "cannyHigh": 90})"))
              == ImageSpec{CannyEdges{0, 90}}));
        CHECK(readRecordFields(json::parse(R"({})")) == ImageSpec{AsGiven{}});
        CHECK(readRecordFields(json::parse(R"({"preprocess": ""})")) == ImageSpec{AsGiven{}});
        CHECK(readRecordFields(json::parse(R"({"preprocess": "something new", "cannyLow": 5})"))
              == ImageSpec{AsGiven{}});
        CHECK(readRecordFields(json::parse(R"({"preprocess": 7})")) == ImageSpec{AsGiven{}});
    }
    // A whole record, as images made before this change hold it.
    {
        const auto old = gallery::recordFromJson(R"({"version": 1, "steps": 20, "controlnet": {
            "model": "control_v11p_sd15_canny", "name": "canny", "source": "photo.png",
            "preprocess": "canny", "cannyLow": 75, "cannyHigh": 150, "strength": 0.8}})");
        CHECK((old && old->control.enabled && old->control.image == ImageSpec{CannyEdges{75, 150}}));
        if (old) {
            const json again = json::parse(gallery::recordToJson(*old));
            CHECK(again.at("controlnet") == json::parse(R"({"model": "control_v11p_sd15_canny",
                "name": "canny", "source": "photo.png", "preprocess": "canny", "cannyLow": 75,
                "cannyHigh": 150, "strength": 0.8})"));
        }
        const auto given = gallery::recordFromJson(R"({"version": 1, "controlnet": {
            "model": "m", "name": "n", "source": "edges.png", "strength": 1.0}})");
        CHECK(given && given->control.enabled && given->control.image == ImageSpec{AsGiven{}});
        if (given) CHECK(!json::parse(gallery::recordToJson(*given)).at("controlnet").contains("preprocess"));
    }

    // config.json and presets.json written before this change are read the same.
    {
        const fs::path dir = tmp / "control_spec";
        fs::create_directories(dir);
        const auto write = [](const fs::path& p, const std::string& body) {
            std::ofstream f(p, std::ios::binary);
            f << body;
        };
        const CardSettings expected{"control_v11p_sd15_canny", "out/photo.png", ImageMethod::AsGiven, 0.25f, 1.5f, {}};

        const fs::path configPath = dir / "config.json";
        write(configPath, R"({"controlCard": {"on": true, "id": "control_v11p_sd15_canny",
            "image": "out/photo.png", "detectEdges": false, "edgeDetail": 0.25, "strength": 1.5}})");
        AppConfig config = AppConfig::load(configPath.string());
        CHECK(config.controlCard.on && config.controlCard.settings == expected);
        CHECK(!fs::exists(configPath.string() + ".corrupt"));
        config.save(configPath.string());                  // written in today's form
        {
            std::ifstream f(configPath);
            const json saved = json::parse(f);
            CHECK(saved.at("controlCard").at("method") == "none" && saved.at("controlCard").at("on") == true);
            CHECK(!saved.at("controlCard").contains("detectEdges"));
        }
        CHECK(AppConfig::load(configPath.string()).controlCard == config.controlCard);

        const fs::path presetPath = dir / "presets.json";
        write(presetPath, R"([{"id": "preset_1", "name": "Old", "steps": 20, "cfg": 7.0,
            "controlnet": {"id": "control_v11p_sd15_canny", "image": "out/photo.png",
                           "detectEdges": false, "edgeDetail": 0.25, "strength": 1.5}},
            {"id": "preset_2", "name": "Edges",
             "controlnet": {"id": "c", "image": "p.png", "detectEdges": true, "edgeDetail": 0.6, "strength": 1.0}},
            {"id": "preset_3", "name": "No card"}])");
        PresetManager pm(presetPath.string());
        const auto p1 = pm.getPreset("preset_1");
        const auto p2 = pm.getPreset("preset_2");
        const auto p3 = pm.getPreset("preset_3");
        CHECK(p1 && p1->control.enabled && p1->control.settings == expected);
        CHECK(p2 && p2->control.enabled
              && p2->control.settings == (CardSettings{"c", "p.png", ImageMethod::Canny, 0.6f, 1.0f, {}}));
        CHECK(p3 && !p3->control.enabled);
        CHECK(!fs::exists(presetPath.string() + ".corrupt"));
    }
}

void testControlNetInfo(const fs::path& tmp) {
    const fs::path dir = tmp / "controlnet_info";
    // The description, or its failure thrown.
    const auto load  = [&] { return sd::loadControlNetInfo(dir.string()).orThrow(); };
    const auto fails = [&](const char* expected) {
        std::string msg;
        try { load(); } catch (const std::exception& e) { msg = e.what(); }
        return msg.find(expected) != std::string::npos;
    };
    CHECK(fails("folder not found"));
    fs::create_directories(dir);
    CHECK(fails("no controlnet.json"));
    const auto write = [&](const std::string& body) { std::ofstream(dir / "controlnet.json") << body; };

    // As scripts/export_controlnet.py writes it.
    write(R"({"kind": "controlnet", "type": "sd15",
              "components": {"controlnet": {"onnx": "controlnet.onnx"}},
              "down_block_residuals": 12})");
    {
        const sd::ControlNetInfo info = load();
        CHECK(info.type == ModelType::SD15 && info.onnxFile == "controlnet.onnx" && info.downResiduals == 12);
    }
    write(R"({"kind": "controlnet", "type": "sdxl",
              "components": {"controlnet": {"onnx": "cn.onnx"}}, "down_block_residuals": 9})");
    CHECK(load().type == ModelType::SDXL && load().downResiduals == 9);

    // Refused, with the file named.
    write("{ not json");
    CHECK(fails("controlnet.json"));
    write(R"({"type": "sd15", "components": {"controlnet": {"onnx": "controlnet.onnx"}}, "down_block_residuals": 12})");
    CHECK(fails("kind"));                       // a model.json renamed, say
    write(R"({"kind": "controlnet", "type": "sd3",
              "components": {"controlnet": {"onnx": "controlnet.onnx"}}, "down_block_residuals": 12})");
    CHECK(fails("unsupported type"));
    write(R"({"kind": "controlnet", "type": "sd15", "down_block_residuals": 12})");
    CHECK(fails("cannot be used"));             // no components
    write(R"({"kind": "controlnet", "type": "sd15",
              "components": {"controlnet": {"onnx": "../other/controlnet.onnx"}}, "down_block_residuals": 12})");
    CHECK(fails("not a file name"));
    write(R"({"kind": "controlnet", "type": "sd15",
              "components": {"controlnet": {"onnx": "controlnet.onnx"}}, "down_block_residuals": 0})");
    CHECK(fails("out of range"));
}

// Installed ControlNets (ControlNetCatalog.hpp).
void testControlNetCatalog(const fs::path& tmp) {
    CHECK(controlnet::displayName("control_v11p_sd15_canny") == "canny");
    CHECK(controlnet::displayName("control_v11f1p_sd15_depth") == "depth");
    CHECK(controlnet::displayName("control_v11p_sd15_canny_fp16") == "canny");
    CHECK(controlnet::displayName("control_sd15_openpose") == "openpose");
    CHECK(controlnet::displayName("my edges") == "my edges");
    CHECK(controlnet::displayName("control_v11p_sd15_") == "control_v11p_sd15_");

    const fs::path dir = tmp / "controlnets";
    CHECK(controlnet::scan(dir).empty());                   // no such directory
    const auto add = [&](const std::string& name, const std::string& json) {
        fs::create_directories(dir / name);
        if (!json.empty()) std::ofstream(dir / name / "controlnet.json") << json;
    };
    const std::string sd15 = R"({"kind": "controlnet", "type": "sd15",
        "components": {"controlnet": {"onnx": "controlnet.onnx"}}, "down_block_residuals": 12})";
    const std::string sdxl = R"({"kind": "controlnet", "type": "sdxl",
        "components": {"controlnet": {"onnx": "controlnet.onnx"}}, "down_block_residuals": 9})";
    add("control_v11p_sd15_depth", sd15);
    add("control_v11p_sd15_canny", sd15);
    add("control_sdxl_canny", sdxl);
    add("empty_folder", "");
    add("broken", "{ not json");
    std::ofstream(dir / "a_file.txt") << "x";

    const auto all = controlnet::scan(dir);
    CHECK(all.size() == 3);
    if (all.size() == 3) {
        CHECK(all[0].id == "control_sdxl_canny" && all[0].type == ModelType::SDXL);
        CHECK(all[1].id == "control_v11p_sd15_canny" && all[1].name == "canny");
        CHECK(all[1].dir == (dir / "control_v11p_sd15_canny").string());
        CHECK(all[2].id == "control_v11p_sd15_depth" && all[2].type == ModelType::SD15);
    }
    CHECK(controlnet::forModel(all, ModelType::SD15).size() == 2);
    CHECK(controlnet::forModel(all, ModelType::SDXL).size() == 1);

    // An import in progress and what a replaced ControlNet left are not listed.
    add("control_v11p_sd15_pose.staging", sd15);
    add("control_v11p_sd15_canny.old", sd15);
    CHECK(controlnet::scan(dir).size() == 3);
}

// The CONTROLNET card's state (ControlCardState.hpp): one ControlNet per
// family, what a preset or Reuse puts on it, what a restart brings back, the
// way a photo is read, and when a preview is asked for.
void testControlCardState(const fs::path& tmp) {
    using namespace controlnet;
    using Picture = CardState::Picture;
    const std::vector<Entry> sd15 = {
        {"sd15_canny", "/c/sd15_canny", "canny", ModelType::SD15, Reads::Edges},
        {"sd15_depth", "/c/sd15_depth", "depth", ModelType::SD15, Reads::Depth},
        {"sd15_pose", "/c/sd15_pose", "pose", ModelType::SD15, Reads::Pose},
    };
    std::vector<Entry> all = sd15;
    all.push_back({"xl_canny", "/c/xl_canny", "canny", ModelType::SDXL, Reads::Edges});
    all.push_back({"xl_depth", "/c/xl_depth", "depth", ModelType::SDXL, Reads::Depth});
    const std::vector<DetectorChoice> poses  = {{"p1", "Pose one"}, {"p2", "Pose two"}};
    const std::vector<DetectorChoice> depths = {{"d1", "Depth one"}, {"d2", "Depth two"}};

    // Nothing installed: a picture guides nothing.
    {
        CardState card;
        card.setImage("/p/photo.png");
        CHECK(card.on() && !card.shownOn() && !card.active() && card.whyNotRun(false).empty());
        CHECK(!card.setKind(Reads::Edges) && !card.has(Reads::Edges) && card.netsOfKind().empty());
        card.clearImage();
        CHECK(!card.on());
        CHECK(card.selected() == nullptr && card.settings().id.empty());
        CHECK(card.saved() == SavedCard{});
    }

    CardState card;
    card.setInstalled(all);
    card.setDetectors(poses, depths);
    CHECK(card.nets().size() == 3);
    CHECK(card.selected() && card.selected()->id == "sd15_canny");
    CHECK(!card.on() && card.whyNotRun(false).empty() && !card.whyNotRun(true).empty());
    card.setImage("/p/photo.png");   // a picture turns it on
    CHECK(card.on() && card.shownOn() && card.active() && card.whyNotRun(true).empty());
    card.clearImage();
    CHECK(!card.on() && !card.active());
    card.setImage("/p/photo.png");

    // What is read: its ControlNet, and a photo read the way that one was
    // trained on.
    CHECK(card.setKind(Reads::Depth));
    CHECK(card.selected()->id == "sd15_depth" && card.method() == ImageMethod::Depth);
    CHECK(card.detectorChoices().size() == 2 && card.detectorIndex() == 0);
    CHECK(card.setDetector("d2") && card.detector() == "d2" && card.detectorIndex() == 1);
    CHECK(!card.setDetector("p1") && card.setKind(Reads::Depth) && card.detector() == "d2");
    CHECK(card.setNet("sd15_pose") && !card.setNet("xl_canny") && !card.setNet("gone"));
    CHECK(card.selected()->id == "sd15_pose" && card.method() == ImageMethod::Pose);
    CHECK(card.detector().empty());                          // d2 was a depth detector
    CHECK(card.setKind(Reads::Edges) && !card.setKind(Reads::Unknown));
    CHECK(card.selected()->id == "sd15_canny" && card.method() == ImageMethod::Canny);
    CHECK(card.detectorChoices().empty());
    CHECK(card.setKind(Reads::Depth));
    CHECK(card.selected()->id == "sd15_depth" && card.netIndex() == 1);

    // The other family reads the same thing, when it has a ControlNet for it.
    card.setFamily(ModelType::SDXL);
    CHECK(card.nets().size() == 2 && card.selected()->id == "xl_depth");
    CHECK(card.method() == ImageMethod::Depth);
    // It has none for a pose: its own choice stays, and the pose is back with
    // the family that reads it.
    card.setFamily(ModelType::SD15);
    CHECK(card.setKind(Reads::Pose) && card.setDetector("p2"));
    card.setFamily(ModelType::SDXL);
    CHECK(card.selected()->id == "xl_depth" && card.method() == ImageMethod::Depth);
    card.setFamily(ModelType::SD15);
    CHECK(card.selected()->id == "sd15_pose" && card.method() == ImageMethod::Pose);
    CHECK(card.setKind(Reads::Edges));
    card.setFamily(ModelType::SDXL);
    CHECK(card.selected()->id == "xl_canny" && card.method() == ImageMethod::Canny);
    CHECK(!card.has(Reads::Pose) && !card.setKind(Reads::Pose) && card.setKind(Reads::Depth));
    CHECK(card.selected()->id == "xl_depth" && card.method() == ImageMethod::Depth);
    card.setFamily(ModelType::SD15);
    CHECK(card.selected()->id == "sd15_depth");
    card.setFamily(ModelType::SDXL);
    CHECK(card.selected()->id == "xl_depth");
    // Of several of the kind, the family's own choice and not the first.
    {
        CardState two;
        std::vector<Entry> nets = all;
        nets.push_back({"xl_canny_mid", "/c/xl_canny_mid", "mid", ModelType::SDXL, Reads::Edges});
        two.setInstalled(nets);
        two.setFamily(ModelType::SDXL);
        CHECK(two.setNet("xl_canny_mid"));
        two.setFamily(ModelType::SD15);
        CHECK(two.selected()->id == "sd15_canny");
        two.setFamily(ModelType::SDXL);
        CHECK(two.selected()->id == "xl_canny_mid");
    }
    CHECK(card.saved().idSd15 == "sd15_depth" && card.saved().idSdxl == "xl_depth");
    CHECK(card.saved().settings.id == "xl_depth" && card.saved().on);

    // A preset or Reuse: its ControlNet for its own family only, the values
    // clamped. The other family keeps its choice.
    {
        CardSettings preset;
        preset.id       = "sd15_pose";
        preset.image    = "/p/pose.png";
        preset.method   = ImageMethod::Pose;
        preset.strength = 5.0f;
        preset.detector = "p2";
        card.put(preset, ModelType::SD15);
        CHECK(card.selected()->id == "sd15_pose" && card.image() == "/p/pose.png");
        CHECK(card.method() == ImageMethod::Pose && card.detector() == "p2" && card.detectorIndex() == 1);
        CHECK(card.strength() == kStrengthMax);
        card.setFamily(ModelType::SDXL);
        CHECK(card.selected()->id == "xl_depth");            // was lost: the id went to both families
        CHECK(card.method() == ImageMethod::Depth && card.detector().empty());

        // A ControlNet that is not installed selects nothing; the values are put.
        CardSettings gone;
        gone.id     = "gone";
        gone.method = ImageMethod::AsGiven;
        card.put(gone, ModelType::SDXL);
        CHECK(card.selected()->id == "xl_depth" && card.method() == ImageMethod::AsGiven);
        CHECK(card.image().empty());
        CHECK(card.saved().idSd15 == "sd15_pose" && card.saved().idSdxl == "xl_depth");
    }

    // A restart. On a family with no ControlNet installed: the card is on but
    // shown off, its ControlNet's id and the way the photo is read are kept.
    {
        CardState back;
        back.setInstalled(sd15);
        back.setDetectors(poses, depths);
        SavedCard saved;
        saved.on                = true;
        saved.settings.id       = "xl_depth";
        saved.settings.image    = (tmp / "no_such_control.png").string();
        saved.settings.method   = ImageMethod::Depth;
        saved.settings.detector = "d2";
        saved.idSd15            = "sd15_depth";
        saved.idSdxl            = "xl_depth";
        back.restore(saved, ModelType::SDXL);
        CHECK(back.on() && !back.shownOn() && !back.active());
        CHECK(back.image().empty());                         // the file is gone
        CHECK(back.nets().empty() && back.settings().id.empty());
        CHECK(back.saved().settings.id == "xl_depth" && back.saved().idSdxl == "xl_depth");
        CHECK(back.method() == ImageMethod::Depth && back.detector() == "d2");
        // Installed later (an import): selected.
        back.setInstalled(all);
        CHECK(back.selected() && back.selected()->id == "xl_depth" && back.shownOn());
        back.setFamily(ModelType::SD15);
        CHECK(back.selected()->id == "sd15_depth");
        CHECK(back.method() == ImageMethod::Depth && back.detector() == "d2");

        // A new scan keeps the selection by id; a ControlNet removed leaves
        // the first one.
        back.setInstalled({all[1], all[2], all[3]});
        CHECK(back.selected()->id == "sd15_depth" && back.netIndex() == 0);
        back.setInstalled({all[0], all[2]});
        CHECK(back.selected()->id == "sd15_canny" && back.method() == ImageMethod::Canny);

        // An image that is there is put back; an id that is not installed
        // gives the family's first.
        const fs::path image = tmp / "control_card_image.png";
        std::ofstream(image) << "x";
        saved.settings.image = image.string();
        saved.idSd15         = "gone";
        CardState again;
        again.setInstalled(all);
        again.restore(saved, ModelType::SD15);
        CHECK(again.image() == image.string() && again.active());
        CHECK(again.selected()->id == "sd15_canny" && again.saved().idSd15 == "sd15_canny");
        CHECK(again.saved().idSdxl == "xl_depth");
        // One that was off comes back without its picture.
        saved.on = false;
        again.restore(saved, ModelType::SD15);
        CHECK(!again.on() && again.image().empty());
    }

    // The ways to read the picture: not one whose detector is not installed.
    {
        using M = ImageMethod;
        CardState m;
        m.setInstalled({{"custom", "/c/custom", "custom", ModelType::SD15, Reads::Unknown},
                        {"b_canny", "/c/b_canny", "b", ModelType::SD15, Reads::Edges},
                        {"c_canny", "/c/c_canny", "c", ModelType::SD15, Reads::Edges}});
        CHECK(m.method() == M::Canny && (m.methods() == std::vector<M>{M::Canny, M::AsGiven}));
        CHECK(!m.setMethod(M::Pose) && m.setMethod(M::AsGiven) && m.method() == M::AsGiven);
        m.setDetectors({{"p1", "Pose one"}}, {});
        CHECK((m.methods() == std::vector<M>{M::Canny, M::Pose, M::AsGiven}));
        CHECK(m.setMethod(M::Pose) && m.setDetector("p1") && m.setMethod(M::Pose) && m.detector() == "p1");
        CHECK(m.setMethod(M::AsGiven) && m.detector().empty() && !m.setDetector("p1"));
        // Several of one kind: the one in use stays when its kind is asked.
        CHECK(m.netsOfKind().size() == 1 && m.setKind(Reads::Edges) && m.selected()->id == "b_canny");
        CHECK(m.method() == M::AsGiven && m.netsOfKind().size() == 2);
        CHECK(m.setNet("c_canny") && m.setKind(Reads::Edges) && m.selected()->id == "c_canny");
        // A run that would read a photo with no detector waits.
        m.setInstalled({{"a_pose", "/c/a_pose", "a", ModelType::SD15, Reads::Pose}});
        m.setImage("/p/a.png");
        CHECK(m.setMethod(M::Pose) && m.whyNotRun(false).empty());
        m.setDetectors({}, {});
        CHECK(!m.whyNotRun(false).empty() && m.setMethod(M::AsGiven) && m.whyNotRun(false).empty());
        m.setEdgeDetail(3.0f);
        m.setStrength(-1.0f);
        CHECK(m.edgeDetail() == 1.0f && m.strength() == 0.0f);
    }

    // The preview: asked for when what it depends on changes.
    {
        CardState p;
        p.setInstalled(all);
        CHECK(!p.previewStep(512, 512, false));              // off
        p.setOn(true);
        CHECK(!p.previewStep(512, 512, false));              // no image
        p.setImage("/p/a.png");
        auto ask = p.previewStep(512, 512, false);
        CHECK(ask.has_value());
        if (ask) {
            CHECK(ask->key == "/p/a.png|512x512|edges 200");
            CHECK(ask->image == "/p/a.png" && ask->width == 512 && ask->height == 512);
            CHECK(std::holds_alternative<CannyEdges>(ask->spec));
            CHECK(p.previewIsFor(ask->key) && !p.previewIsFor("another"));
        }
        CHECK(p.picture() == Picture::Awaited && p.note().empty());
        CHECK(!p.previewStep(512, 512, false));              // the same
        p.previewMade();
        CHECK(p.picture() == Picture::Shown);
        ask = p.previewStep(768, 512, false);                // the run's size
        CHECK(ask && ask->key == "/p/a.png|768x512|edges 200");
        CHECK(p.picture() == Picture::Awaited);
        p.setEdgeDetail(1.0f);
        ask = p.previewStep(768, 512, false);
        CHECK(ask && ask->key == "/p/a.png|768x512|edges 50");
        // Given as it is: bars for an edge ControlNet, cut for a depth one.
        CHECK(p.setMethod(ImageMethod::AsGiven));
        ask = p.previewStep(768, 512, false);
        CHECK(ask && ask->key == "/p/a.png|768x512|as given");
        CHECK(p.setKind(Reads::Depth));
        ask = p.previewStep(768, 512, false);
        CHECK(ask && ask->key == "/p/a.png|768x512|as given, cut");
        p.previewMade();

        // A pose: needs a detector, and waits for the end of a run.
        CardSettings pose;
        pose.id     = "sd15_pose";
        pose.image  = "/p/a.png";
        pose.method = ImageMethod::Pose;
        p.put(pose, ModelType::SD15);
        CHECK(!p.previewStep(768, 512, false));
        CHECK(p.picture() == Picture::None && p.note() == "No pose detector installed");
        p.setDetectors({{"p1", "Pose one"}}, {});
        CHECK(!p.previewStep(768, 512, true));               // a run is on
        CHECK(p.note().empty());
        ask = p.previewStep(768, 512, false);
        CHECK(ask && std::holds_alternative<PoseOf>(ask->spec));
        CHECK(p.picture() == Picture::Awaited && p.previewNote() == "Detecting pose...");
        CHECK(p.note().empty());                             // said in the picture's place
        p.previewFailed("No pose found in this image");
        CHECK(p.picture() == Picture::None && p.note() == "No pose found in this image");
        CHECK(!p.previewStep(768, 512, false));
        // New detectors: asked again.
        p.setDetectors({{"p1", "Pose one"}}, {});
        CHECK(p.previewStep(768, 512, false).has_value());

        // An image that cannot be read is dropped.
        CHECK(p.dropUnreadableImage() == "/p/a.png");
        CHECK(p.image().empty() && !p.active() && p.picture() == Picture::None);
        CHECK(!p.previewStep(768, 512, false));

        // Off: the picture goes; on again: asked again. The × button.
        p.setImage("/p/b.png");
        CHECK(p.previewStep(768, 512, false).has_value());
        p.previewMade();
        p.setOn(false);
        CHECK(!p.previewStep(768, 512, false) && p.picture() == Picture::None);
        p.setOn(true);
        CHECK(p.previewStep(768, 512, false).has_value());
        p.previewMade();
        p.clearImage();
        CHECK(p.image().empty() && p.picture() == Picture::None);
    }
}
