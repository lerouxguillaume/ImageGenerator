// The app's end of the engine: the messages as the app writes and reads them,
// the child process it talks with, and the client against a fake engine
// (tests/engine/fake_engine.py), which answers as each scenario tells it.
#include "TestSupport.hpp"

#include "engine/EngineClient.hpp"
#include "engine/EngineJob.hpp"
#include "sd/core/SdNoise.hpp"
#include "engine/EngineMessages.hpp"
#include "engine/EngineStatus.hpp"
#include "platform/Subprocess.hpp"
#include "sampling/SdSampler.hpp"

#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <cmath>
#include <mutex>
#include <stop_token>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;

// The python3 the configure found, and the repository: without a Python the
// tests that need a process say so and check nothing.
const std::string kPython = ENGINE_TEST_PYTHON;
const fs::path    kRoot   = ENGINE_SOURCE_DIR;

bool havePython() {
    if (!kPython.empty()) return true;
    std::cerr << "engine tests: no python3 was found at the configure; the tests with a process are not run\n";
    return false;
}

engine::Chunk chunk(std::vector<std::int64_t> words, bool second = false) {
    engine::Chunk c;
    c.ids = {49406};
    c.ids.insert(c.ids.end(), words.begin(), words.end());
    c.ids.resize(77, 49407);
    c.weights.assign(77, 1.0f);
    if (second) {
        c.ids2 = {49406};
        c.ids2.insert(c.ids2.end(), words.begin(), words.end());
        c.ids2.push_back(49407);
        c.ids2.resize(77, 0);
    }
    return c;
}

engine::Job job(int steps = 3, std::vector<std::int64_t> seeds = {1}) {
    engine::Job j;
    j.modelDir         = "/models/été";
    j.width            = 512;
    j.height           = 768;
    j.steps            = steps;
    j.sampler          = "dpmpp_2m";
    j.schedule         = "karras";
    j.guidance         = 7.0f;
    j.negativeGuidance = 7.0f;
    j.cfgRescale       = 0.7f;
    j.prompt           = {chunk({320, 1125})};
    j.negative         = {chunk({})};
    for (const std::int64_t seed : seeds)
        j.images.push_back({seed, "/run/" + std::to_string(seed) + ".noise", "/run/" + std::to_string(seed) + ".rgb", {}});
    return j;
}

template <class T>
const T* as(const failure::Result<engine::Message>& parsed) {
    return parsed ? std::get_if<T>(&parsed.value()) : nullptr;
}

} // namespace

void testEngineMessages(const fs::path& tmp) {
    using nlohmann::json;
    using namespace engine;

    // ── What the app sends ───────────────────────────────────────────────────
    CHECK(json::parse(loadLine(4, "/m")) == json({{"type", "load"}, {"id", 4}, {"model_dir", "/m"}}));
    CHECK(json::parse(releaseLine(5)) == json({{"type", "release"}, {"id", 5}}));
    CHECK(json::parse(cancelLine(6)) == json({{"type", "cancel"}, {"id", 6}}));

    const std::string line = jobLine(7, job(20, {42, 43}));
    // One line of ASCII, whatever the paths hold.
    CHECK(line.find('\n') == std::string::npos);
    CHECK(std::all_of(line.begin(), line.end(), [](char c) { return static_cast<unsigned char>(c) < 128; }));
    const json sent = json::parse(line);
    CHECK(sent["type"] == "job" && sent["id"] == 7 && sent["model_dir"] == "/models/été");
    CHECK(sent["width"] == 512 && sent["height"] == 768 && sent["steps"] == 20);
    CHECK(sent["sampler"] == "dpmpp_2m" && sent["schedule"] == "karras");
    CHECK(sent["guidance"] == 7.0 && sent["negative_guidance"] == 7.0);
    CHECK(sent["cfg_rescale"].get<float>() == 0.7f);
    CHECK(sent["crop_top"] == 0 && sent["crop_left"] == 0);
    CHECK(sent["prompt"].size() == 1 && sent["prompt"][0]["ids"].size() == 77 && sent["prompt"][0]["weights"].size() == 77);
    CHECK(sent["prompt"][0]["ids"][1] == 320 && sent["prompt"][0]["ids"][3] == 49407);
    CHECK(!sent["prompt"][0].contains("ids_2"));   // a model with one encoder
    CHECK(sent["images"].size() == 2 && sent["images"][1]["seed"] == 43 && sent["images"][1]["noise"] == "/run/43.noise"
          && sent["images"][1]["output"] == "/run/43.rgb");
    CHECK(sent["loras"].is_array() && sent["loras"].empty());   // always sent: none is the plain model
    // Always sent too: 0 is a run from noise alone, which has no source.
    CHECK(sent["start_step"] == 0 && !sent.contains("source"));
    // One pass: no hires, and no noise for one.
    CHECK(!sent.contains("hires") && !sent["images"][0].contains("hires_noise"));
    CHECK(sent.size() == 19 && sent["preview"] == false);   // nothing the engine would refuse as unknown

    // The LoRAs of the run, in its order, each with its strength.
    Job fused = job();
    fused.loras = {{"/loras/été.safetensors", 0.8f}, {"/loras/b.safetensors", -0.5f}};
    const json sentFused = json::parse(jobLine(9, fused));
    CHECK(sentFused["loras"].size() == 2 && sentFused["loras"][0]["path"] == "/loras/été.safetensors"
          && sentFused["loras"][0]["strength"].get<float>() == 0.8f && sentFused["loras"][1]["strength"] == -0.5
          && sentFused["loras"][0].size() == 2);

    Job xl = job();
    xl.prompt   = {chunk({320}, true)};
    xl.negative = {chunk({}, true)};
    const json sentXl = json::parse(jobLine(8, xl));
    CHECK(sentXl["prompt"][0]["ids_2"].size() == 77 && sentXl["prompt"][0]["ids_2"][2] == 49407
          && sentXl["prompt"][0]["ids_2"][3] == 0);

    // A text that is not UTF-8 is no line at all.
    CHECK(throws([] { (void)loadLine(1, "/m/\xff\xfe"); }));

    // The engine's own reader takes every line the app writes: the two sides
    // of the protocol checked against each other (engine/messages.py needs no torch).
    if (havePython()) {
        const fs::path lines = tmp / "lines.txt";
        {
            std::ofstream f(lines);
            f << loadLine(1, "/models/été") << "\n" << releaseLine(2) << "\n" << cancelLine(3) << "\n"
              << jobLine(4, job(20, {42, 43})) << "\n" << jobLine(5, xl) << "\n" << jobLine(6, fused) << "\n";
        }
        const std::string code =
            "import sys\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "from engine import PROTOCOL_VERSION, messages\n"
            "for line in open(sys.argv[2], encoding='utf-8'):\n"
            "    r = messages.parse_request(line)\n"
            "    print(type(r).__name__, r.id, getattr(r, 'model_dir', ''), len(getattr(r, 'images', ())),\n"
            "          getattr(r, 'cfg_rescale', ''))\n"
            "    if getattr(r, 'loras', ()):\n"
            "        print('loras', [(l.path, round(l.strength, 3)) for l in r.loras])\n"
            "print('protocol', PROTOCOL_VERSION)\n";
        std::vector<std::string> out;
        const int exitCode = runToCompletion({kPython, "-c", code, kRoot.string(), lines.string()},
                                             [&](const std::string& l) { out.push_back(l); });
        CHECK(exitCode == 0);
        CHECK(out.size() == 8);
        if (out.size() == 8) {
            CHECK(out[0] == "Load 1 /models/été 0 ");
            CHECK(out[1] == "Release 2  0 ");
            CHECK(out[2] == "Cancel 3  0 ");
            CHECK(out[3].starts_with("Job 4 /models/été 2 0.69999"));
            CHECK(out[4].starts_with("Job 5 /models/été 1 "));
            CHECK(out[5].starts_with("Job 6 /models/été 1 "));
            CHECK(out[6] == "loras [('/loras/été.safetensors', 0.8), ('/loras/b.safetensors', -0.5)]");
            CHECK(out[7] == "protocol " + std::to_string(kProtocolVersion));
        } else {
            for (const std::string& l : out) std::cerr << "  " << l << "\n";
        }
    }

    // ── What the engine sends ────────────────────────────────────────────────
    const auto ready = parse(R"({"type":"ready","protocol":1,"versions":{"python":"3.12.3","torch":"2.15.0+cu132"},)"
                             R"("device":{"kind":"cuda","name":"RTX","memory_mb":12282,"runtime":"CUDA 13.2"}})");
    CHECK(as<Ready>(ready) && as<Ready>(ready)->protocol == 1 && as<Ready>(ready)->versions.at("torch") == "2.15.0+cu132"
          && as<Ready>(ready)->deviceKind == "cuda" && as<Ready>(ready)->deviceMemoryMb == 12282
          && as<Ready>(ready)->deviceRuntime == "CUDA 13.2");
    const auto fatal = parse(R"({"type":"fatal","kind":"environment","message":"torch is 1.0"})");
    CHECK(as<Fatal>(fatal) && as<Fatal>(fatal)->kind == kFatalEnvironment && as<Fatal>(fatal)->message == "torch is 1.0");
    CHECK(as<Beat>(parse(R"({"type":"beat"})")));
    const auto stage = parse(R"({"type":"stage","id":3,"stage":"denoising"})");
    CHECK(as<Stage>(stage) && as<Stage>(stage)->id == 3 && as<Stage>(stage)->stage == kStageDenoising);
    const auto step = parse(R"({"type":"step","id":3,"image":2,"step":5,"steps":20})");
    CHECK(as<Step>(step) && as<Step>(step)->image == 2 && as<Step>(step)->step == 5 && as<Step>(step)->steps == 20);
    CHECK(as<Step>(step) && as<Step>(step)->latent.empty());
    {
        // With the image as the run sees it: halves, little-endian, in
        // base64. Here 1, -2, 0.5, 0, 65504 (the largest), 2^-24 (the
        // smallest, below the normal ones), -0 and 1/3 as a half holds it: one
        // cell of 4 planes, twice over (2 x 1).
        const auto seen = parse(R"({"type":"step","id":3,"image":1,"step":1,"steps":2,)"
                                R"("latent":"ADwAwAA4AAD/ewEAAIBVNQ==","latent_width":2,"latent_height":1})");
        const Step* s = as<Step>(seen);
        CHECK(s && s->latentWidth == 2 && s->latentHeight == 1
              && (s->latent == std::vector<float>{1.0f, -2.0f, 0.5f, 0.0f, 65504.0f, 5.9604645e-8f, -0.0f, 0.33325195f}));
        CHECK(s && s->latent.size() == 8 && std::signbit(s->latent[6]));
        // Not the size it says, not whole values, not base64: not read.
        CHECK(!parse(R"({"type":"step","id":3,"image":1,"step":1,"steps":2,"latent":"ADwAwAA4AAD/ewEAAIBVNQ==",)"
                     R"("latent_width":2,"latent_height":2})"));
        CHECK(!parse(R"({"type":"step","id":3,"image":1,"step":1,"steps":2,"latent":"ADwA",)"
                     R"("latent_width":1,"latent_height":1})"));
        CHECK(!parse(R"({"type":"step","id":3,"image":1,"step":1,"steps":2,"latent":"A?wAwAA4AAA=",)"
                     R"("latent_width":1,"latent_height":1})"));
        CHECK(!parse(R"({"type":"step","id":3,"image":1,"step":1,"steps":2,"latent":"ADwAwAA4AAA="})"));
    }
    const auto image = parse(R"({"type":"image","id":3,"image":1,"path":"/run/\u00e9t\u00e9.rgb","width":512,"height":768})");
    CHECK(as<ImageWritten>(image) && as<ImageWritten>(image)->path == "/run/été.rgb" && as<ImageWritten>(image)->height == 768);
    const auto skipped = parse(R"({"type":"skipped","id":3,"image":2,"part":"vae","message":"not numbers"})");
    CHECK(as<Skipped>(skipped) && as<Skipped>(skipped)->part == "vae" && as<Skipped>(skipped)->image == 2);
    const auto done = parse(R"({"type":"done","id":3,"stopped":false,"images":2,"skipped":1})");
    CHECK(as<Done>(done) && !as<Done>(done)->stopped && as<Done>(done)->images == 2 && as<Done>(done)->skipped == 1);
    const auto stopped = parse(R"({"type":"done","id":3,"stopped":true})");
    CHECK(as<Done>(stopped) && as<Done>(stopped)->stopped && as<Done>(stopped)->images == 0);
    const auto released = parse(R"({"type":"done","id":9,"stopped":false,"reserved_mb":20,"free_mb":11000,"total_mb":12282})");
    CHECK(as<Done>(released) && as<Done>(released)->reservedMb == 20 && as<Done>(released)->totalMb == 12282);
    const auto failed = parse(R"({"type":"failed","id":3,"kind":"out_of_memory","message":"The card is full."})");
    CHECK(as<Failed>(failed) && as<Failed>(failed)->id == 3 && as<Failed>(failed)->kind == kFailureOutOfMemory);
    const auto unread = parse(R"({"type":"failed","id":null,"kind":"bad_input","message":"not JSON"})");
    CHECK(as<Failed>(unread) && !as<Failed>(unread)->id);

    // A field this app does not know is passed over; what it needs must be there.
    CHECK(as<Step>(parse(R"({"type":"step","id":3,"image":1,"step":1,"steps":2,"seconds":0.04})")));
    for (const char* bad : {"", "not json", "[1]", "{}", R"({"type":"telepathy","id":1})", R"({"type":"step","id":3})",
                            R"({"type":"step","id":"3","image":1,"step":1,"steps":2})",
                            R"({"type":"step","id":3,"image":-1,"step":1,"steps":2})",
                            R"({"type":"done","id":3})", R"({"type":"done","id":3,"stopped":"no"})",
                            R"({"type":"failed","kind":"internal","message":"x"})",
                            R"({"type":"ready","protocol":1,"versions":{}})"}) {
        const auto parsed = parse(bad);
        CHECK(!parsed);
        if (parsed) std::cerr << "  read as a message: " << bad << "\n";
    }

    // The request a message is about.
    CHECK(idOf(step.value()) == 3 && idOf(done.value()) == 3 && idOf(failed.value()) == 3);
    CHECK(!idOf(ready.value()) && !idOf(Message{Beat{}}) && !idOf(unread.value()));

    // A failure in the app's terms.
    CHECK(failureOf(Failed{3, "out_of_memory", "Full."}).kind == failure::Kind::CardFull);
    CHECK(failureOf(Failed{3, "model_load", "No model."}).kind == failure::Kind::Input);
    CHECK(failureOf(Failed{3, "bad_input", "Not built."}).kind == failure::Kind::Input);
    CHECK(failureOf(Failed{3, "internal", "KeyError: x"}).kind == failure::Kind::Other);
    CHECK(failureOf(Failed{3, "something new", "?"}).kind == failure::Kind::Other);
    CHECK(failureOf(Failed{3, "model_load", "No model."}).userText == "No model.");
}

// A run of the app as a job of the engine.
void testEngineJob(const fs::path& tmp) {
    using namespace engine;

    // ── What the engine does not make yet is refused by its name ─────────────
    const GenerationParams plain;
    CHECK(whyNotYet(plain).empty());
    const auto refused = [](const GenerationParams& p, const std::string& named) {
        const std::string why = whyNotYet(p);
        const bool ok = why.find(named) != std::string::npos && why.find("not built yet") != std::string::npos;
        if (!ok) std::cerr << "  for " << named << ": " << why << "\n";
        return ok;
    };
    // A LoRA is the engine's to fuse.
    { GenerationParams p; p.loras.push_back({"a.safetensors", 0.8f}); CHECK(whyNotYet(p).empty()); }
    // An Edit of an image as a whole is the engine's too, at any strength.
    { GenerationParams p; p.initImagePath = "a.png"; p.strength = 0.4f; CHECK(whyNotYet(p).empty()); }
    { GenerationParams p; p.initImagePath = "a.png"; p.maskPath = "m.png"; CHECK(refused(p, "Redrawing")); }
    { GenerationParams p; p.initImagePath = "a.png"; p.maskGrey = {255}; CHECK(refused(p, "Redrawing")); }
    { GenerationParams p; p.initImagePath = "a.png"; p.extend.left = 64; CHECK(refused(p, "Extending")); }
    // A second pass at a larger size is the engine's: the latent enlarged, the
    // image, or the image by an upscaler.
    { GenerationParams p; p.hires.enabled = true; CHECK(whyNotYet(p).empty()); }
    { GenerationParams p; p.hires.enabled = true; p.hires.mode = UpscaleMode::Latent; CHECK(whyNotYet(p).empty()); }
    { GenerationParams p; p.hires.enabled = true; p.hires.mode = UpscaleMode::Upscaler; CHECK(whyNotYet(p).empty()); }
    // An upscaler chosen for a pass that is not asked refuses nothing.
    { GenerationParams p; p.hires.mode = UpscaleMode::Upscaler; CHECK(whyNotYet(p).empty()); }
    { GenerationParams p; p.control.modelDir = "/c"; CHECK(refused(p, "ControlNet")); }
    { GenerationParams p; p.regions.push_back({0.0f, 0.0f, 0.5f, 1.0f, "a cat"}); CHECK(refused(p, "Regions")); }
    // Every sampler with each schedule is made.
    for (const Sampler sampler : sd::kSamplers)
        for (const NoiseSchedule schedule : sd::kSchedules) {
            GenerationParams p;
            p.sampler  = sampler;
            p.schedule = schedule;
            CHECK(whyNotYet(p).empty());
        }
    { GenerationParams p; p.debug.latentPath = "l.npy"; CHECK(refused(p, "debug")); }
    // What it does make: every setting of a plain run.
    {
        GenerationParams p;
        p.numSteps = 30; p.guidanceScale = 5.0f; p.negativeGuidanceScale = 3.0f; p.cfgRescale = 0.7f;
        p.numImages = 4; p.contactSheet = true; p.width = 768; p.height = 512; p.seed = 9; p.cropTop = 8;
        CHECK(whyNotYet(p).empty());
    }

    // ── A chunk for each encoder ─────────────────────────────────────────────
    prompt_chunks::Chunk cut = prompt_chunks::emptyChunk();
    cut.ids[1] = 320;
    cut.ids[2] = 1125;
    const Chunk single = chunkOf(cut, false);
    CHECK(single.ids == cut.ids && single.weights == cut.weights && single.ids2.empty());
    const Chunk both = chunkOf(cut, true);
    // The first encoder's padding is end-of-text; the second's is 0 after the
    // first end-of-text token, which stays.
    CHECK(both.ids == cut.ids && both.ids[3] == 49407 && both.ids[76] == 49407);
    CHECK(both.ids2.size() == 77 && both.ids2[0] == 49406 && both.ids2[1] == 320 && both.ids2[2] == 1125
          && both.ids2[3] == 49407 && both.ids2[4] == 0 && both.ids2[76] == 0);
    // A chunk that is full has no padding to change.
    prompt_chunks::Chunk full = prompt_chunks::emptyChunk();
    for (std::size_t i = 1; i < 76; ++i) full.ids[i] = 320;
    CHECK(chunkOf(full, true).ids2 == full.ids);

    // ── The job ──────────────────────────────────────────────────────────────
    GenerationParams p;
    p.guidanceScale = 6.0f;
    p.cfgRescale    = 0.5f;
    p.cropTop       = 16;
    p.cropLeft      = 8;
    prompt_chunks::Plan two;
    two.chunks = {cut, prompt_chunks::emptyChunk()};
    prompt_chunks::Plan neg;
    neg.chunks = {prompt_chunks::emptyChunk(), prompt_chunks::emptyChunk()};
    const Job made = jobOf("/m", p, 832, 1216, 25, two, neg, true);
    CHECK(made.modelDir == "/m" && made.width == 832 && made.height == 1216 && made.steps == 25);
    CHECK(made.sampler == "dpmpp_2m" && made.schedule == "karras");
    // No negative guidance set means the guidance itself.
    CHECK(made.guidance == 6.0f && made.negativeGuidance == 6.0f && made.cfgRescale == 0.5f);
    CHECK(made.cropTop == 16 && made.cropLeft == 8);
    CHECK(made.prompt.size() == 2 && made.negative.size() == 2 && made.prompt[0].ids2[4] == 0 && made.images.empty());
    CHECK(made.loras.empty());
    // Not an Edit: from its first step, no source.
    CHECK(made.startStep == 0 && made.source.empty());
    CHECK(jobLine(1, made).find("\"start_step\":0") != std::string::npos
          && jobLine(1, made).find("\"source\"") == std::string::npos);
    // An Edit starts where the ONNX path starts it: the lower the strength the
    // later, never past the last step, and at full strength at the first.
    {
        GenerationParams edit = p;
        edit.initImagePath = "a.png";
        edit.numSteps      = 20;
        edit.strength      = 0.5f;
        CHECK(jobOf("/m", edit, 512, 512, 20, two, neg, false).startStep == 10);
        CHECK(jobOf("/m", edit, 512, 512, 20, two, neg, false).startStep == edit.baseStartStep());
        edit.strength = 0.0f;
        CHECK(jobOf("/m", edit, 512, 512, 20, two, neg, false).startStep == 19);
        edit.strength = 1.0f;
        CHECK(jobOf("/m", edit, 512, 512, 20, two, neg, false).startStep == 0);
    }
    // The run's LoRAs in its order, each file by its whole path (the engine's
    // working folder is not the app's) and its strength as it is.
    {
        GenerationParams with = p;
        const std::string whole = (tmp / "a.safetensors").string();
        with.loras = {{whole, 0.8f}, {"loras/b.safetensors", -0.5f}};
        const Job fused = jobOf("/m", with, 512, 512, 20, two, neg, false);
        CHECK(fused.loras.size() == 2 && fused.loras[0].path == whole && fused.loras[0].strength == 0.8f
              && fused.loras[1].strength == -0.5f);
        CHECK(fused.loras.size() == 2 && fs::path(fused.loras[1].path).is_absolute()
              && fs::path(fused.loras[1].path).filename() == "b.safetensors");
    }
    // The second pass: the same shape is the plain resize, in pixels or in
    // latent cells; another shape (each side of a pass is a multiple of 64) is
    // covered, what is over cut half on each side, as the ONNX path resizes.
    {
        const JobHires pixel = hiresOf(false, {512, 768}, {768, 1152}, 20, 10);
        CHECK(pixel == (JobHires{"pixel", 768, 1152, 768, 1152, 0, 0, 20, 10}));
        const JobHires latent = hiresOf(true, {512, 768}, {768, 1152}, 20, 10);
        CHECK(latent == (JobHires{"latent", 768, 1152, 96, 144, 0, 0, 20, 10}));
        CHECK(hiresOf(false, {768, 512}, {896, 640}, 30, 15) == (JobHires{"pixel", 896, 640, 960, 640, 32, 0, 30, 15}));
        CHECK(hiresOf(true, {768, 512}, {896, 640}, 30, 15) == (JobHires{"latent", 896, 640, 120, 80, 4, 0, 30, 15}));
    }
    p.negativeGuidanceScale = 2.0f;
    CHECK(jobOf("/m", p, 512, 512, 20, two, neg, false).negativeGuidance == 2.0f);
    CHECK(jobOf("/m", p, 512, 512, 20, two, neg, false).prompt[0].ids2.empty());
    // The engine's own reader takes it (with its images).
    if (havePython()) {
        Job sent = made;
        sent.images.push_back({4, "/run/1.noise", "/run/1.rgb", "/run/1.hires.noise"});
        sent.source    = "/run/source.rgb";
        sent.startStep = 10;
        sent.hires     = hiresOf(true, {832, 1216}, {1280, 1856}, 25, 12);
        const fs::path lines = tmp / "job.txt";
        { std::ofstream f(lines); f << jobLine(1, sent) << "\n"; }
        const std::string code =
            "import sys\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "from engine import messages\n"
            "r = messages.parse_request(open(sys.argv[2], encoding='utf-8').readline())\n"
            "print(type(r).__name__, r.width, r.height, r.steps, len(r.prompt), len(r.images), r.source, r.start_step,\n"
            "      r.hires.mode, r.hires.width, r.hires.height, r.hires.resize_width, r.hires.resize_height,\n"
            "      r.hires.left, r.hires.top, r.hires.steps, r.hires.start_step, r.images[0].hires_noise)\n";
        std::vector<std::string> out;
        CHECK(runToCompletion({kPython, "-c", code, kRoot.string(), lines.string()},
                              [&](const std::string& l) { out.push_back(l); }) == 0);
        CHECK(out == std::vector<std::string>{"Job 832 1216 25 2 1 /run/source.rgb 10 latent 1280 1856 160 234 0 1 25 12 /run/1.hires.noise"});
        if (out.size() != 1) for (const std::string& l : out) std::cerr << "  " << l << "\n";
    }

    // ── An upscale: the app's tiles and blend, as the engine reads them ─────
    {
        upscale::UpscalerInfo info;
        info.id      = "x4";
        info.path    = (tmp / "x4.safetensors").string();
        info.scale   = 4;
        info.tile    = 256;
        info.overlap = 16;
        const UpscaleRequest asked = upscaleOf(info, 600, 200, false);
        const TilePlan&      plan  = asked.plan;
        CHECK(plan == tilePlanOf(info, 600, 200, false));
        CHECK(plan.model == info.path && asked.width == 600 && asked.height == 200 && plan.scale == 4 && !plan.onCpu);
        // A side shorter than a tile is one tile of its length.
        CHECK(plan.tileWidth == 256 && plan.tileHeight == 200);
        CHECK((plan.xs == std::vector<int>{0, 240, 344}) && (plan.ys == std::vector<int>{0}));
        // The blend: the rising side of upscale::blendWeights on a whole
        // tile of the result, and nothing of its 1s.
        const std::vector<float> whole = upscale::blendWeights(1024, 64, true, false);
        CHECK(plan.ramp.size() == 64 && std::equal(plan.ramp.begin(), plan.ramp.end(), whole.begin())
              && plan.ramp.front() == 1.0f / 65.0f && plan.ramp.back() < 1.0f && whole[64] == 1.0f);
        CHECK(upscaleOf(info, 600, 200, true).plan.onCpu);
        // An overlap past half a tile is held to it, as the weights are.
        upscale::UpscalerInfo wide = info;
        wide.tile    = 32;
        wide.overlap = 30;
        CHECK(upscaleOf(wide, 100, 100, false).plan.ramp.size() == 64);
        // No overlap: the tiles meet with no blend.
        upscale::UpscalerInfo sharp = info;
        sharp.overlap = 0;
        CHECK(upscaleOf(sharp, 600, 200, false).plan.ramp.empty());
        if (havePython()) {
            UpscaleRequest sent = asked;
            sent.input  = "/run/image.rgb";
            sent.output = "/run/upscaled.rgb";
            const fs::path lines = tmp / "upscale.txt";
            { std::ofstream f(lines); f << upscaleLine(2, sent) << "\n"; }
            const std::string code =
                "import sys\n"
                "sys.path.insert(0, sys.argv[1])\n"
                "from engine import messages\n"
                "r = messages.parse_request(open(sys.argv[2], encoding='utf-8').readline())\n"
                "p = r.plan\n"
                "print(type(r).__name__, r.width, r.height, p.scale, p.tile_width, p.tile_height, p.xs, p.ys,\n"
                "      len(p.ramp), p.on_cpu, r.input, r.output)\n";
            std::vector<std::string> out;
            CHECK(runToCompletion({kPython, "-c", code, kRoot.string(), lines.string()},
                                  [&](const std::string& l) { out.push_back(l); }) == 0);
            CHECK(out == std::vector<std::string>{
                             "Upscale 600 200 4 256 200 (0, 240, 344) (0,) 64 False /run/image.rgb /run/upscaled.rgb"});
            if (out.size() != 1) for (const std::string& l : out) std::cerr << "  " << l << "\n";
        }
        // The same upscaler in a second pass: its plan over the first pass's
        // image, and its result, 4 times it, brought to the pass (reduced
        // here), covered when the pass is of another shape.
        const JobHires second = hiresOf(info, true, {512, 768}, {768, 1152}, 20, 10);
        CHECK(second.mode == "upscaler" && second.upscaler == tilePlanOf(info, 512, 768, true));
        JobHires bare = second;
        bare.upscaler.reset();
        CHECK(bare == (JobHires{"upscaler", 768, 1152, 768, 1152, 0, 0, 20, 10}));
        const JobHires other = hiresOf(info, false, {768, 512}, {896, 640}, 30, 15);
        CHECK(other.resizeWidth == 960 && other.resizeHeight == 640 && other.left == 32 && other.top == 0);
        CHECK(!hiresOf(false, {512, 768}, {768, 1152}, 20, 10).upscaler);
        if (havePython()) {
            Job sent    = made;
            sent.width  = 512;
            sent.height = 768;
            sent.images.push_back({4, "/run/1.noise", "/run/1.rgb", "/run/1.hires.noise"});
            sent.hires = second;
            const fs::path lines = tmp / "hires_upscaler.txt";
            { std::ofstream f(lines); f << jobLine(3, sent) << "\n"; }
            const std::string code =
                "import sys\n"
                "sys.path.insert(0, sys.argv[1])\n"
                "from engine import messages\n"
                "h = messages.parse_request(open(sys.argv[2], encoding='utf-8').readline()).hires\n"
                "u = h.upscaler\n"
                "print(h.mode, h.resize_width, h.resize_height, u.scale, u.tile_width, u.tile_height, u.xs, u.ys,\n"
                "      len(u.ramp), u.on_cpu)\n";
            std::vector<std::string> out;
            CHECK(runToCompletion({kPython, "-c", code, kRoot.string(), lines.string()},
                                  [&](const std::string& l) { out.push_back(l); }) == 0);
            CHECK(out == std::vector<std::string>{
                             "upscaler 768 1152 4 256 256 (0, 240, 256) (0, 240, 480, 512) 64 True"});
            if (out.size() != 1) for (const std::string& l : out) std::cerr << "  " << l << "\n";
        }
        // A tile done, as the engine says it.
        const auto tile = parse(R"({"type":"tile","id":2,"tile":3,"tiles":9})");
        CHECK(tile && std::holds_alternative<Tile>(tile.value()) && std::get<Tile>(tile.value()).tile == 3
              && std::get<Tile>(tile.value()).tiles == 9 && idOf(tile.value()) == 2);
    }

    // ── The noise of an image: the ONNX path's for the same seed ────────────
    const std::vector<float> noise = noiseOf(42, 512, 768, Sampler::DpmPp2M, 20);
    CHECK(noise.size() == 4u * 96u * 64u);
    sd::NoiseRng rng(42);
    bool same = true;
    for (const float v : noise) same = same && v == rng.normal();
    CHECK(same);
    CHECK(noiseOf(42, 512, 768, Sampler::DpmPp2M, 20) == noise && noiseOf(43, 512, 768, Sampler::DpmPp2M, 20) != noise);
    // A sampler that adds noise at each step but the last: those latents
    // follow, from the same stream, so the start is the same and the whole is
    // what the ONNX loop draws for the seed. The others take the start alone.
    CHECK(noiseLatents(Sampler::DpmPp2M, 20) == 1 && noiseLatents(Sampler::Euler, 20) == 1);
    CHECK(noiseLatents(Sampler::EulerA, 20) == 20 && noiseLatents(Sampler::Lcm, 4) == 4);
    CHECK(noiseLatents(Sampler::Lcm, 1) == 1 && noiseLatents(Sampler::EulerA, 0) == 1);
    CHECK(noiseOf(42, 512, 768, Sampler::Euler, 20) == noise);
    for (const Sampler adds : {Sampler::EulerA, Sampler::Lcm}) {
        const std::vector<float> all = noiseOf(42, 512, 768, adds, 5);
        CHECK(all.size() == 5 * noise.size());
        CHECK(std::equal(noise.begin(), noise.end(), all.begin()));
        sd::NoiseRng stream(42);
        bool         whole = true;
        for (const float v : all) whole = whole && v == stream.normal();
        CHECK(whole);
        CHECK(noiseOf(42, 512, 768, adds, 1) == noise);
    }
    double sum = 0.0, squares = 0.0;
    for (const float v : noise) { sum += v; squares += static_cast<double>(v) * v; }
    const double mean = sum / static_cast<double>(noise.size());
    CHECK(std::abs(mean) < 0.03 && std::abs(squares / static_cast<double>(noise.size()) - 1.0) < 0.05);

    // ── The command the app starts it with ──────────────────────────────────
    const Launch launch = appLaunch("/app/python_env/bin/python", "/app", true);
    const std::vector<std::string> expected = {"/app/python_env/bin/python", "-X", "utf8", "-m", "engine", "--device", "cuda",
                                               channelFlag(), std::string(Subprocess::kChannelArg), "--pins",
                                               (fs::path("/app") / "scripts" / "requirements_import.txt").string(),
                                               "--pins", (fs::path("/app") / "scripts" / "constraints_import.txt").string()};
    CHECK(launch.command == expected);
    CHECK(launch.workDir == fs::path("/app") && !launch.log);
    CHECK(appLaunch("/p", "/app", false).command[6] == "cpu");
}

// A child that is written to and that answers on a pipe of its own.
void testSubprocessTalking() {
    if (!havePython()) return;
    // Each line of its input goes back on its own pipe; "say" lines go to its
    // output, which is another stream. It ends at the end of its input.
    const std::string code =
        "import os, sys\n"
        "out = os.fdopen(int(sys.argv[1]), 'wb', buffering=0)\n"
        "print('started', flush=True)\n"
        "for raw in sys.stdin.buffer:\n"
        "    line = raw.decode('utf-8').rstrip('\\n')\n"
        "    if line.startswith('say '):\n"
        "        print(line[4:], file=sys.stderr, flush=True)\n"
        "    out.write(('got ' + line + '\\n').encode('utf-8'))\n"
        "sys.exit(4)\n";
    {
        Subprocess child;
        CHECK(child.startTalking({kPython, "-c", code, std::string(Subprocess::kChannelArg)}));
        std::string line;
        CHECK(child.readLine(line) && line == "started");
        CHECK(child.writeLine("un été"));
        CHECK(child.readMessageLine(line) && line == "got un été");
        CHECK(child.writeLine("say hello"));
        CHECK(child.readMessageLine(line) && line == "got say hello");
        CHECK(child.readLine(line) && line == "hello");
        // A large line crosses whole.
        const std::string big(200'000, 'x');
        CHECK(child.writeLine(big));
        CHECK(child.readMessageLine(line) && line == "got " + big);
        CHECK(!child.waitFor(50ms));          // still there
        child.closeInput();                   // the end of its input: it leaves by itself
        child.closeInput();
        CHECK(!child.readMessageLine(line));
        CHECK(!child.readLine(line));
        CHECK(child.waitFor(5s) == 4);
        CHECK(!child.writeLine("too late"));
    }
    {
        // A child that died: a write is refused, and the app is not ended by a signal.
        Subprocess child;
        CHECK(child.startTalking({kPython, "-c", "import sys; sys.exit(6)", std::string(Subprocess::kChannelArg)}));
        CHECK(child.waitFor(10s) == 6);
        bool refused = false;
        for (int i = 0; i < 50 && !refused; ++i) refused = !child.writeLine(std::string(100'000, 'x'));
        CHECK(refused);
        std::string line;
        CHECK(!child.readMessageLine(line));
    }
    {
        // A plain start() has no input and no pipe of its own.
        Subprocess child;
        CHECK(child.start({kPython, "-c", "print('x')"}));
        CHECK(!child.writeLine("x"));
        std::string line;
        CHECK(!child.readMessageLine(line));
        CHECK(child.readLine(line) && line == "x");
        CHECK(child.wait() == 0);
    }
    {
        // Killed while it waits for its input: both streams end.
        Subprocess child;
        CHECK(child.startTalking({kPython, "-c", code, std::string(Subprocess::kChannelArg)}));
        std::string line;
        CHECK(child.readLine(line));
        child.terminateAndReap();
        CHECK(!child.readMessageLine(line));
    }
}

namespace {

// A client on the fake engine with one scenario, its log kept.
struct Fake {
    std::mutex               mutex;
    std::vector<std::string> log;
    engine::Client           client;

    static engine::Times shortTimes() {
        engine::Times t;
        t.ready   = 10s;
        t.silence = 600ms;     // the fake's beat is every 50 ms
        t.cancel  = 600ms;
        t.end     = 2s;
        return t;
    }

    explicit Fake(const std::string& scenario, engine::Times times = shortTimes())
        : client(engine::Launch{{kPython, (kRoot / "tests" / "engine" / "fake_engine.py").string(), scenario,
                                 engine::channelFlag(), std::string(Subprocess::kChannelArg)},
                                kRoot,
                                [this](const std::string& line) {
                                    std::lock_guard lock(mutex);
                                    log.push_back(line);
                                }},
                 times) {}

    // How many engines were started: each says one line at its start.
    int starts() {
        std::lock_guard lock(mutex);
        return static_cast<int>(std::count_if(log.begin(), log.end(),
                                              [](const std::string& l) { return l.starts_with("fake engine: "); }));
    }
    bool logged(const std::string& line) {
        std::lock_guard lock(mutex);
        return std::find(log.begin(), log.end(), line) != log.end();
    }
};

std::string textOf(const failure::Result<engine::Done>& r) { return r ? std::string() : r.failure().userText; }

} // namespace

void testEngineClient(const fs::path& tmp) {
    if (!havePython()) return;
    using engine::State;

    // ── A start, requests, the end ───────────────────────────────────────────
    {
        Fake fake("normal");
        CHECK(fake.client.state() == State::Stopped);
        CHECK(fake.client.release());                       // nothing runs: nothing is started for it
        CHECK(fake.client.state() == State::Stopped && fake.starts() == 0);

        const auto ready = fake.client.start();
        CHECK(ready && ready.value().protocol == engine::kProtocolVersion
              && ready.value().versions.at("torch") == "2.15.0+fake" && ready.value().deviceKind == "cpu");
        CHECK(fake.client.state() == State::Ready);
        CHECK(fake.client.start());                         // already there
        CHECK(fake.starts() == 1);

        std::vector<std::string> seen;
        engine::Events events;
        events.stage   = [&](const engine::Stage& s) { seen.push_back("stage " + s.stage); };
        events.step    = [&](const engine::Step& s) {
            seen.push_back("step " + std::to_string(s.image) + " " + std::to_string(s.step) + "/" + std::to_string(s.steps));
        };
        events.image   = [&](const engine::ImageWritten& i) { seen.push_back("image " + std::to_string(i.image) + " " + i.path); };
        events.skipped = [&](const engine::Skipped& s) { seen.push_back("skipped " + std::to_string(s.image) + " " + s.part); };

        const auto loaded = fake.client.load("/models/été", events);
        CHECK(loaded && !loaded.value().stopped);
        CHECK(seen == std::vector<std::string>{"stage loading_model"});

        seen.clear();
        const auto made = fake.client.run(job(2, {5, -1, 6}), events);
        CHECK(made && !made.value().stopped && made.value().images == 2 && made.value().skipped == 1);
        CHECK(seen == std::vector<std::string>({"stage encoding_text",
                                                "stage denoising", "step 1 1/2", "step 1 2/2", "stage decoding_image",
                                                "image 1 /run/5.rgb",
                                                "stage denoising", "step 2 1/2", "step 2 2/2", "skipped 2 unet",
                                                "stage denoising", "step 3 1/2", "step 3 2/2", "stage decoding_image",
                                                "image 3 /run/6.rgb"}));
        CHECK(fake.client.state() == State::Ready);
        CHECK(fake.client.run(job()));                      // without anyone listening

        const auto released = fake.client.release();
        CHECK(released && released.value().reservedMb == 12 && released.value().totalMb == 12282);

        fake.client.stop();
        CHECK(fake.client.state() == State::Stopped);
        // Its output is the log, accents kept, and never a message.
        CHECK(fake.logged("fake engine: prêt, scénario normal"));
        CHECK(fake.logged("a line on stdout"));
        // The next request starts a new one.
        CHECK(fake.client.run(job()));
        CHECK(fake.starts() == 2);
    }

    // ── A request that cannot be written leaves everything as it was ─────────
    {
        Fake fake("normal");
        CHECK(fake.client.start());
        const auto refused = fake.client.load("/m/\xff\xfe");
        CHECK(!refused && refused.failure().userText.find("not UTF-8") != std::string::npos);
        CHECK(fake.client.state() == State::Ready);
        CHECK(fake.client.run(job()));
        CHECK(fake.starts() == 1);
    }

    // ── The engine's own failures, in the app's terms ───────────────────────
    for (const auto& [kind, expected] : std::vector<std::pair<std::string, failure::Kind>>{
             {"out_of_memory", failure::Kind::CardFull}, {"bad_input", failure::Kind::Input},
             {"model_load", failure::Kind::Input}, {"internal", failure::Kind::Other}}) {
        Fake fake("fail:" + kind);
        const auto failed = fake.client.run(job());
        CHECK(!failed && failed.failure().kind == expected && failed.failure().userText == "The engine's own sentence.");
        // It answered: it is well, and is not started again.
        CHECK(fake.client.state() == State::Ready);
        CHECK(!fake.client.run(job()));
        CHECK(fake.starts() == 1);
    }

    // ── Lines that are no message, and a message about another request ──────
    {
        Fake fake("garbage");
        int steps = 0;
        engine::Events events;
        events.step = [&](const engine::Step&) { ++steps; };
        const auto made = fake.client.run(job(3), events);
        CHECK(made && made.value().images == 1);
        CHECK(steps == 3);
    }

    // ── A cancel ─────────────────────────────────────────────────────────────
    {
        Fake fake("normal");
        std::stop_source stop;
        int steps = 0;
        engine::Events events;
        events.step = [&](const engine::Step& s) {
            ++steps;
            if (s.step == 2) stop.request_stop();
        };
        const auto started = Clock::now();
        const auto stopped = fake.client.run(job(1000), events, stop.get_token());
        CHECK(stopped && stopped.value().stopped && stopped.value().images == 0);
        CHECK(steps < 100);
        CHECK(Clock::now() - started < 5s);
        CHECK(fake.client.state() == State::Ready);

        // Asked from another thread, while the request waits.
        std::stop_source later;
        std::thread asks([&] {
            std::this_thread::sleep_for(150ms);
            later.request_stop();
        });
        const auto again = fake.client.run(job(1000), {}, later.get_token());
        asks.join();
        CHECK(again && again.value().stopped);

        // Asked before the request: it is stopped before its first step.
        steps = 0;
        events.step = [&](const engine::Step&) { ++steps; };
        const auto never = fake.client.run(job(1000), events, stop.get_token());
        CHECK(never && never.value().stopped && steps == 0);
        // The same engine all along, still usable.
        CHECK(fake.client.run(job()));
        CHECK(fake.starts() == 1);
    }

    // ── A cancel the engine does not answer ─────────────────────────────────
    {
        Fake fake("deaf");
        std::stop_source stop;
        engine::Events events;
        events.step = [&](const engine::Step&) { stop.request_stop(); };
        const auto started = Clock::now();
        const auto stopped = fake.client.run(job(1000), events, stop.get_token());
        const auto took    = Clock::now() - started;
        // Ended as a stopped request, not as a failure, once its time is over.
        CHECK(stopped && stopped.value().stopped);
        CHECK(took >= 500ms && took < 5s);
        CHECK(fake.client.state() == State::Stopped);
        // The engine was ended; the next request has a new one.
        const auto ready = fake.client.start();
        CHECK(ready && fake.starts() == 2);
    }

    // ── A crash during a request ─────────────────────────────────────────────
    {
        Fake fake("crash_on_job");
        const auto crashed = fake.client.run(job());
        CHECK(!crashed && textOf(crashed).find("stopped unexpectedly") != std::string::npos);
        CHECK(!crashed && crashed.failure().detail == "exit code 7");
        CHECK(fake.client.state() == State::Stopped);
    }
    {
        // Started again by the next request, which is answered: the count of
        // crashes starts over.
        Fake fake("crash_once:" + (tmp / "crashed").string());
        CHECK(!fake.client.run(job()));
        const auto made = fake.client.run(job());
        CHECK(made && made.value().images == 1);
        CHECK(fake.starts() == 2 && fake.client.state() == State::Ready);
    }

    // ── A hang ───────────────────────────────────────────────────────────────
    {
        Fake fake("hang_on_job");
        const auto started = Clock::now();
        const auto hung    = fake.client.run(job());
        const auto took    = Clock::now() - started;
        CHECK(!hung && textOf(hung).find("stopped answering") != std::string::npos);
        CHECK(took >= 500ms && took < 5s);
        CHECK(fake.client.state() == State::Stopped);
    }

    // ── Three in a row ───────────────────────────────────────────────────────
    {
        Fake fake("crash_on_job");
        CHECK(!fake.client.run(job()));
        CHECK(!fake.client.run(job()));
        CHECK(fake.client.state() == State::Stopped && fake.client.whyUnusable().empty());
        const auto third = fake.client.run(job());
        CHECK(!third && textOf(third).find("3 times in a row") != std::string::npos);
        CHECK(fake.client.state() == State::Unusable);
        CHECK(fake.client.whyUnusable() == textOf(third));
        // Not started again: answered at once with the same words.
        const auto started = Clock::now();
        const auto fourth  = fake.client.run(job());
        CHECK(!fourth && textOf(fourth) == textOf(third));
        CHECK(Clock::now() - started < 200ms && fake.starts() == 3);
        CHECK(!fake.client.start());
        // Until the app says the cause was dealt with.
        fake.client.reset();
        CHECK(fake.client.state() == State::Stopped && fake.client.whyUnusable().empty());
        CHECK(!fake.client.run(job()));
        CHECK(fake.starts() == 4 && fake.client.state() == State::Stopped);
    }

    // ── Starts that fail ─────────────────────────────────────────────────────
    {
        // Another version of the protocol: nothing a new start would change.
        Fake fake("version");
        const auto refused = fake.client.start();
        CHECK(!refused && refused.failure().userText.find("another version") != std::string::npos);
        CHECK(refused.failure().userText.find("99") != std::string::npos);
        CHECK(fake.client.state() == State::Unusable);
        CHECK(!fake.client.run(job()) && fake.starts() == 1);
        fake.client.reset();
        CHECK(!fake.client.start() && fake.starts() == 2);
    }
    {
        // Its packages are not the app's: the engine's sentence, and no new start.
        Fake fake("fatal");
        const auto refused = fake.client.run(job());
        CHECK(!refused && textOf(refused) == "The Python packages are not the app's: torch is 1.0.");
        CHECK(fake.client.state() == State::Unusable && fake.client.whyUnusable() == textOf(refused));
        CHECK(!fake.client.run(job()) && fake.starts() == 1);
    }
    {
        // An error of its own at the start: a crash, started again next time.
        Fake fake("fatal_internal");
        const auto refused = fake.client.start();
        CHECK(!refused && refused.failure().userText.find("ImportError: no torch") != std::string::npos);
        CHECK(fake.client.state() == State::Stopped);
    }
    {
        Fake fake("exits");
        const auto refused = fake.client.start();
        CHECK(!refused && refused.failure().userText.find("ended while it was starting") != std::string::npos);
        CHECK(refused.failure().detail == "exit code 9");
        CHECK(fake.client.state() == State::Stopped);
    }
    {
        Fake fake("not_ready");
        const auto refused = fake.client.start();
        CHECK(!refused && refused.failure().userText.find("did not start as expected") != std::string::npos);
    }
    {
        engine::Times times = Fake::shortTimes();
        times.ready = 400ms;
        Fake fake("silent", times);
        const auto started = Clock::now();
        const auto refused = fake.client.start();
        CHECK(!refused && refused.failure().userText.find("did not start within") != std::string::npos);
        CHECK(Clock::now() - started < 5s);
        CHECK(fake.client.state() == State::Stopped);
    }
    {
        // A command that is not there.
        engine::Client client(engine::Launch{{(tmp / "no_python").string(), "-m", "engine"}, tmp, [](const std::string&) {}},
                              Fake::shortTimes());
        const auto refused = client.start();
        CHECK(!refused);
        CHECK(client.state() == State::Stopped);
    }

    // ── A start that is stopped ──────────────────────────────────────────────
    {
        // Given up at once, the process ended, and no crash counted: stopped
        // as many times as a row of crashes, it can still be started.
        Fake fake("silent");
        for (int i = 0; i < engine::kCrashesInARow; ++i) {
            std::stop_source stop;
            std::jthread     asks([&stop] {
                std::this_thread::sleep_for(150ms);
                stop.request_stop();
            });
            const auto started = Clock::now();
            const auto refused = fake.client.start(stop.get_token());
            CHECK(!refused && refused.failure().userText.find("was stopped") != std::string::npos);
            CHECK(Clock::now() - started < 3s);
            CHECK(fake.client.state() == State::Stopped);
        }
        CHECK(fake.client.whyUnusable().empty());
        CHECK(fake.starts() == engine::kCrashesInARow);
    }
    {
        // A request stopped while its engine starts: stopped, not failed.
        Fake fake("silent");
        std::stop_source stop;
        std::jthread     asks([&stop] {
            std::this_thread::sleep_for(150ms);
            stop.request_stop();
        });
        const auto started = Clock::now();
        const auto stopped = fake.client.run(job(), {}, stop.get_token());
        CHECK(stopped && stopped.value().stopped);
        CHECK(Clock::now() - started < 3s);
        CHECK(fake.client.state() == State::Stopped);
    }

    // ── The states, told ─────────────────────────────────────────────────────
    {
        Fake fake("normal");
        std::mutex         mutex;
        std::vector<State> told;
        fake.client.onState([&](State state) {
            std::lock_guard lock(mutex);
            told.push_back(state);
        });
        CHECK(fake.client.start());
        CHECK(fake.client.run(job()));
        fake.client.stop();
        // Nobody is told once the function is taken back.
        fake.client.onState({});
        CHECK(fake.client.start());
        std::lock_guard lock(mutex);
        CHECK(told == std::vector<State>({State::Starting, State::Ready, State::Busy, State::Ready, State::Stopped}));
    }
    {
        // Not started again: told with its reason readable, and reset() is told too.
        Fake fake("version");
        std::mutex               mutex;
        std::vector<std::string> told;
        fake.client.onState([&](State state) {
            std::lock_guard lock(mutex);
            told.push_back(state == State::Unusable ? fake.client.whyUnusable() : std::string("-"));
        });
        CHECK(!fake.client.start());
        fake.client.reset();
        fake.client.onState({});
        std::lock_guard lock(mutex);
        CHECK(told.size() == 3);
        CHECK(told.size() == 3 && told[0] == "-" && told[1].find("another version") != std::string::npos && told[2] == "-");
    }

    // ── The words of each state ──────────────────────────────────────────────
    {
        using engine::statusOf;
        CHECK(statusOf(State::Stopped, "") == engine::Status{});
        CHECK(statusOf(State::Ready, "") == engine::Status{});
        CHECK(statusOf(State::Busy, "") == engine::Status{});
        const engine::Status starting = statusOf(State::Starting, "");
        CHECK(starting.title == "Image engine" && starting.note == "Starting" && starting.failureTitle.empty());
        const engine::Status unusable = statusOf(State::Unusable, "Its packages are not the pinned ones.");
        CHECK(unusable.title.empty() && unusable.failureTitle == "The image engine cannot be used");
        CHECK(unusable.failureText == "Its packages are not the pinned ones." && unusable.retryText == "Try again");
        // Never a notice without words.
        CHECK(!statusOf(State::Unusable, "").failureText.empty());
        CHECK(std::string(engine::kRetryCommand) == "engine.retry");
    }

    // ── The client gone with its engine at work ──────────────────────────────
    {
        const auto started = Clock::now();
        {
            Fake fake("normal");
            CHECK(fake.client.start());
        }
        CHECK(Clock::now() - started < 5s);
    }
}
