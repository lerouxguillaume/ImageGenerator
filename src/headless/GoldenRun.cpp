#include "GoldenRun.hpp"
#include "../config/AppConfig.hpp"
#include "../gpu/GpuMemoryMonitor.hpp"
#include "../sd/ControlImage.hpp"
#include "../sd/SdPipeline.hpp"
#include "../sd/Upscaler.hpp"
#include "../upscale/UpscalePlan.hpp"
#include "../managers/Logger.hpp"
#include "../prompt/PromptParser.hpp"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>

namespace headless {
namespace {

// Return the value following `key` in argv, or `def` if the flag is absent.
//
// Throws when the flag is there without a value: last argument, or followed by
// another "--flag". A shell that drops an empty argument turns `--neg "" --seed 5`
// into `--neg --seed 5`; that used to run with "--seed" as the negative prompt
// and a random seed.
const char* argValue(int argc, char** argv, std::string_view key, const char* def = nullptr) {
    for (int i = 1; i < argc; ++i) {
        if (key != argv[i]) continue;
        if (i + 1 >= argc || std::string_view(argv[i + 1]).starts_with("--"))
            throw std::invalid_argument("missing value for " + std::string(key)
                                        + " (leave the flag out for an empty value)");
        return argv[i + 1];
    }
    return def;
}

bool hasFlag(int argc, char** argv, std::string_view key) {
    for (int i = 1; i < argc; ++i)
        if (key == argv[i]) return true;
    return false;
}

// Run one synchronous generation. When `cancelAt` is set, a watcher thread
// requests cancellation once the pipeline's cumulative step counter reaches it —
// exercising the exact SetTerminate() cancel path the GUI uses. Returns false on
// a genuine error (cancellation is NOT an error: the pipeline swallows it).
bool runOne(const std::string& prompt, const std::string& neg, const std::string& out,
            const GenerationParams& params, const std::string& model,
            std::optional<int> cancelAt) {
    std::atomic<int> progressStep{0};
    std::stop_source src;
    std::jthread watcher;
    if (cancelAt) {
        watcher = std::jthread([&progressStep, &src, n = *cancelAt](std::stop_token wt) {
            while (!wt.stop_requested()) {
                if (progressStep.load() >= n) { src.request_stop(); return; }
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
        });
    }

    bool ok = true;
    try {
        sd::runPipeline(prompt, neg, out, params, model,
                        &progressStep, nullptr, src.get_token(), nullptr);
    } catch (const std::exception& e) {
        Logger::error(std::string("headless-generate failed: ") + e.what());
        std::cerr << "headless-generate failed: " << e.what() << "\n";
        ok = false;
    }
    if (watcher.joinable()) { watcher.request_stop(); watcher.join(); }
    return ok;
}

// --headless-upscale --in FILE --out FILE [--upscaler-dir DIR] [--upscaler ID]
// [--scale N]: one image through an upscaler, to check the upscaler without the
// window. --scale under the model's own (2 with a x4 model) shrinks the result.
int runUpscale(int argc, char** argv) {
    const char* in  = argValue(argc, argv, "--in", "");
    const char* out = argValue(argc, argv, "--out", "");
    const char* dir = argValue(argc, argv, "--upscaler-dir", "upscalers");
    const char* id  = argValue(argc, argv, "--upscaler", "");
    if (!*in || !*out) throw std::invalid_argument("--headless-upscale needs --in and --out");

    // Without --upscaler: the app's default one, as a click on Upscale uses.
    const auto list = upscale::scan(dir);
    const upscale::UpscalerInfo* chosen = upscale::select(list, *id ? id : AppConfig{}.upscalerId);
    if (!chosen) throw std::invalid_argument(std::string("no upscaler (.onnx) in ") + dir);
    if (*id && chosen->id != id) throw std::invalid_argument(std::string("no upscaler with id ") + id);
    int scale = chosen->scale;
    if (auto v = argValue(argc, argv, "--scale")) scale = std::atoi(v);
    if (scale < 1 || scale > chosen->scale)
        throw std::invalid_argument("--scale must be between 1 and the upscaler's own scale");

    try {
        sd::upscaleFile(in, out, *chosen, scale);
    } catch (const std::exception& e) {
        Logger::error(std::string("headless-upscale failed: ") + e.what());
        std::cerr << "headless-upscale failed: " << e.what() << "\n";
        return 1;
    }
    std::cout << "headless-upscale OK: " << out << "\n";
    return 0;
}

// --headless-canny --in FILE --out FILE [--width W --height H] [--low N --high N]:
// the edges of a photo as a canny ControlNet reads them, to look at them
// without a generation. Without a size: the photo's own.
int runCanny(int argc, char** argv) {
    const char* in  = argValue(argc, argv, "--in", "");
    const char* out = argValue(argc, argv, "--out", "");
    if (!*in || !*out) throw std::invalid_argument("--headless-canny needs --in and --out");
    const cv::Mat photo = cv::imread(in, cv::IMREAD_COLOR);
    if (photo.empty()) throw std::invalid_argument(std::string("could not read ") + in);
    int w = photo.cols, h = photo.rows, low = sd::kCannyLow, high = sd::kCannyHigh;
    if (auto v = argValue(argc, argv, "--width"))  w    = std::atoi(v);
    if (auto v = argValue(argc, argv, "--height")) h    = std::atoi(v);
    if (auto v = argValue(argc, argv, "--low"))    low  = std::atoi(v);
    if (auto v = argValue(argc, argv, "--high"))   high = std::atoi(v);
    if (!cv::imwrite(out, sd::cannyEdges(photo, w, h, low, high)))
        throw std::invalid_argument(std::string("could not write ") + out);
    std::cout << "headless-canny OK: " << out << "\n";
    return 0;
}

} // namespace

std::optional<int> maybeRunHeadless(int argc, char** argv) try {
    if (hasFlag(argc, argv, "--headless-upscale"))
        return runUpscale(argc, argv);
    if (hasFlag(argc, argv, "--headless-canny"))
        return runCanny(argc, argv);
    // --headless-gpu-info: what the app detects of the graphics card's memory.
    if (hasFlag(argc, argv, "--headless-gpu-info")) {
        const gpu::GpuMemory m = gpu::readGpuMemory();
        std::cout << "GPU memory: " << gpu::describe(m) << "\n";
        if (m.detected)
            std::cout << "total=" << m.totalMb << " MiB  used=" << m.usedMb << " MiB  free="
                      << m.freeMb() << " MiB  meter=\"" << gpu::meterText(m) << "\"\n";
        return m.detected ? 0 : 1;
    }
    if (!hasFlag(argc, argv, "--headless-generate"))
        return std::nullopt;

    const char* model  = argValue(argc, argv, "--model", "models");
    const char* prompt = argValue(argc, argv, "--prompt", "");
    const char* neg    = argValue(argc, argv, "--neg", "");
    const char* out    = argValue(argc, argv, "--out", "assets/generated/golden.png");

    // seed must be explicit for a golden run — the default -1 would be random.
    GenerationParams p;
    if (auto v = argValue(argc, argv, "--seed"))        p.seed          = std::strtoll(v, nullptr, 10);
    if (auto v = argValue(argc, argv, "--steps"))       p.numSteps      = std::atoi(v);
    if (auto v = argValue(argc, argv, "--images"))      p.numImages     = std::atoi(v);
    if (auto v = argValue(argc, argv, "--guidance"))    p.guidanceScale = std::strtof(v, nullptr);
    if (auto v = argValue(argc, argv, "--cfg-rescale")) p.cfgRescale    = std::strtof(v, nullptr);
    if (auto v = argValue(argc, argv, "--width"))       p.width         = std::atoi(v);
    if (auto v = argValue(argc, argv, "--height"))      p.height        = std::atoi(v);
    if (auto v = argValue(argc, argv, "--init"))        p.initImagePath = v;
    if (auto v = argValue(argc, argv, "--strength"))    p.strength      = std::strtof(v, nullptr);
    // Inpainting: a grey image, white = regenerate. Needs --init.
    if (auto v = argValue(argc, argv, "--mask"))        p.maskPath      = v;

    // One LoRA, applied as given: the headless path does not consult the model's
    // lora_compatible capability the way the GUI does.
    if (auto v = argValue(argc, argv, "--lora")) {
        LoraEntry lora;
        lora.path = v;
        if (auto s = argValue(argc, argv, "--lora-scale")) lora.scale = std::strtof(s, nullptr);
        p.loras.push_back(std::move(lora));
    }

    // Hires-fix flags (SD1.5 + dynamic-spatial SDXL; no-ops on non-hires-capable models).
    // ControlNet: an exported ControlNet folder and its control image (for
    // canny, the edges: white on black). --control-canny: the image is a
    // photo, its edges are detected first.
    if (hasFlag(argc, argv, "--control-canny"))              p.control.preprocess = ControlPreprocess::Canny;
    if (auto v = argValue(argc, argv, "--control-canny-low"))  p.control.cannyLow  = std::atoi(v);
    if (auto v = argValue(argc, argv, "--control-canny-high")) p.control.cannyHigh = std::atoi(v);
    if (auto v = argValue(argc, argv, "--controlnet"))       p.control.modelDir  = v;
    if (auto v = argValue(argc, argv, "--control-image"))    p.control.imagePath = v;
    if (auto v = argValue(argc, argv, "--control-strength")) p.control.strength  = std::strtof(v, nullptr);
    if (hasFlag(argc, argv, "--hires"))                    p.hires.enabled  = true;
    if (auto v = argValue(argc, argv, "--hires-scale"))    p.hires.scale    = std::strtof(v, nullptr);
    if (auto v = argValue(argc, argv, "--hires-strength")) p.hires.strength = std::strtof(v, nullptr);
    if (auto v = argValue(argc, argv, "--hires-steps"))    p.hires.steps    = std::atoi(v);
    if (auto v = argValue(argc, argv, "--hires-mode"))     // "pixel" (default) | "latent" | "upscaler"
        p.hires.mode = std::string_view(v) == "latent"   ? UpscaleMode::Latent
                     : std::string_view(v) == "upscaler" ? UpscaleMode::Upscaler
                                                         : UpscaleMode::Pixel;
    // Upscaler mode: --hires-upscaler ID (default: the app's default upscaler),
    // --hires-upscaler-cpu to run it on the CPU.
    if (p.hires.mode == UpscaleMode::Upscaler) {
        const char* id = argValue(argc, argv, "--hires-upscaler", "");
        const auto list = upscale::scan(argValue(argc, argv, "--upscaler-dir", "upscalers"));
        const upscale::UpscalerInfo* chosen = upscale::select(list, *id ? id : AppConfig{}.upscalerId);
        if (!chosen || (*id && chosen->id != id))
            throw std::invalid_argument("--hires-mode upscaler: no such upscaler");
        p.hires.upscaler      = *chosen;
        p.hires.upscalerOnCpu = hasFlag(argc, argv, "--hires-upscaler-cpu");
    }

    // The PNG carries its generation data, as an image made in the app does
    // (gallery/ImageMetadata.hpp); the model's folder name stands in for its id
    // and display name. --no-generation-data leaves it out: the golden harness
    // passes it, its files are compared byte for byte with goldens that have
    // none. (--generation-data, the former opt-in, is still accepted.)
    if (!hasFlag(argc, argv, "--no-generation-data")) {
        const std::string folder = std::filesystem::path(model).filename().string();
        p.source = gallery::GenerationSource{PromptParser::parse(prompt, neg), folder, folder};
    }

    // Cancel-restore harness hook: cancel after N cumulative denoise steps.
    std::optional<int> cancelAfter;
    if (auto v = argValue(argc, argv, "--cancel-after-steps")) cancelAfter = std::atoi(v);

    Logger::info("=== headless-generate ===");
    Logger::info(std::string("model=") + model + "  out=" + out
                 + "  seed=" + std::to_string(p.seed)
                 + "  steps=" + std::to_string(p.numSteps)
                 + "  images=" + std::to_string(p.numImages)
                 + "  guidance=" + std::to_string(p.guidanceScale)
                 + (p.hires.enabled
                        ? ("  hires=on scale=" + std::to_string(p.hires.scale)
                           + " strength=" + std::to_string(p.hires.strength))
                        : std::string())
                 + (p.loras.empty()
                        ? std::string()
                        : ("  lora=" + p.loras.front().path
                           + " scale=" + std::to_string(p.loras.front().scale)))
                 + (cancelAfter ? ("  cancel-after-steps=" + std::to_string(*cancelAfter)) : std::string())
                 + (p.initImagePath.empty()
                        ? std::string()
                        : ("  init=" + p.initImagePath + "  strength=" + std::to_string(p.strength))));

    // Cancel-restore mode: run a first generation that self-cancels mid-pass
    // (pick N inside the hires pass), then — in the SAME process, sharing the
    // static ModelManager cache — a clean native generation to --out. If
    // ScopedLatentResolution failed to restore ctx dims on the cancel path, the
    // second (native) output would be wrong; comparing it to an existing native
    // golden proves the restore.
    if (cancelAfter) {
        const std::string cancelledOut = std::string(out) + ".cancelled.png";
        Logger::info("cancel-restore: pass 1 self-cancels after "
                     + std::to_string(*cancelAfter) + " steps → " + cancelledOut);
        runOne(prompt, neg, cancelledOut, p, model, cancelAfter);   // may abort mid-hires

        GenerationParams nativeParams = p;
        nativeParams.hires.enabled = false;   // pass 2: native, no hires
        Logger::info("cancel-restore: pass 2 native generation → " + std::string(out));
        if (!runOne(prompt, neg, out, nativeParams, model, std::nullopt))
            return 1;
        std::cout << "headless-generate OK (cancel-restore): " << out << "\n";
        return 0;
    }

    if (!runOne(prompt, neg, out, p, model, std::nullopt))
        return 1;
    std::cout << "headless-generate OK: " << out << "\n";

    // --then-upscale ID: upscale the image just made, in the same process, so
    // with the SD model still loaded, as the Upscale button does in the window.
    // Written next to --out as "<out>.upscaled.png".
    if (auto id = argValue(argc, argv, "--then-upscale")) {
        const auto list = upscale::scan(argValue(argc, argv, "--upscaler-dir", "upscalers"));
        const upscale::UpscalerInfo* chosen = upscale::select(list, id);
        if (!chosen || chosen->id != id)
            throw std::invalid_argument(std::string("no upscaler with id ") + id);
        const std::string upOut = std::string(out) + ".upscaled.png";
        try {
            sd::upscaleFile(out, upOut, *chosen, chosen->scale);
        } catch (const std::exception& e) {
            Logger::error(std::string("then-upscale failed: ") + e.what());
            std::cerr << "then-upscale failed: " << e.what() << "\n";
            return 1;
        }
        std::cout << "then-upscale OK: " << upOut << "\n";
    }
    return 0;
} catch (const std::invalid_argument& e) {
    // A bad command line (see argValue): nothing was loaded or generated.
    Logger::error(std::string("headless run, bad command line: ") + e.what());
    std::cerr << "headless run, bad command line: " << e.what() << "\n";
    return 1;
}

} // namespace headless
