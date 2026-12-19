#include "EngineJob.hpp"

#include "../platform/ExecutablePath.hpp"
#include "../platform/Subprocess.hpp"
#include "../sampling/SdSampler.hpp"
#include "../sd/core/SdNoise.hpp"

#include <algorithm>

namespace engine {

namespace {

std::string notYet(const std::string& what) {
    return what + " not built yet for a model of this version's import: the new image engine makes an image "
                  "from a prompt and LoRAs only, for now.";
}

} // namespace

std::string whyNotYet(const GenerationParams& params) {
    if (params.extend.any()) return notYet("Extending an image is");
    if (!params.maskPath.empty() || !params.maskGrey.empty()) return notYet("Redrawing a part of an image is");
    if (!params.initImagePath.empty()) return notYet("An Edit of an image is");
    if (params.hires.enabled) return notYet("The hires pass (\"Sharpen during the run\") is");
    if (params.control.enabled()) return notYet("A ControlNet is");
    if (!params.regions.empty()) return notYet("Regions are");
    if (!params.debug.latentPath.empty() || !params.debug.condPath.empty())
        return notYet("A debug dump of the latent or of the text is");
    return {};
}

Chunk chunkOf(const prompt_chunks::Chunk& chunk, bool secondEncoder) {
    Chunk out;
    out.ids     = chunk.ids;
    out.weights = chunk.weights;
    if (secondEncoder) {
        constexpr std::int64_t kEndOfText = 49407;
        constexpr std::int64_t kPadG      = 0;
        out.ids2 = chunk.ids;
        const auto end = std::find(out.ids2.begin(), out.ids2.end(), kEndOfText);
        if (end != out.ids2.end()) std::fill(end + 1, out.ids2.end(), kPadG);
    }
    return out;
}

Job jobOf(const std::string& modelDir, const GenerationParams& params, int width, int height, int steps,
          const prompt_chunks::Plan& prompt, const prompt_chunks::Plan& negative, bool secondEncoder) {
    Job job;
    job.modelDir         = modelDir;
    job.width            = width;
    job.height           = height;
    job.steps            = steps;
    job.sampler          = sd::samplerId(params.sampler);
    job.schedule         = sd::scheduleId(params.schedule);
    job.guidance         = params.guidanceScale;
    // 0 means "the same as the guidance" in the settings: resolved here.
    job.negativeGuidance = params.negativeGuidanceScale > 0.0f ? params.negativeGuidanceScale : params.guidanceScale;
    job.cfgRescale       = params.cfgRescale;
    job.cropTop          = params.cropTop;
    job.cropLeft         = params.cropLeft;
    for (const prompt_chunks::Chunk& c : prompt.chunks) job.prompt.push_back(chunkOf(c, secondEncoder));
    for (const prompt_chunks::Chunk& c : negative.chunks) job.negative.push_back(chunkOf(c, secondEncoder));
    for (const LoraEntry& lora : params.loras) job.loras.push_back({platform::appPath(lora.path), lora.scale});
    return job;
}

int noiseLatents(Sampler sampler, int steps) {
    const bool adds = sampler == Sampler::EulerA || sampler == Sampler::Lcm;
    return 1 + (adds ? std::max(steps, 1) - 1 : 0);
}

std::vector<float> noiseOf(std::int64_t seed, int width, int height, Sampler sampler, int steps) {
    sd::NoiseRng       rng(static_cast<std::uint64_t>(seed));
    std::vector<float> noise(static_cast<std::size_t>(noiseLatents(sampler, steps)) * 4
                             * static_cast<std::size_t>(height / 8) * static_cast<std::size_t>(width / 8));
    for (float& v : noise) v = rng.normal();
    return noise;
}

Launch appLaunch(const std::filesystem::path& python, const std::filesystem::path& appDir, bool card) {
    const std::filesystem::path scripts = appDir / "scripts";
    Launch launch;
    // -X utf8: its log lines and the paths it prints are UTF-8 whatever the
    // system's code page is.
    launch.command = {python.string(), "-X", "utf8", "-m", "engine",
                      "--device", card ? "cuda" : "cpu",
                      channelFlag(), std::string(Subprocess::kChannelArg),
                      "--pins", (scripts / "requirements_import.txt").string(),
                      "--pins", (scripts / "constraints_import.txt").string()};
    launch.workDir = appDir;
    return launch;
}

} // namespace engine
