// The model cache (sd::ModelManager) and the loader behind it, on the toy model.
#include "RuntimeTests.hpp"

#include "sd/core/SdModelConfig.hpp"
#include "sd/ort/LoadStopped.hpp"
#include "sd/ort/ModelManager.hpp"

#include <stop_token>
#include <string>

void testModelCache(const Given& in) {
    const std::string     toy = in.toy.string();
    const sd::ModelConfig cfg = sd::loadModelConfig(toy).orThrow();
    CHECK(cfg.type == ModelType::SD15 && cfg.vaeEncoderAvailable && cfg.loraCompatible);

    sd::ModelManager cache;
    CHECK(cache.empty());

    // A miss loads the model, and what the loader reads from its sessions is there.
    sd::GenerationContext& first = cache.get(cfg, toy, {});
    CHECK(!cache.empty());
    CHECK(first.model_type == ModelType::SD15);
    CHECK(first.unet.inputs.fp32(first.unet.latent) && first.vaeDecoder.inputs.fp32(first.vaeDecoder.input));
    CHECK(first.hasVaeEncoder() && !first.cpuFallbackAvailable);
    CHECK(first.vaeEncoder->inputs.fp32(first.vaeEncoder->input));
    CHECK(first.vaeEncoder->input == "sample" && first.vaeEncoder->output == "latent_parameters");
    CHECK(first.textEncoder.input == "input_ids" && first.textEncoder.output == "last_hidden_state" && !first.textEncoder.hasAttnMask);
    CHECK(first.unet.latent == "sample" && first.unet.timestep == "timestep"
          && first.unet.text == "encoder_hidden_states" && first.unet.output == "out_sample");
    CHECK(first.vaeDecoder.input == "latent_sample" && first.vaeDecoder.output == "sample");
    // The UNet's text input is declared 77 long in the file: the loader frees
    // it in memory (OnnxTextLength.hpp), as it does for a real export.
    CHECK(first.unetTextLengthFree);
    // A toy UNet has no place for a ControlNet's corrections.
    CHECK(first.unetControlResiduals == 0);

    // A mark on the resident model (a flag it keeps for its life): a hit gives
    // the model that has it, a load a model that has not.
    first.gpuUnetFailed = true;
    CHECK(cache.get(cfg, toy, {}).gpuUnetFailed);                    // a hit
    CHECK(cache.get(cfg, toy + "/.", {}).gpuUnetFailed);             // the same folder, written another way
    CHECK(cache.get(cfg, (in.toy / ".." / in.toy.filename()).string(), {}).gpuUnetFailed);

    // Another folder is another model: it takes the place of the first, which
    // is loaded again when it is asked for again (one model resident).
    const std::string other = copyOfToy(in, in.tmp / "other").string();
    sd::GenerationContext& second = cache.get(cfg, other, {});
    CHECK(!second.gpuUnetFailed && !cache.empty());
    second.gpuUnetFailed = true;
    CHECK(!cache.get(cfg, toy, {}).gpuUnetFailed);
    CHECK(!cache.get(cfg, other, {}).gpuUnetFailed);

    // clear() frees it; the next get() loads.
    cache.get(cfg, other, {}).gpuUnetFailed = true;
    cache.clear();
    CHECK(cache.empty());
    CHECK(!cache.get(cfg, other, {}).gpuUnetFailed);

    // A load stopped: LoadStopped, and nothing is resident, the model of
    // before included (it is evicted before the load).
    {
        std::stop_source stop;
        stop.request_stop();
        bool stopped = false;
        try {
            cache.get(cfg, toy, {}, stop.get_token());
        } catch (const sd::LoadStopped&) {
            stopped = true;
        }
        CHECK(stopped && cache.empty());
        // The same stop asked of the resident model changes nothing: a hit loads nothing.
        cache.get(cfg, toy, {});
        cache.get(cfg, toy, {}, stop.get_token()).gpuUnetFailed = true;
        CHECK(!cache.empty());
    }

    // A model with a file missing: an error that names the file, nothing resident.
    {
        const fs::path broken = copyOfToy(in, in.tmp / "broken");
        fs::remove(broken / "unet.onnx");
        std::string said;
        try {
            cache.get(cfg, broken.string(), {});
        } catch (const std::exception& e) {
            said = e.what();
        }
        CHECK(said.find("unet.onnx") != std::string::npos);
        CHECK(cache.empty());
    }
    // The VAE encoder is optional: without its file the model loads, and says so.
    {
        const fs::path noEncoder = copyOfToy(in, in.tmp / "no_encoder");
        fs::remove(noEncoder / "vae_encoder.onnx");
        CHECK(!cache.get(cfg, noEncoder.string(), {}).hasVaeEncoder());
    }
    // And the cache works after it.
    CHECK(!cache.get(cfg, toy, {}).gpuUnetFailed);
}
