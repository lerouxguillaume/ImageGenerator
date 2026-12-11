// A LoRA merged into the model at its load (LoraInjector, through the real
// loader), and a UNet whose output is not a number, on the toy model.
#include "RunSupport.hpp"

#include <atomic>
#include <fstream>
#include <string>

void testLoraMerge(const Given& in) {
    sd::Pipeline   pipeline;
    const fs::path lora  = in.toy.parent_path() / "toy_lora.safetensors";
    const cv::Mat  plain = generate(pipeline, in, "a cat", smallRun(7), in.tmp / "plain.png");

    const auto withLora = [&](float scale, const char* name, const fs::path& model) {
        GenerationParams p = smallRun(7);
        p.loras = {{lora.string(), scale}};
        return generate(pipeline, model, "a cat", p, in.tmp / name);
    };
    // The LoRA changes the image, the more the stronger it is, and the same
    // one gives the same image.
    const cv::Mat full = withLora(1.0f, "full.png", in.toy);
    CHECK(full.cols == 256 && !samePixels(full, plain));
    CHECK(samePixels(full, withLora(1.0f, "full2.png", in.toy)));
    const cv::Mat half = withLora(0.5f, "half.png", in.toy);
    CHECK(!samePixels(half, plain) && !samePixels(half, full));
    // At strength 0 the merged weights are the model's own.
    CHECK(samePixels(plain, withLora(0.0f, "zero.png", in.toy)));
    // Without it again: the model is loaded again without the LoRA.
    CHECK(samePixels(plain, generate(pipeline, in, "a cat", smallRun(7), in.tmp / "plain2.png")));

    // A model without its companion weights file cannot take the LoRA: an
    // error that names the file, and no image (never the plain one as a
    // success). Without a LoRA the same model runs.
    {
        const fs::path noCompanion = copyOfToy(in, in.tmp / "no_companion");
        fs::remove(noCompanion / "unet_weights.safetensors");
        GenerationParams p = smallRun(7);
        p.loras = {{lora.string(), 1.0f}};
        const std::string said = refusalOf(pipeline, noCompanion, p, in.tmp / "no_companion.png");
        CHECK(said.find("This model cannot take a LoRA") != std::string::npos);
        CHECK(said.find("unet_weights.safetensors") != std::string::npos);
        CHECK(!fs::exists(in.tmp / "no_companion.png"));
        CHECK(samePixels(plain, generate(pipeline, noCompanion, "a cat", smallRun(7), in.tmp / "no_companion_plain.png")));
    }
    // A LoRA whose file is not there: an error that names it, said before the
    // load, and no image (never the plain image as a success).
    {
        GenerationParams p = smallRun(7);
        p.loras = {{(in.tmp / "missing.safetensors").string(), 1.0f}};
        const std::string said = refusalOf(pipeline, in.toy, p, in.tmp / "missing_lora.png");
        CHECK(said.find("Could not read the LoRA file") != std::string::npos);
        CHECK(said.find("missing.safetensors") != std::string::npos);
        CHECK(!fs::exists(in.tmp / "missing_lora.png"));
    }
    // A file that is there and is not a LoRA (not a safetensors at all): the
    // injector's error, at the load; no image either.
    {
        const fs::path notALora = in.tmp / "not_a_lora.safetensors";
        std::ofstream(notALora, std::ios::binary) << "this is not a safetensors file";
        GenerationParams p = smallRun(7);
        p.loras = {{notALora.string(), 1.0f}};
        const std::string said = refusalOf(pipeline, in.toy, p, in.tmp / "not_a_lora.png");
        CHECK(said.find("The LoRA file not_a_lora.safetensors could not be read") != std::string::npos);
        CHECK(!fs::exists(in.tmp / "not_a_lora.png"));
    }
    // Neither is the runtime's failure, and a run goes on after them.
    CHECK(!pipeline.inferenceFailureSeen());
    CHECK(samePixels(plain, generate(pipeline, in, "a cat", smallRun(7), in.tmp / "plain3.png")));
}

void testUnetNaN(const Given& in) {
    // The toy model with a UNet whose output is never a number.
    const fs::path broken = copyOfToy(in, in.tmp / "nan_model");
    fs::copy_file(in.toy.parent_path() / "toy_unet_nan.onnx", broken / "unet.onnx",
                  fs::copy_options::overwrite_existing);
    fs::remove(broken / "unet.onnx.data");

    sd::Pipeline pipeline;
    // One image: the error says where it happened, and that the import never
    // checked this UNet (the toy's model.json records no check). No file.
    {
        const std::string said = refusalOf(pipeline, broken, smallRun(7), in.tmp / "one.png");
        CHECK(said.find("NaN/Inf in UNet output at step 1") != std::string::npos);
        CHECK(said.find("was not checked when it was imported") != std::string::npos);
        CHECK(!fs::exists(in.tmp / "one.png"));
    }
    // A batch: every image is tried, none is written.
    {
        GenerationParams batch = smallRun(7);
        batch.numImages = 2;
        std::atomic<int> current{0};
        std::string said;
        try {
            pipeline.run({"a cat", "", (in.tmp / "batch.png").string(), batch, broken.string()},
                         {.currentImage = &current});
        } catch (const std::exception& e) {
            said = e.what();
        }
        CHECK(!said.empty() && current.load() == 2);
        CHECK(!fs::exists(in.tmp / "batch_1.png") && !fs::exists(in.tmp / "batch_2.png"));
    }
    // It is the image's failure, not the runtime's: nothing is marked, the
    // model stays loaded, and a good model runs after it.
    CHECK(!pipeline.inferenceFailureSeen() && !pipeline.noModelLoaded());
    CHECK(generate(pipeline, in, "a cat", smallRun(7), in.tmp / "good.png").cols == 256);
}
