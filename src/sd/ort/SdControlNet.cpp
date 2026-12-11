#include "SdControlNet.hpp"
#include "../../failure/Failure.hpp"
#include "../../family/ModelFamily.hpp"
#include "../../controlnet/ControlNetInfo.hpp"
#include "../core/OnnxControlInputs.hpp"
#include "OrtFeed.hpp"
#include "SdTiming.hpp"
#include "../../managers/Logger.hpp"
#include "../../size/ImageSize.hpp"
#include <algorithm>
#include <filesystem>
#include <stdexcept>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace sd {

namespace {

// The inputs of an exported ControlNet (scripts/export_controlnet.py).
const std::string kLatent   = "latent";
const std::string kTimestep = "timestep";
const std::string kText     = "encoder_hidden_states";
const std::string kPooled   = "text_embeds";   // SDXL only, as the SDXL UNet
const std::string kTimeIds  = "time_ids";      // SDXL only
const std::string kImage    = "control_image";
const std::string kScale    = "conditioning_scale";

std::unique_ptr<ControlNet> loadControlNet(const std::string& dir, GenerationContext& ctx) {
    const ControlNetInfo info = loadControlNetInfo(dir).orThrow();
    if (info.type != ctx.model_type)
        throw failure::Error(failure::input(std::string("This ControlNet is for ")
                                 + modelfamily::of(info.type).name + " models, the model is "
                                 + modelfamily::of(ctx.model_type).name + ": " + dir));
    if (info.downResiduals != ctx.unetControlResiduals)
        throw failure::Error(failure::input("This ControlNet gives " + std::to_string(info.downResiduals)
                                 + " corrections, the model takes "
                                 + std::to_string(ctx.unetControlResiduals) + ": " + dir));

    const std::filesystem::path onnxPath = std::filesystem::path(dir) / info.onnxFile;
    if (!std::filesystem::exists(onnxPath))
        throw failure::Error(failure::input("ControlNet file not found: " + onnxPath.string()));

    Logger::info("Loading controlnet (" + dir + ")...");
    const auto ts = Clock::now();
    auto net = std::make_unique<ControlNet>();
    // On the UNet's device (ExecutionPlan: controlNet is always unet's).
    net->session       = Ort::Session(ctx.env, onnxPath.c_str(), ctx.optionsFor(ctx.plan.controlNet));
    net->dir           = dir;
    net->downResiduals = info.downResiduals;

    // It must be the graph the export script writes: the inputs by name, in one
    // float type, and the outputs in the order of the UNet's control inputs.
    const std::vector<std::string> expected = info.type == ModelType::SDXL
        ? std::vector<std::string>{kLatent, kTimestep, kText, kPooled, kTimeIds, kImage, kScale}
        : std::vector<std::string>{kLatent, kTimestep, kText, kImage, kScale};
    if (net->session.GetInputCount() != expected.size())
        throw std::runtime_error("ControlNet with unexpected inputs: " + onnxPath.string());
    for (size_t i = 0; i < expected.size(); ++i) {
        const std::string name = net->session.GetInputNameAllocated(i, ctx.allocator).get();
        const auto type = net->session.GetInputTypeInfo(i).GetTensorTypeAndShapeInfo().GetElementType();
        const bool f32  = type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
        if (name != expected[i] || (!f32 && type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16)
            || (i > 0 && f32 != net->expectsFp32))
            throw std::runtime_error("ControlNet with unexpected inputs (" + name + "): " + onnxPath.string());
        net->expectsFp32 = f32;
    }
    for (int i = 0; i < info.downResiduals; ++i) net->outputNames.push_back(controlDownInputName(i));
    net->outputNames.emplace_back(kControlMidInputName);
    if (net->session.GetOutputCount() != net->outputNames.size())
        throw std::runtime_error("ControlNet with unexpected outputs: " + onnxPath.string());
    for (size_t i = 0; i < net->outputNames.size(); ++i)
        if (net->outputNames[i] != net->session.GetOutputNameAllocated(i, ctx.allocator).get())
            throw std::runtime_error("ControlNet with unexpected outputs: " + onnxPath.string());

    Logger::info("  controlnet loaded in " + fmtMs(ts) + "  (" + std::to_string(info.downResiduals)
                 + " + 1 corrections, " + (net->expectsFp32 ? "float32" : "float16") + ")");
    return net;
}

} // namespace

cv::Mat readControlImage(const std::string& path) {
    cv::Mat image = cv::imread(path, cv::IMREAD_COLOR);
    if (image.empty())
        throw failure::Error(failure::input("ControlNet: could not read the control image: " + path));
    Logger::info("ControlNet: control image " + path + "  (" + std::to_string(image.cols) + "x"
                 + std::to_string(image.rows) + ")");
    return image;
}

void checkControl(const ControlConfig& config, ModelType modelType) {
    const ControlNetInfo info = loadControlNetInfo(config.modelDir).orThrow();
    if (info.type != modelType)
        throw failure::Error(failure::input(std::string("This ControlNet is for ")
                                 + modelfamily::of(info.type).name + " models, the model is "
                                 + modelfamily::of(modelType).name + ": " + config.modelDir));
}

std::shared_ptr<const ControlSource> prepareControl(const ControlConfig& config, cv::Mat controlImage,
                                                    GenerationContext& ctx) {
    if (ctx.unetControlResiduals == 0)
        throw failure::Error(failure::input("This model cannot take a ControlNet: its UNet does not have the "
                                 "structure the inputs are added to. Import the model again."));
    if (!ctx.controlnet || ctx.controlnet->dir != config.modelDir) {
        ctx.controlnet.reset();   // the old one first: the two never share the card
        ctx.controlnet = loadControlNet(config.modelDir, ctx);
    }
    auto source = std::make_shared<ControlSource>();
    source->image    = std::move(controlImage);
    source->strength = std::clamp(config.strength, 0.0f, 2.0f);
    Logger::info("ControlNet: strength " + std::to_string(source->strength));
    return source;
}

void releaseControl(GenerationContext& ctx) {
    if (!ctx.controlnet) return;
    Logger::info("ControlNet released: " + ctx.controlnet->dir);
    ctx.controlnet.reset();
}

void setControlImage(PassGeometry& pass, const Conditioning& cond) {
    if (!cond.control) return;
    const int w = pass.latentW * 8;
    const int h = pass.latentH * 8;
    const cv::Mat& source = cond.control->image;
    cv::Mat sized;
    if (source.cols == w && source.rows == h) {
        sized = source;
    } else {
        // The hires pass: enlarged as the image itself is (SdHires.cpp), by
        // one factor and cut to the pass's size, so that the two stay in step.
        const imagesize::Cover cover = imagesize::coverOf({source.cols, source.rows}, {w, h});
        cv::resize(source, sized, {cover.scaled.w, cover.scaled.h}, 0, 0,
                   source.cols > w || source.rows > h ? cv::INTER_AREA : cv::INTER_CUBIC);
        if (cover.scaled.w != w || cover.scaled.h != h)
            sized = sized(cv::Rect(cover.left, cover.top, w, h)).clone();
    }

    // BGR bytes → RGB planes in [0, 1].
    const size_t plane = static_cast<size_t>(w) * h;
    pass.control_image.resize(3 * plane);
    for (int y = 0; y < h; ++y) {
        const cv::Vec3b* row = sized.ptr<cv::Vec3b>(y);
        for (int x = 0; x < w; ++x) {
            const size_t at = static_cast<size_t>(y) * w + x;
            pass.control_image[0 * plane + at] = row[x][2] / 255.0f;
            pass.control_image[1 * plane + at] = row[x][1] / 255.0f;
            pass.control_image[2 * plane + at] = row[x][0] / 255.0f;
        }
    }
}

std::vector<Ort::Value> runControlNet(const std::vector<float>& x_t,
                                      int t,
                                      const std::vector<float>& embed,
                                      const std::vector<int64_t>& embed_shape,
                                      const std::vector<float>& pooled_embed,
                                      const Conditioning& cond,
                                      const PassGeometry& pass,
                                      GenerationContext& ctx) {
    if (!ctx.controlnet || !cond.control)
        throw std::logic_error("ControlNet: a control image without a loaded ControlNet");
    ControlNet& net = *ctx.controlnet;

    const std::vector<float> timestep = {static_cast<float>(t)};
    const std::vector<float> scale    = {cond.control->strength};
    OrtFeed feed(ctx.memory_info, net.expectsFp32);
    feed.add(kLatent,   x_t,                {1, 4, pass.latentH, pass.latentW});
    feed.add(kTimestep, timestep,           {1});
    feed.add(kText,     embed,              {1, embed_shape[1], embed_shape[2]});
    if (ctx.model_type == ModelType::SDXL) {
        feed.add(kPooled,  pooled_embed,  {1, static_cast<int64_t>(pooled_embed.size())});
        feed.add(kTimeIds, pass.time_ids, {1, static_cast<int64_t>(pass.time_ids.size())});
    }
    feed.add(kImage,    pass.control_image, {1, 3, static_cast<int64_t>(pass.latentH) * 8, static_cast<int64_t>(pass.latentW) * 8});
    feed.add(kScale,    scale,              {1});

    std::vector<const char*> outputs;
    outputs.reserve(net.outputNames.size());
    for (const std::string& name : net.outputNames) outputs.push_back(name.c_str());
    // ctx.run_opts: a cancel stops this run like a UNet step.
    return feed.run(net.session, ctx.run_opts, outputs);
}

} // namespace sd
