#include "TestSupport.hpp"

#include "sd/core/OnnxTextLength.hpp"
#include "sd/core/OnnxControlInputs.hpp"
#include "sd/core/SdOnnxPatcher.hpp"
#include "sd/core/ExecutionPlan.hpp"
#include "sd/core/OrtFailure.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

// ── ONNX external-data index ──────────────────────────────────────────────────
// Minimal protobuf writer: just enough to build a ModelProto with external
// initializers (see the field table in OnnxParser.cpp).
static void pbVarint(std::string& out, uint64_t v) {
    while (v >= 0x80) { out.push_back(static_cast<char>((v & 0x7F) | 0x80)); v >>= 7; }
    out.push_back(static_cast<char>(v));
}
static void pbInt(std::string& out, int field, uint64_t v) {
    pbVarint(out, static_cast<uint64_t>(field) << 3);
    pbVarint(out, v);
}
static void pbBytes(std::string& out, int field, const std::string& body) {
    pbVarint(out, (static_cast<uint64_t>(field) << 3) | 2u);
    pbVarint(out, body.size());
    out += body;
}
static std::string pbTensor(const std::string& name, std::vector<int64_t> dims, int dtype,
                            bool external, bool packedDims = false,
                            const std::string& offset = "0", const std::string& length = "64") {
    std::string t;
    if (packedDims) {
        std::string packed;
        for (int64_t d : dims) pbVarint(packed, static_cast<uint64_t>(d));
        pbBytes(t, 1, packed);
    } else {
        for (int64_t d : dims) pbInt(t, 1, static_cast<uint64_t>(d));
    }
    pbInt(t, 2, static_cast<uint64_t>(dtype));
    pbBytes(t, 8, name);
    if (external) {
        for (const auto& [k, v] : std::vector<std::pair<std::string, std::string>>{
                 {"location", "unet.onnx.data"}, {"offset", offset}, {"length", length}}) {
            std::string kv;
            pbBytes(kv, 1, k);
            pbBytes(kv, 2, v);
            pbBytes(t, 13, kv);
        }
        pbInt(t, 14, 1);
    } else {
        pbBytes(t, 9, std::string(8, '\0'));   // raw_data, inline
    }
    return t;
}

// The UNet's declared text length is freed in the graph bytes (OnnxTextLength.hpp).
void testOnnxTextLength() {
    // ValueInfoProto: name, type { tensor_type { elem_type, shape { dim... } } }.
    // A dim is {fixed value} or {name}.
    struct Dim { int64_t value; const char* name; };
    const auto valueInfo = [](const std::string& name, const std::vector<Dim>& dims) {
        std::string shape;
        for (const auto& d : dims) {
            std::string dim;
            if (d.name) pbBytes(dim, 2, d.name); else pbInt(dim, 1, static_cast<uint64_t>(d.value));
            pbBytes(shape, 1, dim);
        }
        std::string tensor; pbInt(tensor, 1, 10); pbBytes(tensor, 2, shape);
        std::string type;   pbBytes(type, 1, tensor);
        std::string vi;     pbBytes(vi, 1, name); pbBytes(vi, 2, type);
        return vi;
    };
    const auto model = [&](const std::vector<Dim>& textDims, bool valueInfos) {
        std::string graph;
        pbBytes(graph, 1, "node bytes, kept as they are");
        pbBytes(graph, 2, "main_graph");
        pbBytes(graph, 5, pbTensor("unet.conv_in.weight", {320, 4, 3, 3}, 10, true));
        pbBytes(graph, 11, valueInfo("latent", {{0, "batch"}, {4, nullptr}, {0, "height"}, {0, "width"}}));
        pbBytes(graph, 11, valueInfo("timestep", {{0, "batch"}}));
        pbBytes(graph, 11, valueInfo("encoder_hidden_states", textDims));
        pbBytes(graph, 12, valueInfo("latent_out", {{0, "batch"}, {4, nullptr}, {0, "height"}, {0, "width"}}));
        if (valueInfos) pbBytes(graph, 13, valueInfo("/attn2/Reshape_output_0", {{8, nullptr}, {77, nullptr}, {40, nullptr}}));
        std::string m;
        pbInt(m, 1, 8);
        pbBytes(m, 2, "domain_tests");
        pbBytes(m, 7, graph);
        std::string opset; pbInt(opset, 2, 18);
        pbBytes(m, 8, opset);
        return std::vector<char>(m.begin(), m.end());
    };

    // 77 → free; the shapes recorded at export time are left out; the rest is
    // byte for byte the same.
    const auto freed = sd::freeTextLength(model({{0, "batch"}, {77, nullptr}, {768, nullptr}}, true));
    CHECK(freed.has_value());
    if (freed)
        CHECK(*freed == model({{0, "batch"}, {0, "text_len"}, {768, nullptr}}, false));

    // Nothing to do: already free, no such input, not an ONNX file.
    CHECK(!sd::freeTextLength(model({{0, "batch"}, {0, "sequence"}, {768, nullptr}}, true)));
    CHECK(!sd::freeTextLength(model({{0, "batch"}, {77, nullptr}, {768, nullptr}}, true), "no_such_input"));
    CHECK(!sd::freeTextLength(model({{0, "batch"}}, true)));           // no second dimension
    CHECK(!sd::freeTextLength({}));
    const std::string junk = "this is not a protobuf message at all \xff\xff\xff\xff\xff";
    CHECK(!sd::freeTextLength(std::vector<char>(junk.begin(), junk.end())));
    // A file cut short is refused, not half rewritten.
    auto cut = model({{0, "batch"}, {77, nullptr}, {768, nullptr}}, true);
    cut.resize(cut.size() - 7);
    CHECK(!sd::freeTextLength(cut));
}

// The inputs for a ControlNet's corrections are added to the UNet's graph bytes
// (OnnxControlInputs.hpp).
void testOnnxControlInputs() {
    CHECK(sd::controlDownInputName(11) == "down_block_residual_11");

    const auto node = [](const std::string& op, const std::string& name,
                         const std::vector<std::string>& in, const std::string& out) {
        std::string n;
        for (const auto& i : in) pbBytes(n, 1, i);
        pbBytes(n, 2, out);
        pbBytes(n, 3, name);
        pbBytes(n, 4, op);
        return n;
    };
    const auto input = [](const std::string& name, int elem, const std::vector<std::string>& dims) {
        std::string shape;
        for (const auto& d : dims) { std::string dim; pbBytes(dim, 2, d); pbBytes(shape, 1, dim); }
        std::string tensor; pbInt(tensor, 1, static_cast<uint64_t>(elem)); pbBytes(tensor, 2, shape);
        std::string type;   pbBytes(type, 1, tensor);
        std::string vi;     pbBytes(vi, 1, name); pbBytes(vi, 2, type);
        return vi;
    };
    const auto zero = [](const std::string& name, int elem) {
        std::string t;
        for (int i = 0; i < 4; ++i) pbInt(t, 1, 1);
        pbInt(t, 2, static_cast<uint64_t>(elem));
        pbBytes(t, 8, name);
        pbBytes(t, 9, std::string(elem == 10 ? 2 : 4, '\0'));
        return t;
    };
    const auto controlInput = [&](const std::string& name, int elem) {
        return input(name, elem, {name + "_batch", name + "_channels", name + "_height", name + "_width"});
    };
    const auto wrap = [](const std::string& graph) {
        std::string m;
        pbInt(m, 1, 8);
        pbBytes(m, 7, graph);
        std::string opset; pbInt(opset, 2, 18);
        pbBytes(m, 8, opset);
        return std::vector<char>(m.begin(), m.end());
    };

    // A UNet reduced to its shape: two skip connections (s0, s1), a middle
    // block (m), two Concat nodes of the up blocks. s1 also feeds the middle
    // block: only the copy the up block reads is corrected.
    struct Options { int elem = 10; bool control = false; bool valueInfo = true;
                     bool threeInputs = false; bool otherNames = false; bool already = false; };
    const auto model = [&](const Options& o) {
        const std::string up = o.otherNames ? "/model/up." : "/unet/up_blocks.";
        std::string g;
        pbBytes(g, 1, node("Conv", "/unet/conv_in/Conv", {"latent", "w"}, "s0"));
        pbBytes(g, 1, node("Conv", "/unet/down_blocks.0/Conv", {"s0", "w"}, "s1"));
        pbBytes(g, 1, node("Mul", "/unet/mid_block/Mul", {"s1", "s1"}, "m"));
        if (o.control) {
            pbBytes(g, 1, node("Add", "/controlnet/down_block_residual_1/Add", {"s1", "down_block_residual_1"}, "s1/controlled"));
            pbBytes(g, 1, node("Add", "/controlnet/mid_block_residual/Add", {"m", "mid_block_residual"}, "m/controlled"));
        }
        std::vector<std::string> first = {o.control ? "m/controlled" : "m", o.control ? "s1/controlled" : "s1"};
        if (o.threeInputs) first.push_back("s0");
        pbBytes(g, 1, node("Concat", up + "0/Concat", first, "u0"));
        // Not a skip connection: a Concat inside a layer of the block.
        pbBytes(g, 1, node("Concat", "/unet/up_blocks.0/attentions.0/Concat", {"u0", "u0"}, "a0"));
        if (o.control)
            pbBytes(g, 1, node("Add", "/controlnet/down_block_residual_0/Add", {"s0", "down_block_residual_0"}, "s0/controlled"));
        pbBytes(g, 1, node("Concat", up + "0/Concat_1", {"a0", o.control ? "s0/controlled" : "s0"}, "latent_out"));
        pbBytes(g, 2, "main_graph");
        pbBytes(g, 5, pbTensor("w", {4, 4, 3, 3}, o.elem, true));
        pbBytes(g, 11, input("latent", o.elem, {"batch", "c", "height", "width"}));
        if (o.already) pbBytes(g, 11, controlInput("mid_block_residual", o.elem));
        pbBytes(g, 12, input("latent_out", o.elem, {"batch", "c", "height", "width"}));
        if (o.valueInfo) pbBytes(g, 13, input("s0", o.elem, {"batch", "c", "height", "width"}));
        if (o.control)
            for (const std::string name : {"down_block_residual_0", "down_block_residual_1", "mid_block_residual"}) {
                pbBytes(g, 11, controlInput(name, o.elem));
                pbBytes(g, 5, zero(name, o.elem));
            }
        return wrap(g);
    };

    // fp16 and fp32: the inputs take the type of the latent; the recorded
    // shapes are left out; the rest is byte for byte the same.
    for (int elem : {10, 1}) {
        const auto edited = sd::addControlInputs(model({.elem = elem}));
        CHECK(edited.has_value());
        if (edited)
            CHECK(*edited == model({.elem = elem, .control = true, .valueInfo = false}));
    }

    // Nothing to do, or not the structure this knows.
    CHECK(!sd::addControlInputs(model({.already = true})));
    CHECK(!sd::addControlInputs(model({.otherNames = true})));
    CHECK(!sd::addControlInputs(model({.threeInputs = true})));
    CHECK(!sd::addControlInputs(model({.elem = 7})));                  // int64 latent
    CHECK(!sd::addControlInputs({}));
    const std::string junk = "this is not a protobuf message at all \xff\xff\xff\xff\xff";
    CHECK(!sd::addControlInputs(std::vector<char>(junk.begin(), junk.end())));
    auto cut = model({});
    cut.resize(cut.size() - 7);
    CHECK(!sd::addControlInputs(cut));
}

void testOnnxParser(const fs::path& tmp) {
    const fs::path onnx = tmp / "unet.onnx";

    std::string graph;
    pbBytes(graph, 2, "main_graph");                                             // name
    pbBytes(graph, 5, pbTensor("down_blocks.0.attn1.to_q.weight", {320, 320}, 10, true));
    pbBytes(graph, 5, pbTensor("inline.bias", {4}, 1, false));                   // not external
    pbBytes(graph, 6, pbTensor("/mid_block/proj/weight", {8, 4, 1, 1}, 1, true, /*packed=*/true));
    // Two small tensors with real values in the data file (see below).
    pbBytes(graph, 5, pbTensor("conv.half.weight", {2, 1, 1, 2}, 10, true, false, "4", "8"));
    pbBytes(graph, 5, pbTensor("conv.float.weight", {3}, 1, true, false, "12", "12"));
    std::string model;
    pbInt(model, 1, 8);                    // ir_version
    pbBytes(model, 2, "domain_tests");     // producer_name
    pbBytes(model, 7, graph);

    const auto writeBytes = [&](const std::string& bytes) {
        std::ofstream f(onnx, std::ios::binary | std::ios::trunc);
        f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    };

    writeBytes(model);
    {
        const sd::OnnxModelBundle bundle = sd::resolveBundle(onnx).orThrow();
        CHECK(!bundle.hasExternalData());
        const sd::OnnxExternalIndex idx = sd::parseExternalIndex(bundle).orThrow();
        CHECK(idx.size() == 4);
        const auto q = idx.find("down_blocks_0_attn1_to_q_weight");
        CHECK(q != idx.end());
        if (q != idx.end()) {
            CHECK(q->second.onnxName == "down_blocks.0.attn1.to_q.weight");
            CHECK(q->second.shape == (std::vector<int64_t>{320, 320}) && q->second.dtype == 10);
        }
        const auto m = idx.find("_mid_block_proj_weight");
        CHECK(m != idx.end());
        if (m != idx.end())
            CHECK(m->second.shape == (std::vector<int64_t>{8, 4, 1, 1}) && m->second.dtype == 1);

        // The byte range of each tensor is kept, and its values can be read
        // back from the data file as float32 (float16 is upcast).
        const auto half = idx.find("conv_half_weight");
        const auto flt  = idx.find("conv_float_weight");
        CHECK(half != idx.end() && flt != idx.end());
        if (half != idx.end() && flt != idx.end()) {
            CHECK(half->second.location == "unet.onnx.data"
                  && half->second.offset == 4 && half->second.length == 8);
            const fs::path dataFile = tmp / "unet.onnx.data";
            {
                std::ofstream d(dataFile, std::ios::binary | std::ios::trunc);
                const uint16_t halves[4] = {0x3C00, 0xC000, 0x3800, 0x0000};   // 1, -2, 0.5, 0
                const float    floats[3] = {1.5f, -0.25f, 8.0f};
                d.write("pad!", 4);
                d.write(reinterpret_cast<const char*>(halves), sizeof halves);
                d.write(reinterpret_cast<const char*>(floats), sizeof floats);
            }
            std::vector<float> v;
            CHECK(sd::readExternalTensor(tmp, half->second, v)
                  && v == (std::vector<float>{1.0f, -2.0f, 0.5f, 0.0f}));
            CHECK(sd::readExternalTensor(tmp, flt->second, v)
                  && v == (std::vector<float>{1.5f, -0.25f, 8.0f}));

            // Refused, and the output left alone: a range past the end of the
            // file, a length that is not the shape's, a path out of the folder,
            // a missing file, an integer tensor.
            const std::vector<float> kept = v;
            sd::ExternalTensorMeta bad = flt->second;
            bad.offset = 16;
            CHECK(!sd::readExternalTensor(tmp, bad, v) && v == kept);
            bad = flt->second; bad.length = 8;
            CHECK(!sd::readExternalTensor(tmp, bad, v) && v == kept);
            bad = flt->second; bad.offset = -1;
            CHECK(!sd::readExternalTensor(tmp, bad, v) && v == kept);
            bad = flt->second; bad.location = "../unet.onnx.data";
            CHECK(!sd::readExternalTensor(tmp / "sub", bad, v) && v == kept);
            bad = flt->second; bad.location = "missing.data";
            CHECK(!sd::readExternalTensor(tmp, bad, v) && v == kept);
            bad = flt->second; bad.dtype = 7;
            CHECK(!sd::readExternalTensor(tmp, bad, v) && v == kept);
            fs::remove(dataFile);
        }
    }

    // Every strict prefix of the file is a truncated model: a clean exception,
    // never an out-of-bounds read (run under ASan to make that check sharp).
    sd::OnnxModelBundle bundle;
    bundle.onnxPath = onnx;
    size_t notThrown = 0;
    for (size_t n = 0; n < model.size(); ++n) {
        writeBytes(model.substr(0, n));
        if (!throws([&] { sd::parseExternalIndex(bundle).orThrow(); })) ++notThrown;
    }
    CHECK(notThrown == 0);

    // Corrupt length prefixes and garbage.
    for (const std::string& bytes : {std::string("\x3A\xFF\xFF\xFF\xFF\x0F", 6),   // graph len ≫ file
                                     std::string(64, '\xFF'),                       // endless varint
                                     std::string("not an onnx file at all")}) {
        writeBytes(bytes);
        CHECK(throws([&] { sd::parseExternalIndex(bundle).orThrow(); }));
    }

    // The error names the file.
    try {
        sd::parseExternalIndex(bundle).orThrow();
        CHECK(false);
    } catch (const std::exception& e) {
        CHECK(std::string(e.what()).find("unet.onnx") != std::string::npos);
    }

    // Two names that are the same once '.' and '/' are '_': one entry, the last.
    {
        std::string twins;
        pbBytes(twins, 5, pbTensor("a.b/c", {2}, 1, true));
        pbBytes(twins, 5, pbTensor("a/b.c", {3}, 1, true));
        std::string twinModel;
        pbBytes(twinModel, 7, twins);
        writeBytes(twinModel);
        const sd::OnnxExternalIndex idx = sd::parseExternalIndex(bundle).orThrow();
        CHECK(idx.size() == 1);
        const auto kept = idx.find("a_b_c");
        CHECK(kept != idx.end());
        if (kept != idx.end()) CHECK(kept->second.onnxName == "a/b.c");
    }

    CHECK(throws([&] { sd::resolveBundle(tmp / "missing.onnx").orThrow(); }));
    { std::ofstream(onnx.string() + ".data") << "x"; }
    CHECK(sd::resolveBundle(onnx).orThrow().hasExternalData());
}

// Where each session of a model runs (ExecutionPlan.hpp), per build, model
// type and whether the build's provider loaded.
void testExecutionPlan() {
    using sd::Build;
    using sd::Device;
    const sd::ExecutionPlan allCpu{};

    // CPU build: everything on the CPU, no second UNet (audit G1).
    for (ModelType t : {ModelType::SD15, ModelType::SDXL}) {
        const auto p = sd::planExecution(Build::Cpu, t, false);
        CHECK(p == allCpu);
        CHECK(!p.cpuUnetCopy && !p.cudaSessions);
        CHECK(sd::describe(p, Build::Cpu, false) == "CPU");
    }

    // CUDA: everything on the card, one pool, no CPU copy.
    for (ModelType t : {ModelType::SD15, ModelType::SDXL}) {
        const auto p = sd::planExecution(Build::Cuda, t, true);
        CHECK(p.textEncoders == Device::Cuda && p.unet == Device::Cuda);
        CHECK(p.vae == Device::Cuda && p.controlNet == Device::Cuda);
        CHECK(p.cudaSessions);
        CHECK(!p.cpuUnetCopy);
        CHECK(sd::describe(p, Build::Cuda, true)
              == "text_encoder=CUDA  unet=CUDA  vae=CUDA  controlnet=CUDA");
    }
    // CUDA that did not start: the CPU, and the log says why.
    {
        const auto p = sd::planExecution(Build::Cuda, ModelType::SDXL, false);
        CHECK(p == allCpu);
        CHECK(sd::describe(p, Build::Cuda, false) == "CPU (the CUDA provider did not load)");
    }

    // DirectML, SD 1.5: the UNet and its ControlNet on DirectML with a CPU
    // copy of the UNet; the text encoders and the VAE on the CPU.
    {
        const auto p = sd::planExecution(Build::DirectMl, ModelType::SD15, true);
        CHECK(p.unet == Device::DirectMl && p.controlNet == Device::DirectMl);
        CHECK(p.textEncoders == Device::Cpu && p.vae == Device::Cpu);
        CHECK(p.cpuUnetCopy);
        CHECK(!p.cudaSessions);
        CHECK(sd::describe(p, Build::DirectMl, true)
              == "text_encoder=CPU  unet=DML  vae=CPU  controlnet=DML  (a CPU copy of the unet)");
    }
    // DirectML, SDXL: the UNet on the CPU, so its ControlNet too, and no copy.
    {
        const auto p = sd::planExecution(Build::DirectMl, ModelType::SDXL, true);
        CHECK(p == allCpu);
        CHECK(p.controlNet == p.unet);
        CHECK(sd::describe(p, Build::DirectMl, true) == "CPU");
    }
    // DirectML that did not start.
    {
        const auto p = sd::planExecution(Build::DirectMl, ModelType::SD15, false);
        CHECK(p == allCpu);
        CHECK(sd::describe(p, Build::DirectMl, false) == "CPU (the DirectML provider did not load)");
    }
}

// ── ONNX Runtime's failures, by their wording ─────────────────────────────────
// The messages as ONNX Runtime 1.32.0's sources write them, with the paths and
// the machine's name as a run has them. Made again on the card at a runtime
// upgrade (docs/build_system.md).
void testOrtFailure() {
    using sd::OrtFailure;
    using sd::classifyOrtFailure;

    // A Cancel: the run's options were terminated.
    CHECK(classifyOrtFailure("Exiting due to terminate flag being set to true.") == OrtFailure::Terminated);

    // The card is full: the arena, CUDA's own allocation, cuDNN.
    CHECK(classifyOrtFailure(
              "Non-zero status code returned while running Conv node. Name:'/conv_in/Conv' Status Message: "
              "/onnxruntime_src/onnxruntime/core/framework/bfc_arena.cc:376 void* "
              "onnxruntime::BFCArena::AllocateRawInternal(size_t, bool, onnxruntime::Stream*) "
              "Failed to allocate memory for requested buffer of size 1073741824")
          == OrtFailure::OutOfMemory);
    CHECK(classifyOrtFailure(
              "CUDA failure 2: out of memory ; GPU=0 ; hostname=PC ; "
              "file=D:\\a\\_work\\1\\s\\onnxruntime\\core\\providers\\cuda\\cuda_allocator.cc ; line=48 ; "
              "expr=cudaMalloc((void**)&p, size);")
          == OrtFailure::OutOfMemory);
    CHECK(classifyOrtFailure("CUDNN failure 2: CUDNN_STATUS_ALLOC_FAILED ; GPU=0 ; hostname=PC ; "
                             "expr=cudnnCreate(&cudnn_handle_);")
          == OrtFailure::OutOfMemory);

    // The libraries could not open their handles (the run after a full card).
    CHECK(classifyOrtFailure("CUBLAS failure 1: CUBLAS_STATUS_NOT_INITIALIZED ; GPU=0 ; hostname=PC ; "
                             "expr=cublasCreate(&cublas_handle_);")
          == OrtFailure::CannotStart);
    CHECK(classifyOrtFailure("CUDNN failure 1: CUDNN_STATUS_NOT_INITIALIZED ; GPU=0 ; hostname=PC ; "
                             "expr=cudnnCreate(&cudnn_handle_);")
          == OrtFailure::CannotStart);

    // A static VAE encoder given the upscaled image; another input is not that.
    CHECK(classifyOrtFailure("Got invalid dimensions for input: image for the following indices\n index: 2 Got: 192 "
                             "Expected: 128\n index: 3 Got: 192 Expected: 128\n Please fix either the inputs/outputs "
                             "or the model.")
          == OrtFailure::StaticEncoder);
    CHECK(classifyOrtFailure("Got invalid dimensions for input: sample for the following indices\n index: 1 Got: 9 "
                             "Expected: 4") == OrtFailure::Other);

    // Anything else, and nothing.
    CHECK(classifyOrtFailure("Load model from unet.onnx failed:Protobuf parsing failed.") == OrtFailure::Other);
    CHECK(classifyOrtFailure("") == OrtFailure::Other);

    // What gives the model back, and what the user reads.
    CHECK(sd::cardIsFull(OrtFailure::OutOfMemory) && sd::cardIsFull(OrtFailure::CannotStart));
    CHECK(!sd::cardIsFull(OrtFailure::Terminated) && !sd::cardIsFull(OrtFailure::StaticEncoder)
          && !sd::cardIsFull(OrtFailure::Other));
    CHECK(sd::ortFailureUserText(OrtFailure::OutOfMemory).find("Out of GPU memory") == 0);
    CHECK(sd::ortFailureUserText(OrtFailure::CannotStart).find("graphics card is full") != std::string::npos);
    // A full card during an upscale or a detail: their own advice, which does
    // not speak of hires or of the image count; the other texts are shared.
    {
        using sd::OrtDuring;
        const std::string generation = sd::ortFailureUserText(OrtFailure::OutOfMemory);
        const std::string upscale    = sd::ortFailureUserText(OrtFailure::OutOfMemory, OrtDuring::Upscale);
        const std::string detail     = sd::ortFailureUserText(OrtFailure::OutOfMemory, OrtDuring::Detail);
        CHECK(generation.find("hires") != std::string::npos && generation.find("image count") != std::string::npos);
        CHECK(upscale.find("Out of GPU memory during the upscale") == 0 && upscale.find("hires") == std::string::npos);
        CHECK(detail.find("Out of GPU memory during the detail pass") == 0 && detail.find("hires") == std::string::npos);
        const std::string sharpen = sd::ortFailureUserText(OrtFailure::OutOfMemory, OrtDuring::Sharpen);
        CHECK(sharpen.find("Out of GPU memory while sharpening") == 0 && sharpen.find("hires") == std::string::npos);
        for (const OrtDuring during : {OrtDuring::Upscale, OrtDuring::Detail, OrtDuring::Sharpen}) {
            CHECK(sd::ortFailureUserText(OrtFailure::CannotStart, during) == sd::ortFailureUserText(OrtFailure::CannotStart));
            CHECK(sd::ortFailureUserText(OrtFailure::Other, during).empty());
        }
    }
    CHECK(sd::ortFailureUserText(OrtFailure::StaticEncoder).find("static") != std::string::npos);
    CHECK(sd::ortFailureUserText(OrtFailure::Terminated).empty() && sd::ortFailureUserText(OrtFailure::Other).empty());
}
