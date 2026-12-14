#include "SdLoader.hpp"
#include "../../family/ModelFamily.hpp"
#include "SdTiming.hpp"
#include "../core/SdSafetensors.hpp"
#include "../core/SdOnnxPatcher.hpp"
#include "LoadStopped.hpp"
#include "LoraInjector.hpp"
#include "../core/OnnxTextLength.hpp"
#include "../core/OnnxControlInputs.hpp"
#include "../../prompt/PromptChunks.hpp"
#include <algorithm>
#include <iterator>
#include <optional>
#include <string_view>
#include <vector>
#include <filesystem>
#include <fstream>
#include <thread>
#include <nlohmann/json.hpp>
#include "../../managers/Logger.hpp"
#include "../../platform/ExecutablePath.hpp"
#include <unordered_map>

#ifdef USE_DML
// Forward-declare the DML entry point to avoid pulling in DirectML.h (Windows
// SDK header not available during Linux cross-compilation).
extern "C" OrtStatus* OrtSessionOptionsAppendExecutionProvider_DML(
    OrtSessionOptions* options, int device_id);
#endif

namespace sd {
    // The folder of the executable (platform::executableDir()): where models/,
    // detectors/ and the tokenizer files are.
    std::filesystem::path resourceDir() { return platform::executableDir(); }

    // Read at the first call that succeeds. The tokenizer is const and holds
    // no cache, so the threads may share it; a throwing first call leaves
    // nothing behind and the next call reads the files again.
    const ClipTokenizer& clipTokenizer() {
        static const ClipTokenizer tokenizer((resourceDir() / "models" / "vocab.json").string(),
                                             (resourceDir() / "models" / "merges.txt").string());
        return tokenizer;
    }

    // ── Model I/O logging ─────────────────────────────────────────────────────────

    static const char* kOrtTypeNames[] = {
        "undefined", "float", "uint8", "int8", "uint16", "int16", "int32", "int64",
        "string", "bool", "float16", "double", "uint32", "uint64",
        "complex64", "complex128", "bfloat16"
    };

    // Runs one dummy forward pass to trigger ORT JIT / kernel compilation.
    // Queries input shapes at runtime. Dynamic dims (-1) become 1, except where
    // 1 is not a valid size: with spatialH/W set, the H/W axes of a rank-4 input
    // take those values (a UNet / VAE encoder downsamples and rejects 1x1), and
    // the sequence axis of a rank-3 input takes the CLIP length (77). Passing the
    // real generation size also lets cuDNN pick its conv algorithms here instead
    // of on the first denoising step.
    // Non-fatal: logs and returns on any failure.
    static void warmupSession(const char*                       label,
                              Ort::Session&                     session,
                              Ort::MemoryInfo&                  memInfo,
                              Ort::AllocatorWithDefaultOptions& allocator,
                              int64_t                           spatialH = 0,
                              int64_t                           spatialW = 0) {
        auto ts = Clock::now();
        try {
            const size_t nIn  = session.GetInputCount();
            const size_t nOut = session.GetOutputCount();

            // Build zero-filled backing buffers, one per input.
            struct Buf {
                std::vector<int64_t> shape;
                std::vector<uint8_t> raw;     // sizeof(elem) * nElems bytes, all zero
                ONNXTensorElementDataType dtype;
            };
            std::vector<Buf>        bufs(nIn);
            std::vector<Ort::Value> inputs;
            inputs.reserve(nIn);

            for (size_t i = 0; i < nIn; ++i) {
                auto& buf        = bufs[i];
                auto  typeInfo   = session.GetInputTypeInfo(i);
                auto  shapeInfo  = typeInfo.GetTensorTypeAndShapeInfo();
                buf.dtype        = shapeInfo.GetElementType();
                buf.shape        = shapeInfo.GetShape();
                const bool spatial = spatialH > 0 && spatialW > 0;
                for (size_t k = 0; k < buf.shape.size(); ++k) {
                    auto& d = buf.shape[k];
                    if (d >= 0) continue;
                    if (spatial && buf.shape.size() == 4 && k == 2)      d = spatialH;
                    else if (spatial && buf.shape.size() == 4 && k == 3) d = spatialW;
                    else if (spatial && buf.shape.size() == 3 && k == 1) d = 77;
                    else                                                 d = 1;
                }

                int64_t nElems = 1;
                for (auto d : buf.shape) nElems *= d;

                size_t elemBytes = 4;
                if (buf.dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16)  elemBytes = 2;
                else if (buf.dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) elemBytes = 8;
                else if (buf.dtype != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
                    Logger::info(std::string(label) + " warmup skipped (unsupported dtype)");
                    return;
                }
                buf.raw.assign(static_cast<size_t>(nElems) * elemBytes, 0u);

                if (buf.dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
                    inputs.push_back(Ort::Value::CreateTensor(
                        memInfo,
                        reinterpret_cast<Ort::Float16_t*>(buf.raw.data()),
                        static_cast<size_t>(nElems),
                        buf.shape.data(), buf.shape.size()));
                } else if (buf.dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
                    inputs.push_back(Ort::Value::CreateTensor<float>(
                        memInfo,
                        reinterpret_cast<float*>(buf.raw.data()),
                        static_cast<size_t>(nElems),
                        buf.shape.data(), buf.shape.size()));
                } else {
                    inputs.push_back(Ort::Value::CreateTensor<int64_t>(
                        memInfo,
                        reinterpret_cast<int64_t*>(buf.raw.data()),
                        static_cast<size_t>(nElems),
                        buf.shape.data(), buf.shape.size()));
                }
            }

            std::vector<std::string> inNames, outNames;
            for (size_t i = 0; i < nIn;  ++i)
                inNames.push_back(session.GetInputNameAllocated(i,  allocator).get());
            for (size_t i = 0; i < nOut; ++i)
                outNames.push_back(session.GetOutputNameAllocated(i, allocator).get());

            std::vector<const char*> inPtrs, outPtrs;
            for (const auto& n : inNames)  inPtrs.push_back(n.c_str());
            for (const auto& n : outNames) outPtrs.push_back(n.c_str());

            session.Run(Ort::RunOptions{nullptr},
                        inPtrs.data(),  inputs.data(), nIn,
                        outPtrs.data(), nOut);

            Logger::info(std::string(label) + " warmup in " + fmtMs(ts));
        } catch (const std::exception& e) {
            Logger::info(std::string(label) + " warmup skipped: " + std::string(e.what()));
        }
    }

    // ── Model I/O logging ─────────────────────────────────────────────────────────

    static void logModelIO(const char* label,
                           Ort::Session& session,
                           Ort::AllocatorWithDefaultOptions& allocator) {
        for (size_t k = 0; k < session.GetInputCount(); ++k) {
            auto info = session.GetInputTypeInfo(k);
            const auto t = info.GetTensorTypeAndShapeInfo().GetElementType();
            std::string tname = (t < 17) ? kOrtTypeNames[t] : std::to_string(t);
            Logger::info(std::string(label) + " input[" + std::to_string(k) + "]: "
                         + session.GetInputNameAllocated(k, allocator).get()
                         + " (" + tname + ")");
        }
        for (size_t k = 0; k < session.GetOutputCount(); ++k) {
            auto info = session.GetOutputTypeInfo(k);
            const auto t = info.GetTensorTypeAndShapeInfo().GetElementType();
            std::string tname = (t < 17) ? kOrtTypeNames[t] : std::to_string(t);
            Logger::info(std::string(label) + " output[" + std::to_string(k) + "]: "
                         + session.GetOutputNameAllocated(k, allocator).get()
                         + " (" + tname + ")");
        }
    }

    // ── The build's provider ──────────────────────────────────────────────────────
    // The only place a define chooses a device: the rest reads the plan.

#if defined(USE_DML)
    constexpr Build kBuild = Build::DirectMl;
#elif defined(USE_CUDA)
    constexpr Build kBuild = Build::Cuda;
#else
    constexpr Build kBuild = Build::Cpu;
#endif

    bool buildUsesCard() { return kBuild != Build::Cpu; }

    // Adds the build's execution provider to `opts`; false on a CPU build or
    // when it did not start (then every session runs on the CPU).
    static bool addBuildProvider(Ort::SessionOptions& opts) {
#if defined(USE_DML)
        try {
            // DML requires these flags to avoid E_INVALIDARG on reshape nodes.
            // ORT_ENABLE_BASIC prevents graph-level rewrites that produce Reshape
            // patterns DML can't execute; DisableMemPattern + ORT_SEQUENTIAL stop
            // dynamic memory reuse patterns that also trigger the same error.
            opts.SetGraphOptimizationLevel(ORT_ENABLE_BASIC);
            opts.DisableMemPattern();
            opts.SetExecutionMode(ORT_SEQUENTIAL);
            Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_DML(opts, 0));
            Logger::info("EP: DirectML");
            return true;
        } catch (const Ort::Exception& e) {
            Logger::info(std::string("DirectML EP unavailable, falling back to CPU: ") + e.what());
            return false;
        }
#elif defined(USE_CUDA)
        try {
            OrtCUDAProviderOptions cuda_options;
            opts.AppendExecutionProvider_CUDA(cuda_options);
            Logger::info("EP: CUDA");
            return true;
        } catch (const Ort::Exception& e) {
            // An error, not a note: the app then runs every model on the CPU,
            // about twenty times slower, and nothing else tells the user why
            // (QA pass 24: a CUDA runtime too old for the provider).
            Logger::error(std::string("CUDA EP unavailable, falling back to CPU "
                                      "(check the CUDA Toolkit and cuDNN this build needs): ") + e.what());
            return false;
        }
#else
        (void)opts;
        Logger::info("EP: CPU");
        return false;
#endif
    }

    // ── Sessions ──────────────────────────────────────────────────────────────────
    // Takes a filesystem::path so the same code works on Linux (char) and
    // Windows (wchar_t) — path::c_str() returns the native character type
    // which matches ORT's ORTCHAR_T overload on both platforms.
    static Ort::Session loadSession(Ort::Env& env, const char* label,
                                    const std::filesystem::path& fspath,
                                    const Ort::SessionOptions& opts) {
        Logger::info("Loading " + std::string(label) + "...");
        auto ts = Clock::now();
        Ort::Session s(env, fspath.c_str(), opts);
        Logger::info("  " + std::string(label) + " loaded in " + fmtMs(ts));
        return s;
    }

    // ── UNet session: the graph edited in memory ──────────────────────────────────
    // Two things the exports do not have are given to the graph when it is
    // loaded. The graph file (a few MB, the weights are external) is read,
    // edited, and the session built from those bytes with the weights still
    // read from the model folder.
    //  - The text input is declared 77 tokens long; nothing in the graph
    //    needs that (OnnxTextLength.hpp). Freed, a prompt of several chunks
    //    reaches the UNet.
    //  - The inputs for a ControlNet's corrections (OnnxControlInputs.hpp),
    //    each with a default of zero: the same session serves runs with and
    //    without a ControlNet (12 + 1 on SD 1.5, 9 + 1 on SDXL).
    // Whatever goes wrong, the file is loaded as it is: the model then keeps
    // prompts of one chunk and runs without ControlNet. Whose `opts` are:
    // Own, the caller's private clone (a PatchedOptions': it carries the
    // overrides, which must reach the session), so the entry is added to
    // it; Shared options are cloned first.
    enum class Options { Shared, Own };
    static Ort::Session loadUnetSession(Ort::Env& env, const char* label,
                                        const OnnxModelBundle& bundle,
                                        Ort::SessionOptions& opts, Options whose) {
        const bool optsAreOwn = whose == Options::Own;
        try {
            std::ifstream f(bundle.onnxPath, std::ios::binary);
            std::vector<char> bytes((std::istreambuf_iterator<char>(f)),
                                    std::istreambuf_iterator<char>());
            std::string edits;
            if (auto freed = freeTextLength(bytes)) {
                bytes = std::move(*freed);
                edits = "text length freed";
            }
            if (auto controlled = addControlInputs(bytes)) {
                bytes = std::move(*controlled);
                edits += std::string(edits.empty() ? "" : ", ") + "ControlNet inputs added";
            }
            if (!edits.empty()) {
                Logger::info("Loading " + std::string(label) + " (" + edits + ")...");
                auto ts = Clock::now();
                std::optional<Ort::SessionOptions> clone;
                if (!optsAreOwn) clone.emplace(opts.Clone());
                Ort::SessionOptions& own = optsAreOwn ? opts : *clone;
                const auto folder = bundle.onnxPath.parent_path().u8string();
                own.AddConfigEntry("session.model_external_initializers_file_folder_path",
                                   std::string(folder.begin(), folder.end()).c_str());
                Ort::Session s(env, bytes.data(), bytes.size(), own);
                Logger::info("  " + std::string(label) + " loaded in " + fmtMs(ts));
                return s;
            }
        } catch (const std::exception& e) {
            Logger::info(std::string("  ") + label + ": not loaded with the edited graph ("
                         + e.what() + "), loading the file as it is");
        }
        return loadSession(env, label, bundle.onnxPath, opts);
    }

    // ── The components of a model ─────────────────────────────────────────────────
    // One session of a model, as data: loadModels() loads the list in order,
    // reloadTextEncoders() loads its text encoders again the same way.
    struct Component {
        const char*                       label;
        const char*                       file;       // in the model folder
        Ort::Session& (*session)(GenerationContext&);   // where it goes in the context
        Device                            device;
        // The adapter's layers it takes; none for the VAE (no LoRA layers in
        // any known kohya adapter).
        std::optional<LoraComponent>      lora;
        bool editedGraph = false;   // the UNet: its graph edited in memory (loadUnetSession)
        bool canFail     = false;   // a failure is logged and the model loads without it
    };

    // In load order. The CPU copy of the UNet comes right after the UNet: its
    // LoRA merge is the cache hit of the UNet's (LoraInjector).
    static std::vector<Component> componentsOf(ModelType type, const ExecutionPlan& plan,
                                               bool vaeEncoder) {
        std::vector<Component> list;
        list.push_back({.label = "text_encoder", .file = "text_encoder.onnx",
                        .session = [](GenerationContext& c) -> Ort::Session& { return c.textEncoder.session; }, .device = plan.textEncoders,
                        .lora = LoraComponent::TextEncoder});
        list.push_back({.label = "unet", .file = "unet.onnx",
                        .session = [](GenerationContext& c) -> Ort::Session& { return c.unet.session; }, .device = plan.unet,
                        .lora = LoraComponent::Unet, .editedGraph = true});
        // In a try-catch: a low-RAM machine runs without the copy.
        if (plan.cpuUnetCopy)
            list.push_back({.label = "cpu_unet", .file = "unet.onnx",
                            .session = [](GenerationContext& c) -> Ort::Session& { return c.unet.cpuCopy; }, .device = Device::Cpu,
                            .lora = LoraComponent::Unet, .editedGraph = true, .canFail = true});
        list.push_back({.label = "vae_decoder", .file = "vae_decoder.onnx",
                        .session = [](GenerationContext& c) -> Ort::Session& { return c.vaeDecoder.session; }, .device = plan.vae,
                        .lora = std::nullopt});
        if (vaeEncoder)
            list.push_back({.label = "vae_encoder", .file = "vae_encoder.onnx",
                            .session = [](GenerationContext& c) -> Ort::Session& {
                                if (!c.vaeEncoder) c.vaeEncoder.emplace();
                                return c.vaeEncoder->session;
                            }, .device = plan.vae,
                            .lora = std::nullopt});
        if (type == ModelType::SDXL)
            list.push_back({.label = "text_encoder_2", .file = "text_encoder_2.onnx",
                            .session = [](GenerationContext& c) -> Ort::Session& { return c.textEncoder2.session; }, .device = plan.textEncoders,
                            .lora = LoraComponent::TextEncoder2});
        return list;
    }

    // Whatever happens in a load (a session that fails to load included), no
    // injector keeps its weights past it.
    struct ReleaseInjectorWeights {
        explicit ReleaseInjectorWeights(LoraInjectors& all) : injectors(all) {}
        ReleaseInjectorWeights(const ReleaseInjectorWeights&) = delete;
        ReleaseInjectorWeights& operator=(const ReleaseInjectorWeights&) = delete;
        LoraInjectors& injectors;
        ~ReleaseInjectorWeights() {
            for (auto& [path, injector] : injectors) injector.releaseWeights();
        }
    };

    // One component's session, on its device, from the file or with the LoRAs
    // merged in:
    //   1. LoraInjector::loadModelMetadata() — parse the .onnx for initializer
    //      metadata (once per file)
    //   2. LoraInjector::applyLoras() — read each patched base weight from the
    //      companion <stem>_weights.safetensors, compute W_merged = W_base +
    //      Σ deltas, add them to a clone of the options; the clone and the
    //      merged tensors come back as one value (PatchedOptions)
    //   3. the session built from it; ORT loads the non-patched weights natively
    //   4. the PatchedOptions goes once the session is constructed
    // Without LoRAs, or when none matches (no companion file, no keys for this
    // component), the session is made from the file path: ORT memory-maps it and
    // resolves the .onnx.data itself, no bytes buffered in this process.
    // The injector's merged weights are kept: the caller releases them.
    static Ort::Session loadComponent(GenerationContext& ctx, const Component& c,
                                      const OnnxModelBundle& bundle,
                                      const std::vector<LoraEntry>& loras,
                                      const std::stop_token& stop,
                                      LoraInjectors& injectors) {
        Ort::SessionOptions& opts = ctx.optionsFor(c.device);
        std::optional<PatchedOptions> patched;
        if (!loras.empty() && c.lora) {
            Logger::info("  Preparing " + std::string(c.label) + " with LoRA...");
            const std::string onnx = bundle.onnxPath.string();
            LoraInjector& injector = injectorFor(injectors, onnx);
            injector.loadModelMetadata(onnx);   // idempotent
            const std::string weights = (bundle.onnxPath.parent_path()
                                         / (bundle.onnxPath.stem().string() + "_weights.safetensors"))
                                        .string();
            patched = injector.applyLoras(opts, weights, loras, *c.lora, stop);
            if (!patched)
                Logger::info("  No LoRA matches for " + std::string(c.label) + " — loading from path");
        }
        // The profiler, on options of this session's own: ONNX Runtime names a
        // profile by the second it starts, so sessions sharing a prefix made in
        // the same second would write the same file.
        std::optional<Ort::SessionOptions> profiled;
        if (!ctx.profilePrefix.empty()) {
            Ort::SessionOptions& own = patched ? patched->options : profiled.emplace(opts.Clone());
            const std::filesystem::path prefix = ctx.profilePrefix + "_" + c.label;
            own.EnableProfiling(prefix.c_str());
            Logger::info("  " + std::string(c.label) + ": profiled to " + prefix.string() + "_<time>.json");
        }
        Ort::SessionOptions& sessionOpts = patched ? patched->options : profiled ? *profiled : opts;
        const Options whose = patched || profiled ? Options::Own : Options::Shared;
        if (c.editedGraph)
            return loadUnetSession(ctx.env, c.label, bundle, sessionOpts, whose);
        return loadSession(ctx.env, c.label, bundle.onnxPath, sessionOpts);
    }

    // ── Session loading ───────────────────────────────────────────────────────────

    ModelInstance loadModels(const ModelConfig&            cfg,
                             const std::string&            modelDir,
                             const std::vector<LoraEntry>& loras,
                             LoraInjectors&                injectors,
                             std::stop_token               stop,
                             const std::string&            profilePrefix) {
        const int latent_w = cfg.image_w / 8;
        const int latent_h = cfg.image_h / 8;
        auto t0 = Clock::now();
        ModelInstance result;
        GenerationContext& ctx = result.ctx;
        ctx.model_type = cfg.type;
        ctx.vaeScalingFactor = cfg.vae_scaling_factor;
        ctx.profilePrefix = profilePrefix;
        const int numThreads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
        Logger::info("=== loadModels ===");
        Logger::info("Model dir: " + modelDir);
        Logger::info("Model type: " + std::string(modelfamily::of(cfg.type).name));
        Logger::info("CPU threads: " + std::to_string(numThreads));
        // A stop asked during the load: before each session and each warm-up
        // (LoadStopped.hpp). `result` and what it holds are freed on the way out.
        const auto checkStop = [&](const std::string& next) {
            if (!stop.stop_requested()) return;
            Logger::info("Model load stopped before " + next + " (" + fmtMs(t0) + ")");
            throw LoadStopped();
        };
        ctx.session_opts.SetIntraOpNumThreads(numThreads);
        ctx.cpu_session_opts.SetIntraOpNumThreads(numThreads);

        // Where each session runs: decided here, once (ExecutionPlan.hpp).
        const bool providerLoaded = addBuildProvider(ctx.session_opts);
        ctx.plan = planExecution(kBuild, cfg.type, providerLoaded);
        ctx.textEncodersOnGpu = onGpu(ctx.plan.textEncoders);
        // True only when the UNet / VAE run on CUDA: the spatial sessions are then
        // warmed up at the real generation size. On CPU a full-size UNet forward
        // costs as much as a denoising step (far more in fp16), so it is not run.
        const bool gpuWarmup = ctx.plan.cudaSessions;

        // The CPU threads of a session on the card do little (shape nodes, the
        // copies) and by default wait spinning, a core each at full load while
        // the card works. Told to sleep instead. Only the sessions on the card:
        // cpu_session_opts runs whole models on the processor, where spinning
        // pays. Every session made from session_opts or a copy of it gets it.
        if (ctx.plan.cudaSessions) {
            ctx.session_opts.AddConfigEntry("session.intra_op.allow_spinning", "0");
            Logger::info("CUDA: the sessions' CPU threads do not spin");
        }
        // One pool of card memory for all the sessions of this model, as
        // PyTorch has one per card: what one session frees (the text encoders
        // once released, the decoder, the UNet between runs) the next one
        // takes, without going back to the driver. With a pool per session
        // (ONNX Runtime's default) each kept what it took and they took the
        // room from each other: decodes of 5 to 10 s, runs that spilled.
        // Every session on the card is made from ctx.session_opts or a copy of
        // it, so all of them use the pool. It lives as long as ctx.env, so as
        // long as this model is loaded.
        if (ctx.plan.cudaSessions) {
            try {
                Ort::MemoryInfo cudaMemory("Cuda", OrtArenaAllocator, 0, OrtMemTypeDefault);
                Ort::ArenaCfg   arena(0, -1, -1, -1);   // ONNX Runtime's defaults
                // ONNX Runtime has one env per process: the pool of a model
                // unloaded while another Ort::Env (an upscaler's, a detector's)
                // kept it alive would still be registered, and a second one
                // refused. Not registered: the call fails, nothing to do.
                try {
                    ctx.env.UnregisterAllocator(cudaMemory);
                } catch (const Ort::Exception&) {   // NOLINT(bugprone-empty-catch): none was registered, nothing to do
                }
                ctx.env.CreateAndRegisterAllocatorV2("CUDAExecutionProvider", cudaMemory, {}, arena);
                ctx.session_opts.AddConfigEntry("session.use_env_allocators", "1");
                ctx.sharedCudaPool = true;
                Logger::info("CUDA: one memory pool shared by the sessions");
            } catch (const Ort::Exception& e) {
                Logger::info(std::string("CUDA: a pool per session (the shared one could not be made: ")
                             + e.what() + ")");
            }
        }

        // ── The components and their files ────────────────────────────────────────
        // resolveBundle() verifies each .onnx file exists and detects whether a
        // .onnx.data companion is present.  It throws immediately on a missing
        // file — before any ORT session is created — with a clear error message.
        Logger::info("Resolving model bundles...");
        namespace fs = std::filesystem;
        const fs::path mdir(modelDir);
        const bool hasVaeEncoder = cfg.vaeEncoderAvailable && fs::exists(mdir / "vae_encoder.onnx");
        const std::vector<Component> components = componentsOf(cfg.type, ctx.plan, hasVaeEncoder);
        std::vector<OnnxModelBundle> bundles;
        bundles.reserve(components.size());
        for (const Component& c : components) bundles.push_back(resolveBundle(mdir / c.file).orThrow());
        for (const auto* p : {"vocab.json", "merges.txt"}) {
            const fs::path tok = resourceDir() / "models" / p;
            Logger::info((fs::exists(tok) ? "  [OK] " : "  [MISSING] ") + tok.string());
        }

        // Only one model is resident (ModelManager): drop the injectors of any
        // other model, with or without LoRAs this time.
        const fs::path folder = bundles.front().onnxPath.parent_path();
        std::erase_if(injectors, [&](const auto& e) {
            return fs::path(e.first).parent_path() != folder;
        });
        const ReleaseInjectorWeights releaseWeightsOnExit(injectors);

        if (loras.empty())
            Logger::info("No LoRA adapters — loading models directly from disk");
        else
            Logger::info("LoRA mode: " + std::to_string(loras.size()) + " adapter(s)");

        for (size_t i = 0; i < components.size(); ++i) {
            const Component& c = components[i];
            checkStop(c.label);
            try {
                c.session(ctx) = loadComponent(ctx, c, bundles[i], loras, stop, injectors);
            } catch (const LoadStopped&) {
                throw;
            } catch (const std::exception& e) {
                if (!c.canFail) throw;
                Logger::info(std::string(c.label) + " load failed — GPU fallback disabled: " + e.what());
            }
            // Each injector's weights go as soon as the last session of its file
            // is built, so the merged weights of two components are never held
            // together.
            const bool fileUsedLater = std::any_of(
                components.begin() + static_cast<std::ptrdiff_t>(i) + 1, components.end(),
                [&](const Component& next) { return std::string_view(next.file) == c.file; });
            if (!fileUsedLater)
                if (auto it = injectors.find(bundles[i].onnxPath.string()); it != injectors.end())
                    it->second.releaseWeights();
        }
        ctx.cpuFallbackAvailable = static_cast<OrtSession*>(ctx.unet.cpuCopy) != nullptr;

        logModelIO("text_encoder", ctx.textEncoder.session, ctx.allocator);
        logModelIO("unet",         ctx.unet.session,         ctx.allocator);
        logModelIO("vae_decoder",  ctx.vaeDecoder.session,  ctx.allocator);
        if (ctx.vaeEncoder)
            logModelIO("vae_encoder", ctx.vaeEncoder->session, ctx.allocator);
        if (cfg.type == ModelType::SDXL)
            logModelIO("text_encoder_2", ctx.textEncoder2.session, ctx.allocator);

        // Cache I/O names — GetInputNameAllocated returns a temporary, copy to std::string.
        ctx.textEncoder.input  = ctx.textEncoder.session.GetInputNameAllocated(0,  ctx.allocator).get();
        ctx.textEncoder.output = ctx.textEncoder.session.GetOutputNameAllocated(0, ctx.allocator).get();
        if (ctx.textEncoder.session.GetInputCount() > 1) {
            ctx.textEncoder.hasAttnMask = true;
            ctx.textEncoder.attnMask = ctx.textEncoder.session.GetInputNameAllocated(1, ctx.allocator).get();
            Logger::info("text_encoder: legacy attention_mask input (" + ctx.textEncoder.attnMask + "), fed with ones");
        }
        ctx.unet.latent  = ctx.unet.session.GetInputNameAllocated(0,  ctx.allocator).get();
        ctx.unet.timestep  = ctx.unet.session.GetInputNameAllocated(1,  ctx.allocator).get();
        ctx.unet.text  = ctx.unet.session.GetInputNameAllocated(2,  ctx.allocator).get();
        ctx.unet.output = ctx.unet.session.GetOutputNameAllocated(0, ctx.allocator).get();
        ctx.vaeDecoder.input    = ctx.vaeDecoder.session.GetInputNameAllocated(0,  ctx.allocator).get();
        ctx.vaeDecoder.output   = ctx.vaeDecoder.session.GetOutputNameAllocated(0, ctx.allocator).get();
        if (VaeEncoder* encoder = ctx.vaeEncoder ? &*ctx.vaeEncoder : nullptr) {
            encoder->input  = encoder->session.GetInputNameAllocated(0,  ctx.allocator).get();
            encoder->output = encoder->session.GetOutputNameAllocated(0, ctx.allocator).get();
            encoder->inputs = InputDtypes::of(encoder->session, ctx.allocator);
        }

        if (cfg.type == ModelType::SDXL) {
            ctx.textEncoder2.input  = ctx.textEncoder2.session.GetInputNameAllocated(0,  ctx.allocator).get();
            ctx.textEncoder2.output = ctx.textEncoder2.session.GetOutputNameAllocated(0, ctx.allocator).get();
            ctx.textEncoder2.pooled = ctx.textEncoder2.session.GetOutputNameAllocated(1, ctx.allocator).get();
            ctx.unet.pooledText   = ctx.unet.session.GetInputNameAllocated(3, ctx.allocator).get();
            ctx.unet.timeIds   = ctx.unet.session.GetInputNameAllocated(4, ctx.allocator).get();
            if (ctx.textEncoder2.session.GetInputCount() > 1) {
                ctx.textEncoder2.hasAttnMask = true;
                ctx.textEncoder2.attnMask = ctx.textEncoder2.session.GetInputNameAllocated(1, ctx.allocator).get();
                Logger::info("text_encoder_2: legacy attention_mask input (" + ctx.textEncoder2.attnMask + "), fed with ones");
            }
        }

        // The float type of each input, read from the sessions (never assumed).
        ctx.unet.inputs       = InputDtypes::of(ctx.unet.session, ctx.allocator);
        ctx.vaeDecoder.inputs = InputDtypes::of(ctx.vaeDecoder.session, ctx.allocator);

        // Text length of the UNet (input 2: [batch, length, dim]): free when it
        // was freed above or exported so.
        {
            const auto textShape = ctx.unet.session.GetInputTypeInfo(2).GetTensorTypeAndShapeInfo().GetShape();
            ctx.unetTextLengthFree = textShape.size() == 3 && textShape[1] < 0;
            // The CPU fallback session runs the same inputs: both must take them.
            if (ctx.cpuFallbackAvailable) {
                const auto cpuShape = ctx.unet.cpuCopy.GetInputTypeInfo(2).GetTensorTypeAndShapeInfo().GetShape();
                ctx.unetTextLengthFree = ctx.unetTextLengthFree && cpuShape.size() == 3 && cpuShape[1] < 0;
            }
        }
        Logger::info("UNet text length : " + std::string(ctx.unetTextLengthFree
            ? "free (prompts of up to " + std::to_string(prompt_chunks::kMaxChunks) + " chunks)"
            : "77 (one chunk)"));
        // ControlNet inputs of the UNet: they have a default, so ONNX Runtime
        // lists them with the initializers that can be overridden, not the inputs.
        {
            const auto controlInputs = [](Ort::Session& unet, Ort::AllocatorWithDefaultOptions& alloc) {
                int down = 0;
                bool mid = false;
                const std::string prefix = controlDownInputName(0).substr(0, controlDownInputName(0).size() - 1);
                const size_t n = unet.GetOverridableInitializerCount();
                for (size_t i = 0; i < n; ++i) {
                    const std::string name = unet.GetOverridableInitializerNameAllocated(i, alloc).get();
                    if (name == kControlMidInputName) mid = true;
                    else if (name.compare(0, prefix.size(), prefix) == 0) ++down;
                }
                return mid ? down : 0;
            };
            ctx.unetControlResiduals = controlInputs(ctx.unet.session, ctx.allocator);
            // The CPU fallback session runs the same inputs: both must take them.
            if (ctx.cpuFallbackAvailable
                && controlInputs(ctx.unet.cpuCopy, ctx.allocator) != ctx.unetControlResiduals)
                ctx.unetControlResiduals = 0;
        }
        Logger::info("UNet ControlNet  : " + (ctx.unetControlResiduals > 0
            ? std::to_string(ctx.unetControlResiduals) + " + 1 inputs"
            : std::string("no inputs")));
        Logger::info("UNet input dtype : " + std::string(ctx.unet.inputs.label(ctx.unet.latent)));
        Logger::info("VAE  input dtype : " + std::string(ctx.vaeDecoder.inputs.label(ctx.vaeDecoder.input)));
        Logger::info("VAE encoder      : " + std::string(ctx.vaeEncoder
            ? ctx.vaeEncoder->inputs.label(ctx.vaeEncoder->input)
            : "not loaded"));
        Logger::info("Latent shape     : [1, 4, " + std::to_string(latent_h) + ", " + std::to_string(latent_w) + "]");
        // What was loaded, not what the build can do.
        Logger::info("Session EP       : " + describe(ctx.plan, kBuild, providerLoaded));

        // Warmup: trigger ORT JIT compilation before first real inference.
        checkStop("the warm-up");
        Logger::info("Warming up sessions...");
        warmupSession("text_encoder", ctx.textEncoder.session,   ctx.memory_info, ctx.allocator);
        checkStop("the unet warm-up");
        if (gpuWarmup)
            warmupSession("unet",     ctx.unet.session,            ctx.memory_info, ctx.allocator, latent_h, latent_w);
        else
            Logger::info("unet warmup not run (no CUDA session)");
        checkStop("the vae_decoder warm-up");
        warmupSession("vae_decoder",  ctx.vaeDecoder.session,     ctx.memory_info, ctx.allocator);
        if (ctx.vaeEncoder && gpuWarmup) {
            checkStop("the vae_encoder warm-up");
            warmupSession("vae_encoder", ctx.vaeEncoder->session, ctx.memory_info, ctx.allocator,
                          cfg.image_h, cfg.image_w);
        }
        if (cfg.type == ModelType::SDXL) {
            checkStop("the text_encoder_2 warm-up");
            warmupSession("text_encoder_2", ctx.textEncoder2.session, ctx.memory_info, ctx.allocator);
        }

        Logger::info("All models loaded in " + fmtMs(t0));
        Logger::info("=================");
        return result;
    }

    // ── Text encoders released for a run, loaded again for the next ──────────

    void releaseTextEncoders(GenerationContext& ctx) {
        if (ctx.textEncodersReleased) return;
        ctx.textEncoder.session   = Ort::Session(nullptr);
        ctx.textEncoder2.session = Ort::Session(nullptr);
        ctx.textEncodersReleased = true;
        Logger::info("Text encoders released (their room on the card goes to the steps and the decode)");
    }

    void reloadTextEncoders(GenerationContext& ctx, const ModelConfig& cfg,
                            const std::string& modelDir, const std::vector<LoraEntry>& loras,
                            LoraInjectors& injectors, std::stop_token stop) {
        if (!ctx.textEncodersReleased) return;
        namespace fs = std::filesystem;
        const auto t0 = Clock::now();
        // Each encoder as loadModels() loads it (loadComponent): on the plan's
        // device, with the LoRAs of this model merged in, or from the file when
        // there are none or none matches. Stopped part-way, the encoders stay
        // marked released: the next run loads both again.
        const ReleaseInjectorWeights releaseWeightsOnExit(injectors);
        const fs::path dir(modelDir);
        for (const Component& c : componentsOf(cfg.type, ctx.plan, /*vaeEncoder=*/false)) {
            if (c.lora != LoraComponent::TextEncoder && c.lora != LoraComponent::TextEncoder2) continue;
            if (stop.stop_requested()) {
                Logger::info("Text encoders: reload stopped before " + std::string(c.label));
                throw LoadStopped();
            }
            const OnnxModelBundle bundle = resolveBundle(dir / c.file).orThrow();
            c.session(ctx) = loadComponent(ctx, c, bundle, loras, stop, injectors);
            // Its merged weights go before the next encoder's are made.
            if (auto it = injectors.find(bundle.onnxPath.string()); it != injectors.end())
                it->second.releaseWeights();
        }
        ctx.textEncodersReleased = false;
        Logger::info("Text encoders loaded again in " + fmtMs(t0));
    }

}
