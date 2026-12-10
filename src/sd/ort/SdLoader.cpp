#include "SdLoader.hpp"
#include "SdTiming.hpp"
#include "../core/SdSafetensors.hpp"
#include "../core/SdOnnxPatcher.hpp"
#include "LoadStopped.hpp"
#include "LoraInjector.hpp"
#include "../core/OnnxTextLength.hpp"
#include "../core/OnnxControlInputs.hpp"
#include "../../prompt/PromptChunks.hpp"
#include <iterator>
#include <optional>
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
    // Persistent per-component LoRA injectors keyed by .onnx path.
    // Survives across loadModels() calls so the ONNX metadata is parsed once
    // per model. The weights are NOT kept: each load releases them when its
    // sessions are built, and the injectors of other models are dropped.
    static std::unordered_map<std::string, LoraInjector> s_injectors;

    void dropLoraInjectors() { s_injectors.clear(); }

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

    // ── Session loading ───────────────────────────────────────────────────────────

    ModelInstance loadModels(const ModelConfig&            cfg,
                             const std::string&            modelDir,
                             const std::vector<LoraEntry>& loras,
                             std::stop_token               stop) {
        const int latent_w = cfg.image_w / 8;
        const int latent_h = cfg.image_h / 8;
        auto t0 = Clock::now();
        ModelInstance result;
        GenerationContext& ctx = result.ctx;
        ctx.model_type = cfg.type;
        ctx.vaeScalingFactor = cfg.vae_scaling_factor;
        const int numThreads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
        Logger::info("=== loadModels ===");
        Logger::info("Model dir: " + modelDir);
        Logger::info("Model type: " + std::string(cfg.type == ModelType::SDXL ? "SDXL" : "SD 1.5"));
        Logger::info("CPU threads: " + std::to_string(numThreads));
        // A stop asked during the load: before each session and each warm-up
        // (LoadStopped.hpp). `result` and what it holds are freed on the way out.
        const auto checkStop = [&](const std::string& next) {
            if (!stop.stop_requested()) return;
            Logger::info("Model load stopped before " + next + " (" + fmtMs(t0) + ")");
            throw LoadStopped();
        };
        // True only when the UNet / VAE run on CUDA: the spatial sessions are then
        // warmed up at the real generation size. On CPU a full-size UNet forward
        // costs as much as a denoising step (far more in fp16), so it is not run.
        bool gpuWarmup = false;
        ctx.session_opts.SetIntraOpNumThreads(numThreads);
        ctx.cpu_session_opts.SetIntraOpNumThreads(numThreads);

#if defined(USE_DML)
        try {
            // DML requires these flags to avoid E_INVALIDARG on reshape nodes.
            // ORT_ENABLE_BASIC prevents graph-level rewrites that produce Reshape
            // patterns DML can't execute; DisableMemPattern + ORT_SEQUENTIAL stop
            // dynamic memory reuse patterns that also trigger the same error.
            ctx.session_opts.SetGraphOptimizationLevel(ORT_ENABLE_BASIC);
            ctx.session_opts.DisableMemPattern();
            ctx.session_opts.SetExecutionMode(ORT_SEQUENTIAL);
            Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_DML(ctx.session_opts, 0));
            Logger::info("EP: DirectML (unet=GPU, vae=CPU, text_encoders=CPU)");
        } catch (const Ort::Exception& e) {
            Logger::info(std::string("DirectML EP unavailable, falling back to CPU: ") + e.what());
        }
#elif defined(USE_CUDA)
        try {
            OrtCUDAProviderOptions cuda_options;
            ctx.session_opts.AppendExecutionProvider_CUDA(cuda_options);
            gpuWarmup = true;
            Logger::info("EP: CUDA (unet=GPU, vae=GPU, text_encoders=GPU)");
        } catch (const Ort::Exception& e) {
            // An error, not a note: the app then runs every model on the CPU,
            // about twenty times slower, and nothing else tells the user why
            // (QA pass 24: a CUDA runtime too old for the provider).
            Logger::error(std::string("CUDA EP unavailable, falling back to CPU "
                                      "(check the CUDA Toolkit and cuDNN this build needs): ") + e.what());
        }
        // The CPU threads of a session on the card do little (shape nodes, the
        // copies) and by default wait spinning, a core each at full load while
        // the card works. Told to sleep instead. Only the sessions on the card:
        // cpu_session_opts runs whole models on the processor, where spinning
        // pays. Every session made from session_opts or a copy of it gets it.
        if (gpuWarmup) {
            ctx.session_opts.AddConfigEntry("session.intra_op.allow_spinning", "0");
            Logger::info("CUDA: the sessions' CPU threads do not spin");
        }
        // One pool of card memory for all the sessions of this model, as
        // PyTorch has one per card: what one session frees (the text encoders
        // once released, the decoder, the UNet between runs) the next one
        // takes, without going back to the driver. With a pool per session
        // (ONNX Runtime's default) each kept what it took and they took the
        // room from each other: decodes of 5 to 10 s, runs that spilled.
        //Every
        // session below is made from ctx.session_opts or a copy of it, so all
        // of them use the pool. It lives as long as ctx.env, so as long as
        // this model is loaded.
        if (gpuWarmup) {
            try {
                Ort::MemoryInfo cudaMemory("Cuda", OrtArenaAllocator, 0, OrtMemTypeDefault);
                Ort::ArenaCfg   arena(0, -1, -1, -1);   // ONNX Runtime's defaults
                // ONNX Runtime has one env per process: the pool of a model
                // unloaded while another Ort::Env (an upscaler's, a detector's)
                // kept it alive would still be registered, and a second one
                // refused. Not registered: the call fails, nothing to do.
                try {
                    ctx.env.UnregisterAllocator(cudaMemory);
                } catch (const Ort::Exception&) {   // NOLINT(bugprone-empty-catch)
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
#else
        Logger::info("EP: CPU");
#endif

        // ── Resolve model bundles ─────────────────────────────────────────────────
        // resolveBundle() verifies each .onnx file exists and detects whether a
        // .onnx.data companion is present.  It throws immediately on a missing
        // file — before any ORT session is created — with a clear error message.
        Logger::info("Resolving model bundles...");
        namespace fs = std::filesystem;
        const fs::path mdir(modelDir);
        auto teBundle   = resolveBundle(mdir / "text_encoder.onnx");
        auto unetBundle = resolveBundle(mdir / "unet.onnx");
        auto vaeBundle  = resolveBundle(mdir / "vae_decoder.onnx");
        const bool hasVaeEncoder = cfg.vaeEncoderAvailable && fs::exists(mdir / "vae_encoder.onnx");
        for (const auto* p : {"vocab.json", "merges.txt"}) {
            const fs::path tok = resourceDir() / "models" / p;
            Logger::info((fs::exists(tok) ? "  [OK] " : "  [MISSING] ") + tok.string());
        }
        // text_encoder_2 (SDXL only) is resolved at the point of use below.

        // ── Session loader helper ─────────────────────────────────────────────────
        // Takes a filesystem::path so the same code works on Linux (char) and
        // Windows (wchar_t) — path::c_str() returns the native character type
        // which matches ORT's ORTCHAR_T overload on both platforms.
        auto loadSession = [&](const char* label,
                               const fs::path& fspath,
                               Ort::SessionOptions& opts) {
            checkStop(label);
            Logger::info("Loading " + std::string(label) + "...");
            auto ts = Clock::now();
            Ort::Session s(ctx.env, fspath.c_str(), opts);
            Logger::info("  " + std::string(label) + " loaded in " + fmtMs(ts));
            return s;
        };

        // ── UNet session: the graph edited in memory ──────────────────────────────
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
        // prompts of one chunk and runs without ControlNet. `optsAreOwn`: `opts`
        // is the caller's private clone (the LoRA path: it carries the
        // overrides, which must reach the session), so the entry is added to
        // it; shared options are cloned first.
        auto loadUnetSession = [&](const char* label, const OnnxModelBundle& bundle,
                                   Ort::SessionOptions& opts, bool optsAreOwn = false) -> Ort::Session {
            checkStop(label);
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
                    Ort::Session s(ctx.env, bytes.data(), bytes.size(), own);
                    Logger::info("  " + std::string(label) + " loaded in " + fmtMs(ts));
                    return s;
                }
            } catch (const std::exception& e) {
                Logger::info(std::string("  ") + label + ": not loaded with the edited graph ("
                             + e.what() + "), loading the file as it is");
            }
            return loadSession(label, bundle.onnxPath, opts);
        };

        // ── Execution-provider session-option routing ─────────────────────────────
        // DML: SDXL UNet falls back to CPU (unsupported Reshape nodes at runtime).
        //      VAE and text encoders always use CPU under DML.
        // CUDA: all models on GPU.
        // CPU: UNet uses session_opts (no EP), aux models use cpu_session_opts.
        // The text encoders are on the card only where they are loaded with the
        // CUDA options below and CUDA was there (gpuWarmup is only set then).
        ctx.textEncodersOnGpu = gpuWarmup;
#ifdef USE_DML
        auto& unetOpts = (cfg.type == ModelType::SDXL) ? ctx.cpu_session_opts : ctx.session_opts;
        auto& auxOpts  = ctx.cpu_session_opts;
#elif defined(USE_CUDA)
        auto& unetOpts = ctx.session_opts;
        auto& auxOpts  = ctx.session_opts;
#else
        auto& unetOpts = ctx.session_opts;
        auto& auxOpts  = ctx.cpu_session_opts;
#endif

        if (loras.empty()) {
            // ── No-LoRA path ──────────────────────────────────────────────────────
            // Load directly from the .onnx path so ORT can memory-map the file and
            // automatically resolve any .onnx.data companion from the same directory.
            // No bytes are buffered in our process for this path.
            Logger::info("No LoRA adapters — loading models directly from disk");

            ctx.text_encoder = loadSession("text_encoder", teBundle.onnxPath,  auxOpts);
            ctx.unet         = loadUnetSession("unet", unetBundle, unetOpts);

            // cpu_unet is the DML GPU→CPU fallback.  Skip under CUDA: loading a
            // second copy of a multi-GB UNet would OOM.  For DML/CPU builds, wrap
            // in try-catch so a low-RAM machine degrades gracefully.
#ifndef USE_CUDA
            try {
                ctx.cpu_unet = loadUnetSession("cpu_unet", unetBundle, ctx.cpu_session_opts);
                ctx.cpuFallbackAvailable = true;
            } catch (const LoadStopped&) {
                throw;
            } catch (const std::exception& e) {
                Logger::info(std::string("cpu_unet load failed — GPU fallback disabled: ") + e.what());
            }
#endif
            ctx.vae_decoder = loadSession("vae_decoder", vaeBundle.onnxPath, auxOpts);
            if (hasVaeEncoder) {
                auto vaeEncBundle = resolveBundle(mdir / "vae_encoder.onnx");
                ctx.vae_encoder = loadSession("vae_encoder", vaeEncBundle.onnxPath, auxOpts);
                ctx.vaeEncoderAvailable = true;
            }

            if (cfg.type == ModelType::SDXL) {
                auto te2Bundle = resolveBundle(mdir / "text_encoder_2.onnx");
                ctx.text_encoder_2 = loadSession("text_encoder_2", te2Bundle.onnxPath, auxOpts);
            }

        } else {
            // ── LoRA path ─────────────────────────────────────────────────────────
            // Uses ORT-native external data loading + AddExternalInitializers.
            //
            // For each LoRA-capable component:
            //   1. LoraInjector::loadModelMetadata() — parse .onnx for initializer metadata
            //   2. LoraInjector::applyLoras()        — load base weights from companion
            //        <stem>_weights.safetensors, compute W_merged = W_base + Σ deltas,
            //        validate, inject via AddExternalInitializers, return backing store
            //   3. Ort::Session(env, path, cloned)   — ORT loads non-patched weights natively
            //   4. backing store (LoraOverrides) destroyed after session is constructed
            Logger::info("LoRA mode: " + std::to_string(loras.size()) + " adapter(s)");

            // Helper: companion weights file path for a given .onnx bundle.
            auto weightsPath = [](const OnnxModelBundle& b) -> std::string {
                return (b.onnxPath.parent_path()
                        / (b.onnxPath.stem().string() + "_weights.safetensors"))
                       .string();
            };

            // Helper: apply LoRA injection and create session.
            // If no overrides matched (missing companion file, no LoRA keys for this
            // component, etc.) falls back to plain loadSession — same result, no injection.
            auto makeLoraSession = [&](const char*            label,
                                       const OnnxModelBundle& bundle,
                                       LoraInjector&          injector,
                                       LoraComponent          component,
                                       Ort::SessionOptions&   baseOpts) -> Ort::Session {
                checkStop(label);
                Logger::info("  Preparing " + std::string(label) + " with LoRA...");

                Ort::SessionOptions cloned   = baseOpts.Clone();
                LoraOverrides       overrides =
                    injector.applyLoras(cloned, weightsPath(bundle), loras, component, stop);

                const bool isUnet = component == LoraComponent::Unet;
                if (overrides.empty()) {
                    Logger::info("  No LoRA matches for " + std::string(label)
                                 + " — loading from path");
                    return isUnet ? loadUnetSession(label, bundle, baseOpts)
                                  : loadSession(label, bundle.onnxPath, baseOpts);
                }

                // overrides (backing buffers) must stay alive until session is constructed.
                if (isUnet) return loadUnetSession(label, bundle, cloned, /*optsAreOwn=*/true);
                auto ts = Clock::now();
                Ort::Session s(ctx.env, bundle.onnxPath.c_str(), cloned);
                Logger::info("  " + std::string(label) + " loaded in " + fmtMs(ts));
                return s;
            };

            // Only one model is resident (ModelManager): drop the injectors of
            // any other model.
            std::erase_if(s_injectors, [&](const auto& e) {
                return std::filesystem::path(e.first).parent_path() != teBundle.onnxPath.parent_path();
            });
            // Whatever happens below (a session that fails to load included),
            // no injector keeps its weights past this load.
            struct ReleaseWeightsOnExit {
                ~ReleaseWeightsOnExit() {
                    for (auto& [path, injector] : s_injectors) injector.releaseWeights();
                }
            } releaseWeightsOnExit;

            // Instantiate one injector per component (owns the ONNX metadata).
            LoraInjector& teInjector   = s_injectors[teBundle.onnxPath.string()];
            LoraInjector& unetInjector = s_injectors[unetBundle.onnxPath.string()];
            teInjector.loadModelMetadata(teBundle.onnxPath.string());    // idempotent
            unetInjector.loadModelMetadata(unetBundle.onnxPath.string()); // idempotent

            // Each injector is released as soon as its last session is built, so
            // the base weights of two components are never held together.
            ctx.text_encoder = makeLoraSession("text_encoder", teBundle, teInjector,
                                               LoraComponent::TextEncoder, auxOpts);
            teInjector.releaseWeights();
            ctx.unet         = makeLoraSession("unet", unetBundle, unetInjector,
                                               LoraComponent::Unet, unetOpts);
#ifndef USE_CUDA
            try {
                // cpu_unet reuses unetInjector — second call is a cache hit.
                ctx.cpu_unet = makeLoraSession("cpu_unet", unetBundle, unetInjector,
                                               LoraComponent::Unet, ctx.cpu_session_opts);
                ctx.cpuFallbackAvailable = true;
            } catch (const LoadStopped&) {
                throw;
            } catch (const std::exception& e) {
                Logger::info(std::string("cpu_unet load failed — GPU fallback disabled: ")
                             + e.what());
            }
#endif
            unetInjector.releaseWeights();
            // VAE has no LoRA layers in any known kohya adapter — load natively.
            ctx.vae_decoder = loadSession("vae_decoder", vaeBundle.onnxPath, auxOpts);
            if (hasVaeEncoder) {
                auto vaeEncBundle = resolveBundle(mdir / "vae_encoder.onnx");
                ctx.vae_encoder = loadSession("vae_encoder", vaeEncBundle.onnxPath, auxOpts);
                ctx.vaeEncoderAvailable = true;
            }

            if (cfg.type == ModelType::SDXL) {
                auto te2Bundle = resolveBundle(mdir / "text_encoder_2.onnx");
                LoraInjector& te2Injector = s_injectors[te2Bundle.onnxPath.string()];
                te2Injector.loadModelMetadata(te2Bundle.onnxPath.string());
                ctx.text_encoder_2 = makeLoraSession("text_encoder_2", te2Bundle, te2Injector,
                                                      LoraComponent::TextEncoder2, auxOpts);
            }
        }

        logModelIO("text_encoder", ctx.text_encoder, ctx.allocator);
        logModelIO("unet",         ctx.unet,         ctx.allocator);
        logModelIO("vae_decoder",  ctx.vae_decoder,  ctx.allocator);
        if (ctx.vaeEncoderAvailable)
            logModelIO("vae_encoder", ctx.vae_encoder, ctx.allocator);
        if (cfg.type == ModelType::SDXL)
            logModelIO("text_encoder_2", ctx.text_encoder_2, ctx.allocator);

        // Cache I/O names — GetInputNameAllocated returns a temporary, copy to std::string.
        ctx.te_input  = ctx.text_encoder.GetInputNameAllocated(0,  ctx.allocator).get();
        ctx.te_output = ctx.text_encoder.GetOutputNameAllocated(0, ctx.allocator).get();
        if (ctx.text_encoder.GetInputCount() > 1) {
            ctx.te_has_attn_mask = true;
            ctx.te_attn_mask = ctx.text_encoder.GetInputNameAllocated(1, ctx.allocator).get();
            Logger::info("text_encoder: legacy attention_mask input (" + ctx.te_attn_mask + "), fed with ones");
        }
        ctx.unet_in0  = ctx.unet.GetInputNameAllocated(0,  ctx.allocator).get();
        ctx.unet_in1  = ctx.unet.GetInputNameAllocated(1,  ctx.allocator).get();
        ctx.unet_in2  = ctx.unet.GetInputNameAllocated(2,  ctx.allocator).get();
        ctx.unet_out0 = ctx.unet.GetOutputNameAllocated(0, ctx.allocator).get();
        ctx.vae_in    = ctx.vae_decoder.GetInputNameAllocated(0,  ctx.allocator).get();
        ctx.vae_out   = ctx.vae_decoder.GetOutputNameAllocated(0, ctx.allocator).get();
        if (ctx.vaeEncoderAvailable) {
            ctx.vae_enc_in  = ctx.vae_encoder.GetInputNameAllocated(0,  ctx.allocator).get();
            ctx.vae_enc_out = ctx.vae_encoder.GetOutputNameAllocated(0, ctx.allocator).get();
        }

        if (cfg.type == ModelType::SDXL) {
            ctx.te2_input  = ctx.text_encoder_2.GetInputNameAllocated(0,  ctx.allocator).get();
            ctx.te2_output = ctx.text_encoder_2.GetOutputNameAllocated(0, ctx.allocator).get();
            ctx.te2_pooled = ctx.text_encoder_2.GetOutputNameAllocated(1, ctx.allocator).get();
            ctx.unet_in3   = ctx.unet.GetInputNameAllocated(3, ctx.allocator).get();
            ctx.unet_in4   = ctx.unet.GetInputNameAllocated(4, ctx.allocator).get();
            if (ctx.text_encoder_2.GetInputCount() > 1) {
                ctx.te2_has_attn_mask = true;
                ctx.te2_attn_mask = ctx.text_encoder_2.GetInputNameAllocated(1, ctx.allocator).get();
                Logger::info("text_encoder_2: legacy attention_mask input (" + ctx.te2_attn_mask + "), fed with ones");
            }
        }

        ctx.unetExpectsFp32 =
            (ctx.unet.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetElementType()
             == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
        ctx.vaeExpectsFp32 =
            (ctx.vae_decoder.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetElementType()
             == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
        if (ctx.vaeEncoderAvailable) {
            ctx.vaeEncoderExpectsFp32 =
                (ctx.vae_encoder.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetElementType()
                 == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
        }

        // Text length of the UNet (input 2: [batch, length, dim]): free when it
        // was freed above or exported so.
        {
            const auto textShape = ctx.unet.GetInputTypeInfo(2).GetTensorTypeAndShapeInfo().GetShape();
            ctx.unetTextLengthFree = textShape.size() == 3 && textShape[1] < 0;
#ifndef USE_CUDA
            // The CPU fallback session runs the same inputs: both must take them.
            if (ctx.cpuFallbackAvailable) {
                const auto cpuShape = ctx.cpu_unet.GetInputTypeInfo(2).GetTensorTypeAndShapeInfo().GetShape();
                ctx.unetTextLengthFree = ctx.unetTextLengthFree && cpuShape.size() == 3 && cpuShape[1] < 0;
            }
#endif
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
            ctx.unetControlResiduals = controlInputs(ctx.unet, ctx.allocator);
#ifndef USE_CUDA
            // The CPU fallback session runs the same inputs: both must take them.
            if (ctx.cpuFallbackAvailable
                && controlInputs(ctx.cpu_unet, ctx.allocator) != ctx.unetControlResiduals)
                ctx.unetControlResiduals = 0;
#endif
        }
        Logger::info("UNet ControlNet  : " + (ctx.unetControlResiduals > 0
            ? std::to_string(ctx.unetControlResiduals) + " + 1 inputs"
            : std::string("no inputs")));
        Logger::info("UNet input dtype : " + std::string(ctx.unetExpectsFp32 ? "float32" : "float16"));
        Logger::info("VAE  input dtype : " + std::string(ctx.vaeExpectsFp32  ? "float32" : "float16"));
        Logger::info("VAE encoder      : " + std::string(ctx.vaeEncoderAvailable
            ? (ctx.vaeEncoderExpectsFp32 ? "float32" : "float16")
            : "not loaded"));
        Logger::info("Latent shape     : [1, 4, " + std::to_string(latent_h) + ", " + std::to_string(latent_w) + "]");
#ifdef USE_CUDA
        // What was loaded, not what the build can do: gpuWarmup is only set
        // once the CUDA provider was added to the session options.
        Logger::info(gpuWarmup
            ? "Session EP       : text_encoder=CUDA  unet=CUDA  vae=CUDA"
            : "Session EP       : CPU (the CUDA provider did not load)");
#elif defined(USE_DML)
        Logger::info("Session EP       : text_encoder=CPU  unet="
                     + std::string((cfg.type == ModelType::SDXL) ? "CPU" : "DML") + "  vae=CPU");
#else
        Logger::info("Session EP       : CPU");
#endif

        // Warmup: trigger ORT JIT compilation before first real inference.
        checkStop("the warm-up");
        Logger::info("Warming up sessions...");
        warmupSession("text_encoder", ctx.text_encoder,   ctx.memory_info, ctx.allocator);
        checkStop("the unet warm-up");
        if (gpuWarmup)
            warmupSession("unet",     ctx.unet,            ctx.memory_info, ctx.allocator, latent_h, latent_w);
        else
            Logger::info("unet warmup not run (no CUDA session)");
        checkStop("the vae_decoder warm-up");
        warmupSession("vae_decoder",  ctx.vae_decoder,     ctx.memory_info, ctx.allocator);
        if (ctx.vaeEncoderAvailable && gpuWarmup) {
            checkStop("the vae_encoder warm-up");
            warmupSession("vae_encoder", ctx.vae_encoder,  ctx.memory_info, ctx.allocator,
                          cfg.image_h, cfg.image_w);
        }
        if (cfg.type == ModelType::SDXL) {
            checkStop("the text_encoder_2 warm-up");
            warmupSession("text_encoder_2", ctx.text_encoder_2, ctx.memory_info, ctx.allocator);
        }

        Logger::info("All models loaded in " + fmtMs(t0));
        Logger::info("=================");
        return result;
    }

    // ── Text encoders released for a run, loaded again for the next ──────────
    // The options the text encoders are loaded with, as in loadModels().
    static Ort::SessionOptions& auxSessionOptions(GenerationContext& ctx) {
#if defined(USE_CUDA) && !defined(USE_DML)
        return ctx.session_opts;
#else
        return ctx.cpu_session_opts;
#endif
    }

    void releaseTextEncoders(GenerationContext& ctx) {
        if (ctx.textEncodersReleased) return;
        ctx.text_encoder   = Ort::Session(nullptr);
        ctx.text_encoder_2 = Ort::Session(nullptr);
        ctx.textEncodersReleased = true;
        Logger::info("Text encoders released (their room on the card goes to the steps and the decode)");
    }

    void reloadTextEncoders(GenerationContext& ctx, const ModelConfig& cfg,
                            const std::string& modelDir, const std::vector<LoraEntry>& loras,
                            std::stop_token stop) {
        if (!ctx.textEncodersReleased) return;
        namespace fs = std::filesystem;
        const auto t0 = Clock::now();
        Ort::SessionOptions& aux = auxSessionOptions(ctx);
        // One encoder: with the LoRAs of this model merged in, as loadModels()
        // does it, or from the file when there are none or none matches.
        // Stopped part-way, the encoders stay marked released: the next run
        // loads both again.
        const auto load = [&](const char* label, const fs::path& onnx, LoraComponent component) {
            if (stop.stop_requested()) {
                Logger::info("Text encoders: reload stopped before " + std::string(label));
                throw LoadStopped();
            }
            Logger::info("Loading " + std::string(label) + " again...");
            if (!loras.empty()) {
                LoraInjector& injector = s_injectors[onnx.string()];
                injector.loadModelMetadata(onnx.string());   // idempotent
                struct Release {
                    LoraInjector& i;
                    ~Release() { i.releaseWeights(); }
                } release{injector};
                const std::string weights =
                    (onnx.parent_path() / (onnx.stem().string() + "_weights.safetensors")).string();
                Ort::SessionOptions cloned    = aux.Clone();
                LoraOverrides       overrides = injector.applyLoras(cloned, weights, loras, component, stop);
                // The overrides stay alive until the session is constructed.
                if (!overrides.empty()) return Ort::Session(ctx.env, onnx.c_str(), cloned);
            }
            return Ort::Session(ctx.env, onnx.c_str(), aux);
        };
        const fs::path dir(modelDir);
        ctx.text_encoder = load("text_encoder", resolveBundle(dir / "text_encoder.onnx").onnxPath,
                                LoraComponent::TextEncoder);
        if (cfg.type == ModelType::SDXL)
            ctx.text_encoder_2 = load("text_encoder_2",
                                      resolveBundle(dir / "text_encoder_2.onnx").onnxPath,
                                      LoraComponent::TextEncoder2);
        ctx.textEncodersReleased = false;
        Logger::info("Text encoders loaded again in " + fmtMs(t0));
    }

}
