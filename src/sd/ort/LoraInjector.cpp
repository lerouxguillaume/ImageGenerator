// LoraInjector.cpp — production-safe LoRA injection via AddExternalInitializers.
//
// Base weights are read from a companion <stem>_weights.safetensors file
// written by the export script. It holds the linear weights; a layer that is
// not in it (the convolutions a LoCon patches) is read from the model's own
// data file, at the byte range the .onnx records for that initializer.
//
// The merge goes target tensor by target tensor: its base weight is read, the
// changes of every adapter are added in the order given, and it is narrowed to
// the model's type before the next one is read. The base weights are never all
// in memory (an SDXL UNet's are about 9 GB once widened to float32): what a
// merge holds is its result, one tensor being worked on, and the adapters'
// layers for this component.
//
// Cache design:
//   On a cache miss:  run the merge + store CachedTensors.
//   On a cache hit:   hand out the same CachedTensors again.
//   releaseWeights(): the CachedTensors are freed once the model's sessions are
//                     built — nothing but the ONNX metadata is kept between
//                     loads.
//
//   The merged tensors exist once: the Ort::Values of a LoraOverrides point
//   into the cached buffers, and the LoraOverrides shares their ownership. It
//   is handed out inside a PatchedOptions, with the options that point into
//   it, so it lives until the session built from them is (ORT holds pointers
//   into the tensors until then). While an SDXL UNet session is built that is about
//   4.5 GB; with the base weights and a copy for the overrides it was about
//   18 GB, on top of what ORT allocates.
#include "LoraInjector.hpp"
#include "LoadStopped.hpp"
#include "../../failure/Failure.hpp"
#include "../core/ParallelFor.hpp"
#include "../core/SdLoraMatch.hpp"
#include "../core/SdSafetensors.hpp"
#include "../../managers/Logger.hpp"
#include <atomic>
#include <cmath>
#include <filesystem>
#include <stdexcept>

namespace sd {

// ── LoraOverrides ─────────────────────────────────────────────────────────────

LoraOverrides::LoraOverrides()
    : memInfo(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault))
{}

// ── FNV-1a hash (self-contained, no third-party dependency) ──────────────────

static size_t fnv1a(const std::string& s, size_t seed = 14695981039346656037ULL) {
    size_t h = seed;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}

// ── LoraInjector implementation ───────────────────────────────────────────────

void LoraInjector::loadModelMetadata(const std::string& onnxPath) {
    if (onnxPath_ == onnxPath) return;  // idempotent

    namespace fs = std::filesystem;
    Logger::info("LoraInjector: loading metadata from "
                 + fs::path(onnxPath).filename().string());

    const OnnxModelBundle bundle = resolveBundle(onnxPath).orThrow();
    extIndex_       = parseExternalIndex(bundle).orThrow();
    extSuffixIndex_ = buildExternalSuffixIndex(extIndex_);
    onnxPath_       = onnxPath;

    Logger::info("LoraInjector: " + std::to_string(extIndex_.size())
                 + " external initializer(s) indexed");
}

// A LoRA file that cannot be read is never left out: the run without it is
// another image (audit X5).
[[noreturn]] static void throwUnreadableLora(const std::string& path, const std::string& what) {
    throw failure::Error(failure::input(
        "The LoRA file " + std::filesystem::path(path).filename().string() + " could not be read.", what));
}

// Whether one of the LoRAs has a tensor for this component: only then is the
// component's companion file needed.
static bool anyTensorFor(const std::vector<LoraEntry>& loras, LoraComponent component) {
    for (const auto& lo : loras) {
        try {
            const SafetensorsFile file(lo.path);
            for (const auto& [name, entry] : file.entries())
                if (loraKeyComponent(name) == component) return true;
        } catch (const std::exception& e) {
            throwUnreadableLora(lo.path, e.what());
        }
    }
    return false;
}

// The companion file, opened and its header checked; nullopt, with the reason
// in `why` and in the log, when it is absent or not readable. The caller
// decides: an error when a LoRA has tensors for this component (applyLoras).
static std::optional<SafetensorsFile> openCompanion(const std::string& weightsPath, std::string& why) {
    namespace fs = std::filesystem;
    if (!fs::exists(weightsPath)) {
        Logger::info("LoraInjector: companion weights file not found: "
                     + weightsPath
                     + "\n  Re-export with the project scripts to generate it.");
        why = "the file is not there";
        return std::nullopt;
    }
    try {
        std::optional<SafetensorsFile> file(std::in_place, weightsPath);
        Logger::info("LoraInjector: base weights from "
                     + fs::path(weightsPath).filename().string() + " ("
                     + std::to_string(file->entries().size()) + " tensor(s) listed)");
        return file;
    } catch (const std::exception& e) {
        Logger::info("LoraInjector: failed to load companion weights: "
                     + std::string(e.what()));
        why = e.what();
        return std::nullopt;
    }
}

size_t LoraInjector::makeCacheKey(const std::string&             onnxPath,
                                    const std::string&             weightsPath,
                                    const std::vector<LoraEntry>& loras) {
    // Canonical string: onnxPath\0weightsPath\0(path\0roundedScale\0)*
    std::string buf;
    buf.reserve(onnxPath.size() + weightsPath.size() + loras.size() * 80 + 2);
    buf += onnxPath;     buf += '\0';
    buf += weightsPath;  buf += '\0';
    for (const auto& lo : loras) {
        buf += lo.path;  buf += '\0';
        // Round scale to the same precision as ModelCacheKey (0.001 granularity)
        buf += std::to_string(static_cast<int>(std::lround(lo.scale * 1000)));
        buf += '\0';
    }
    return fnv1a(buf);
}

static const char* componentName(LoraComponent c) {
    switch (c) {
        case LoraComponent::TextEncoder:  return "text encoder";
        case LoraComponent::TextEncoder2: return "text encoder 2";
        default:                          return "UNet";
    }
}

// LoHa / LoKr layers are another kind of maths: named in the log, not counted
// as unmatched.
static void logUnsupported(const ParsedLora& parsed, LoraComponent component) {
    for (const auto& [type, count] : parsed.unsupportedFor(component))
        Logger::info("  LoraInjector: " + std::to_string(count) + " " + type + " "
                     + componentName(component)
                     + " layer(s) not applied: this adapter type is not supported");
}

void LoraInjector::releaseWeights() {
    std::lock_guard<std::mutex> lk(cacheMutex_);
    if (mergeCache_.empty()) return;
    // swap, not clear(): clear() keeps the bucket arrays and the point is to
    // give the memory back.
    std::unordered_map<size_t, std::shared_ptr<std::vector<CachedTensor>>>{}.swap(mergeCache_);
    Logger::info("LoraInjector: merged tensors released ("
                 + std::filesystem::path(onnxPath_).filename().string() + ")");
}

std::vector<LoraInjector::CachedTensor>
LoraInjector::computeMerge(const std::vector<LoraEntry>& loras, LoraComponent component,
                           SafetensorsFile& companion, const std::stop_token& stop) {
    // A stop between two LoRAs, two layers or two merged tensors: the partial
    // merge is dropped.
    const auto checkStop = [&] {
        if (!stop.stop_requested()) return;
        Logger::info("  LoraInjector: merge stopped");
        throw LoadStopped();
    };

    // One adapter: its tensors for this component (the layers point into
    // them) and what the log says of it once the merge is done.
    struct Adapter {
        std::string    file;
        SafetensorsMap tensors;
        ParsedLora     parsed;
        size_t         layerCount = 0;
        int            patched    = 0;
        int            missed     = 0;
        bool           counted    = false;   // false: nothing to say at the end
    };
    // One change to add to a target: a layer of an adapter, at its scale.
    struct Step {
        size_t           adapter = 0;
        const LoraLayer* layer   = nullptr;
        float            scale   = 0.0f;
    };
    // One ONNX initializer and the changes it takes, in the adapters' order.
    struct Target {
        const ExternalTensorMeta* meta = nullptr;
        std::vector<Step>         steps;
    };

    std::vector<Adapter> adapters;
    adapters.reserve(loras.size());   // the layers point into the elements
    std::vector<Target>                     targets;   // in the order first met
    std::unordered_map<std::string, size_t> targetOf;  // ONNX name -> index in targets

    // ── Pass 1: which layer of which adapter changes which tensor ─────────────
    for (const auto& lo : loras) {
        checkStop();
        adapters.emplace_back();
        Adapter& ad = adapters.back();
        ad.file = std::filesystem::path(lo.path).filename().string();
        Logger::info("  LoraInjector: applying " + ad.file
                     + "  scale=" + std::to_string(lo.scale));

        // Only this component's tensors are read: the file is opened once per
        // component, and the other components' keys are not misses, and must
        // never be matched here by a shared layer name.
        try {
            ad.tensors = loadSafetensors(lo.path, [&](const std::string& key) {
                return loraKeyComponent(key) == component;
            });
        } catch (const LoadStopped&) {
            throw;
        } catch (const std::exception& e) {
            // A file that is not there was refused before the load
            // (requireLoraFiles); here it is one that cannot be read as a LoRA.
            throwUnreadableLora(lo.path, e.what());
        }

        ad.parsed = parseLoraLayers(ad.tensors);
        const ParsedLora::Layers& layers = ad.parsed.layersFor(component);
        if (layers.empty()) {
            logUnsupported(ad.parsed, component);
            Logger::info(std::string("  LoraInjector: no ") + componentName(component)
                         + " layers in this adapter");
            continue;
        }
        ad.layerCount = layers.size();
        ad.counted    = true;

        for (const auto& [loraBase, layer] : layers) {
            checkStop();
            if (!layer.down || !layer.up) continue;

            // ── 1. Match LoRA key → ONNX initializer via suffix index ──────────
            const ExternalTensorMeta* meta =
                matchExternalLoraKey(extSuffixIndex_, loraBase);
            if (!meta) { ++ad.missed; continue; }
            if (meta->dtype != 1 && meta->dtype != 10) continue;  // unsupported dtype

            // ── 2. Validate LoRA tensor shapes ────────────────────────────────
            const LoraDeltaDims dims = loraDeltaDims(layer);
            if (!dims.ok) {
                Logger::info("  LoraInjector: " + dims.error + " for '" + loraBase + "' — skipping");
                continue;
            }

            int64_t baseElems = 1;
            for (auto d : meta->shape) baseElems *= d;

            // Same element count, and the same output size: a convolution's
            // change must not be laid over a weight of another kernel size.
            if (baseElems != dims.outFeat * dims.inFeat
                || meta->shape.empty() || meta->shape[0] != dims.outFeat) {
                Logger::info("  LoraInjector: shape mismatch for '" + loraBase
                             + "' (LoRA=" + std::to_string(dims.outFeat) + "×"
                             + std::to_string(dims.inFeat) + ", base="
                             + std::to_string(baseElems) + ") — skipping");
                continue;
            }

            // ── 3. The change: W += effectiveScale * (up @ [mid @] down) ──────
            const float alpha =
                (layer.alpha > 0.0f) ? layer.alpha : static_cast<float>(dims.rank);
            const float effectiveScale = lo.scale * (alpha / static_cast<float>(dims.rank));

            const auto [it, isNew] = targetOf.emplace(meta->onnxName, targets.size());
            if (isNew) {
                targets.emplace_back();
                targets.back().meta = meta;
            }
            targets[it->second].steps.push_back({adapters.size() - 1, &layer, effectiveScale});
        }
    }

    // ── Pass 2: each target read, changed, checked and narrowed in turn ───────
    int readFromModel = 0;   // base weights taken from the model's data file
    const std::filesystem::path onnxDir = std::filesystem::path(onnxPath_).parent_path();

    std::vector<CachedTensor> result;
    result.reserve(targets.size());

    for (const Target& target : targets) {
        checkStop();
        const ExternalTensorMeta& meta = *target.meta;
        const auto miss = [&] {
            for (const Step& step : target.steps) ++adapters[step.adapter].missed;
        };

        // The base weight: the companion file, else the model's own data file.
        std::vector<float> w;   // float32 accumulator (base + all LoRA deltas)
        if (companion.has(meta.onnxName)) {
            try {
                w = companion.read(meta.onnxName);
            } catch (const std::exception& e) {
                // Not skipped: a LoRA applied to some of its layers only is
                // another image, saved as a success. The file is the model's.
                throw failure::Error(failure::input(
                    "The LoRA could not be applied: the model's weights file "
                        + std::filesystem::path(companion.path()).filename().string()
                        + " cannot be read. Import the model again.",
                    e.what()));
            }
        } else if (!readExternalTensor(onnxDir, meta, w)) {
            Logger::info("  LoraInjector: base weight not found: '"
                         + meta.onnxName + "' — skipping");
            miss();
            continue;
        } else {
            ++readFromModel;
        }
        int64_t baseElems = 1;
        for (auto d : meta.shape) baseElems *= d;
        if (static_cast<int64_t>(w.size()) != baseElems) {
            Logger::info("  LoraInjector: base weight size mismatch for '"
                         + meta.onnxName + "' (expected "
                         + std::to_string(baseElems) + ", got "
                         + std::to_string(w.size()) + ") — skipping");
            miss();
            continue;
        }

        for (const Step& step : target.steps) {
            const std::vector<float> delta = computeLoraDelta(*step.layer, step.scale);
            for (size_t k = 0; k < delta.size(); ++k)
                w[k] += delta[k];
            ++adapters[step.adapter].patched;
        }

        // NaN / Inf guard: a corrupted LoRA weight would poison inference.
        std::atomic<bool> bad{false};
        parallelFor(static_cast<int64_t>(w.size()), 1 << 18,
                    [&](int64_t first, int64_t last) {
            for (int64_t k = first; k < last; ++k)
                if (!std::isfinite(w[static_cast<size_t>(k)])) { bad = true; return; }
        });
        if (bad) {
            Logger::info("  LoraInjector: NaN/Inf in merged tensor '" + meta.onnxName
                         + "' — skipping (corrupt LoRA?)");
            continue;
        }

        CachedTensor ct;
        ct.onnxName = meta.onnxName;
        ct.shape    = meta.shape;
        ct.dtype    = meta.dtype;

        if (ct.dtype == 1) {
            // float32: move buffer directly
            ct.fp32Data = std::move(w);
        } else {
            // float16: convert from accumulated float32, which goes at the end
            // of this turn of the loop.
            const int64_t nElems = static_cast<int64_t>(w.size());
            ct.fp16Data.resize(static_cast<size_t>(nElems));
            parallelFor(nElems, 1 << 18, [&](int64_t first, int64_t last) {
                for (int64_t k = first; k < last; ++k)
                    ct.fp16Data[static_cast<size_t>(k)] =
                        floatToFp16(w[static_cast<size_t>(k)]);
            });
        }
        result.push_back(std::move(ct));
    }

    // ── What each adapter gave ────────────────────────────────────────────────
    int totalPatched = 0;
    int totalMissed  = 0;
    for (const Adapter& ad : adapters) {
        if (!ad.counted) continue;
        logUnsupported(ad.parsed, component);
        if (ad.missed > 0)
            Logger::info("  LoraInjector: " + std::to_string(ad.missed)
                         + " unmatched " + componentName(component) + " layer(s)");
        Logger::info("  LoraInjector: " + std::to_string(ad.patched) + " of "
                     + std::to_string(ad.layerCount) + " " + componentName(component)
                     + " layer(s) patched from " + ad.file);
        totalPatched += ad.patched;
        totalMissed  += ad.missed;
    }

    Logger::info("LoraInjector: total " + std::to_string(totalPatched)
                 + " patch(es), " + std::to_string(totalMissed) + " miss(es)");
    if (readFromModel > 0)
        Logger::info("LoraInjector: " + std::to_string(readFromModel)
                     + " base weight(s) read from the model's data file");
    Logger::info("LoraInjector: " + std::to_string(result.size())
                 + " tensor override(s) ready");
    return result;
}

void LoraInjector::buildOverrides(const std::shared_ptr<std::vector<CachedTensor>>& tensors,
                                   LoraOverrides&                                     out) const {
    out.names.clear();
    out.values.clear();
    out.backing = tensors;   // the views below point into these buffers

    out.names.reserve(tensors->size());
    out.values.reserve(tensors->size());

    for (auto& ct : *tensors) {
        // Final validation: name must still be present in the model index.
        // (Protects against stale cache entries if the model file is replaced.)
        std::string normName = ct.onnxName;
        for (char& c : normName) if (c == '.' || c == '/') c = '_';

        if (extIndex_.find(normName) == extIndex_.end()) {
            Logger::info("  LoraInjector: stale cache entry '" + ct.onnxName
                         + "' not in model index — skipping");
            continue;
        }

        const int64_t nElems = static_cast<int64_t>(
            ct.dtype == 1 ? ct.fp32Data.size() : ct.fp16Data.size());
        std::vector<int64_t> shape = ct.shape;

        out.names.push_back(ct.onnxName);

        if (ct.dtype == 1) {
            auto& buf = ct.fp32Data;
            out.values.push_back(Ort::Value::CreateTensor<float>(
                out.memInfo, buf.data(), static_cast<size_t>(nElems),
                shape.data(), shape.size()));
        } else {
            auto& buf = ct.fp16Data;
            out.values.push_back(Ort::Value::CreateTensor(
                out.memInfo,
                reinterpret_cast<Ort::Float16_t*>(buf.data()),
                static_cast<size_t>(nElems),
                shape.data(), shape.size()));
        }
    }
}

std::optional<PatchedOptions> LoraInjector::applyLoras(const Ort::SessionOptions&    opts,
                                                       const std::string&             weightsPath,
                                                       const std::vector<LoraEntry>& loras,
                                                       LoraComponent                  component,
                                                       std::stop_token                stop) {
    if (onnxPath_.empty())
        throw std::logic_error(
            "LoraInjector::applyLoras called before loadModelMetadata");

    if (extIndex_.empty()) {
        Logger::info("LoraInjector: no external initializers — skipping injection");
        return std::nullopt;
    }

    const size_t key = makeCacheKey(onnxPath_, weightsPath, loras);

    std::lock_guard<std::mutex> lk(cacheMutex_);

    auto it = mergeCache_.find(key);
    if (it == mergeCache_.end()) {
        // Cache miss: the merge (slow, under the lock — serialises concurrent
        // callers). One entry only: an older LoRA set is never asked for again
        // within a load, and across loads everything is released
        // (releaseWeights()). The companion file is closed when the merge
        // returns: the session is built without it.
        mergeCache_.clear();
        std::string noCompanion;
        std::optional<SafetensorsFile> companion = openCompanion(weightsPath, noCompanion);
        if (!companion) {
            // No LoRA of the run has a tensor for this component: nothing was
            // to be merged here, the file is not needed.
            if (!anyTensorFor(loras, component)) return std::nullopt;
            // One has: without the file the run would be the plain image,
            // saved as a success with the LoRA in its record.
            throw failure::Error(failure::input(
                "This model cannot take a LoRA: its weights file "
                    + std::filesystem::path(weightsPath).filename().string()
                    + " is missing or cannot be read. Import the model again.",
                noCompanion));
        }

        auto tensors = std::make_shared<std::vector<CachedTensor>>(
            computeMerge(loras, component, *companion, stop));
        companion.reset();

        if (tensors->empty()) {
            // Store the empty result so subsequent calls skip computation.
            mergeCache_.emplace(key, std::move(tensors));
            return std::nullopt;
        }
        Logger::info("LoraInjector: cache miss — storing "
                     + std::to_string(tensors->size())
                     + " tensor(s)");
        it = mergeCache_.emplace(key, std::move(tensors)).first;
    } else {
        Logger::info("LoraInjector: cache hit ("
                     + std::to_string(it->second->size()) + " tensor(s))");
    }

    PatchedOptions patched{LoraOverrides{}, opts.Clone()};
    buildOverrides(it->second, patched.overrides);
    if (patched.overrides.empty()) return std::nullopt;

    patched.options.AddExternalInitializers(patched.overrides.names, patched.overrides.values);
    Logger::info("LoraInjector: injected " + std::to_string(patched.overrides.names.size())
                 + " override(s) into session options");
    return patched;
}

} // namespace sd
