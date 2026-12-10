// LoraInjector.cpp — production-safe LoRA injection via AddExternalInitializers.
//
// Base weights are read from a companion <stem>_weights.safetensors file
// written by the export script. It holds the linear weights; a layer that is
// not in it (the convolutions a LoCon patches) is read from the model's own
// data file, at the byte range the .onnx records for that initializer.
//
// Cache design:
//   On a cache miss:  load base weights + run matmuls + store CachedTensors,
//                     then free the base weights: they are not needed to build
//                     the session.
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

    const OnnxModelBundle bundle = resolveBundle(onnxPath);
    extIndex_       = parseExternalIndex(bundle);
    extSuffixIndex_ = buildExternalSuffixIndex(extIndex_);
    onnxPath_       = onnxPath;

    Logger::info("LoraInjector: " + std::to_string(extIndex_.size())
                 + " external initializer(s) indexed");
}

bool LoraInjector::ensureBaseWeights(const std::string& weightsPath) {
    if (loadedWeightsPath_ == weightsPath) return true;

    namespace fs = std::filesystem;
    if (!fs::exists(weightsPath)) {
        Logger::info("LoraInjector: companion weights file not found: "
                     + weightsPath
                     + "\n  Re-export with the project scripts to generate it."
                       "  LoRA injection disabled for this component.");
        return false;
    }

    Logger::info("LoraInjector: loading base weights from "
                 + fs::path(weightsPath).filename().string());

    SafetensorsMap raw;
    try {
        raw = loadSafetensors(weightsPath);
    } catch (const std::exception& e) {
        Logger::info("LoraInjector: failed to load companion weights: "
                     + std::string(e.what()));
        return false;
    }

    baseWeights_.clear();
    baseWeights_.reserve(raw.size());
    for (auto& [name, st] : raw)
        baseWeights_.emplace(name, std::move(st.data));  // st.data is already fp32

    loadedWeightsPath_ = weightsPath;
    Logger::info("LoraInjector: loaded " + std::to_string(baseWeights_.size())
                 + " base weight tensor(s)");
    return true;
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
    if (baseWeights_.empty() && mergeCache_.empty()) return;
    // swap, not clear(): clear() keeps the bucket arrays and the point is to
    // give the memory back.
    std::unordered_map<std::string, std::vector<float>>{}.swap(baseWeights_);
    std::unordered_map<size_t, std::shared_ptr<std::vector<CachedTensor>>>{}.swap(mergeCache_);
    loadedWeightsPath_.clear();
    Logger::info("LoraInjector: merged tensors released ("
                 + std::filesystem::path(onnxPath_).filename().string() + ")");
}

std::vector<LoraInjector::CachedTensor>
LoraInjector::computeMerge(const std::vector<LoraEntry>& loras, LoraComponent component,
                           const std::stop_token& stop) {
    // A stop between two LoRAs, two layers or two merged tensors: the partial
    // merge is dropped (the caller's ReleaseWeightsOnExit frees the base weights).
    const auto checkStop = [&] {
        if (!stop.stop_requested()) return;
        Logger::info("  LoraInjector: merge stopped");
        throw LoadStopped();
    };
    // Per matched ONNX name: float32 accumulator (base + all LoRA deltas).
    struct MergedEntry {
        const ExternalTensorMeta* meta  = nullptr;
        std::vector<float>        w;       // float32 accumulated weights
        bool                      dirty = false;
    };
    std::unordered_map<std::string, MergedEntry> merged;

    int totalPatched  = 0;
    int totalMissed   = 0;
    int readFromModel = 0;   // base weights taken from the model's data file
    const std::filesystem::path onnxDir = std::filesystem::path(onnxPath_).parent_path();

    for (const auto& lo : loras) {
        checkStop();
        Logger::info("  LoraInjector: applying "
                     + std::filesystem::path(lo.path).filename().string()
                     + "  scale=" + std::to_string(lo.scale));

        SafetensorsMap rawLora;
        try {
            rawLora = loadSafetensors(lo.path);
        } catch (const std::exception& e) {
            Logger::info("  LoraInjector: load failed — " + std::string(e.what())
                         + " — skipping this adapter");
            continue;
        }

        // Only this component's layers: the other components' keys are not
        // misses, and must never be matched here by a shared layer name.
        const ParsedLora          parsed = parseLoraLayers(rawLora);
        const ParsedLora::Layers& layers = parsed.layersFor(component);
        if (layers.empty()) {
            logUnsupported(parsed, component);
            Logger::info(std::string("  LoraInjector: no ") + componentName(component)
                         + " layers in this adapter");
            continue;
        }
        int patched = 0, missed = 0;

        for (const auto& [loraBase, layer] : layers) {
            checkStop();
            if (!layer.down || !layer.up) continue;

            // ── 1. Match LoRA key → ONNX initializer via suffix index ──────────
            const ExternalTensorMeta* meta =
                matchExternalLoraKey(extSuffixIndex_, loraBase);
            if (!meta) { ++missed; continue; }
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

            // ── 3. Base weight: the accumulator of an earlier adapter, else the
            //       companion file, else the model's own data file ────────────
            auto mergedIt = merged.find(meta->onnxName);
            if (mergedIt == merged.end()) {
                std::vector<float>  base;                 // read from the data file
                std::vector<float>* companion = nullptr;  // or held in baseWeights_
                if (const auto baseIt = baseWeights_.find(meta->onnxName);
                    baseIt != baseWeights_.end()) {
                    companion = &baseIt->second;
                } else if (!readExternalTensor(onnxDir, *meta, base)) {
                    Logger::info("  LoraInjector: base weight not found: '"
                                 + meta->onnxName + "' — skipping");
                    ++missed;
                    continue;
                } else {
                    ++readFromModel;
                }
                const size_t have = companion ? companion->size() : base.size();
                if (static_cast<int64_t>(have) != baseElems) {
                    Logger::info("  LoraInjector: base weight size mismatch for '"
                                 + meta->onnxName + "' (expected "
                                 + std::to_string(baseElems) + ", got "
                                 + std::to_string(have) + ") — skipping");
                    ++missed;
                    continue;
                }
                // Moved, not copied: the accumulator is the only reader from
                // here on (a later adapter finds it in `merged`), and the base
                // weights are dropped when this merge returns. A copy doubled
                // about 9 GB on SDXL.
                MergedEntry fresh;
                fresh.meta = meta;
                fresh.w    = companion ? std::move(*companion) : std::move(base);
                mergedIt   = merged.emplace(meta->onnxName, std::move(fresh)).first;
            }
            MergedEntry& entry = mergedIt->second;

            // ── 4. Accumulate delta: W += effectiveScale * (up @ [mid @] down) ─
            const float alpha =
                (layer.alpha > 0.0f) ? layer.alpha : static_cast<float>(dims.rank);
            const float effectiveScale = lo.scale * (alpha / static_cast<float>(dims.rank));

            const std::vector<float> delta = computeLoraDelta(layer, effectiveScale);
            for (size_t k = 0; k < delta.size(); ++k)
                entry.w[k] += delta[k];
            entry.dirty = true;
            ++patched;
        }

        logUnsupported(parsed, component);
        if (missed > 0)
            Logger::info("  LoraInjector: " + std::to_string(missed)
                         + " unmatched " + componentName(component) + " layer(s)");
        Logger::info("  LoraInjector: " + std::to_string(patched) + " of "
                     + std::to_string(layers.size()) + " " + componentName(component)
                     + " layer(s) patched from "
                     + std::filesystem::path(lo.path).filename().string());
        totalPatched += patched;
        totalMissed  += missed;
    }

    Logger::info("LoraInjector: total " + std::to_string(totalPatched)
                 + " patch(es), " + std::to_string(totalMissed) + " miss(es)");
    if (readFromModel > 0)
        Logger::info("LoraInjector: " + std::to_string(readFromModel)
                     + " base weight(s) read from the model's data file");

    // ── Validate and convert dirty entries to CachedTensors ───────────────────
    std::vector<CachedTensor> result;
    result.reserve(merged.size());

    for (auto& [name, entry] : merged) {
        checkStop();
        if (!entry.dirty) continue;

        // NaN / Inf guard: a corrupted LoRA weight would poison inference.
        std::atomic<bool> bad{false};
        parallelFor(static_cast<int64_t>(entry.w.size()), 1 << 18,
                    [&](int64_t first, int64_t last) {
            for (int64_t k = first; k < last; ++k)
                if (!std::isfinite(entry.w[static_cast<size_t>(k)])) { bad = true; return; }
        });
        if (bad) {
            Logger::info("  LoraInjector: NaN/Inf in merged tensor '" + name
                         + "' — skipping (corrupt LoRA?)");
            continue;
        }

        CachedTensor ct;
        ct.onnxName = entry.meta->onnxName;
        ct.shape    = entry.meta->shape;
        ct.dtype    = entry.meta->dtype;

        const int64_t nElems = static_cast<int64_t>(entry.w.size());

        if (ct.dtype == 1) {
            // float32: move buffer directly
            ct.fp32Data = std::move(entry.w);
        } else {
            // float16: convert from accumulated float32
            ct.fp16Data.resize(static_cast<size_t>(nElems));
            parallelFor(nElems, 1 << 18, [&](int64_t first, int64_t last) {
                for (int64_t k = first; k < last; ++k)
                    ct.fp16Data[static_cast<size_t>(k)] =
                        floatToFp16(entry.w[static_cast<size_t>(k)]);
            });
            // Give the fp32 copy back now: on SDXL the accumulators are about
            // 9 GB, and keeping them all until the last tensor is converted
            // pushed the process into swap.
            std::vector<float>{}.swap(entry.w);
        }
        result.push_back(std::move(ct));
    }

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
        // Cache miss: load base weights (fast, done under lock) then compute
        // the matmuls (slow, still under lock — serialises concurrent callers).
        // One entry only: an older LoRA set is never asked for again within a
        // load, and across loads everything is released (releaseWeights()).
        mergeCache_.clear();
        if (!ensureBaseWeights(weightsPath)) return std::nullopt;

        auto tensors = std::make_shared<std::vector<CachedTensor>>(
            computeMerge(loras, component, stop));

        // The merge has taken what it needed: the base weights go before the
        // session is built, not after. The next miss reads the file again.
        std::unordered_map<std::string, std::vector<float>>{}.swap(baseWeights_);
        loadedWeightsPath_.clear();

        if (tensors->empty()) {
            // Store the empty result so subsequent calls skip computation.
            mergeCache_.emplace(key, std::move(tensors));
            return std::nullopt;
        }
        Logger::info("LoraInjector: cache miss — storing "
                     + std::to_string(tensors->size())
                     + " tensor(s), base weights released");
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
