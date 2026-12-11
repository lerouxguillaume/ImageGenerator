#pragma once
#include "../core/SdOnnxPatcher.hpp"
#include "../core/LoraEntry.hpp"
#include "../core/SdSafetensors.hpp"
#include <stop_token>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>
#include <onnxruntime_cxx_api.h>

namespace sd {

// ── LoraOverrides ─────────────────────────────────────────────────────────────
// The merged-weight tensors produced by LoraInjector::applyLoras(). The buffers
// are the injector's cached ones, not a copy; this object shares their
// ownership, so they outlive a releaseWeights(). Only ever held in a
// PatchedOptions, beside the options that point into it.

struct LoraOverrides {
    std::shared_ptr<void>    backing;  // the merged tensors `values` point into
    std::vector<std::string> names;    // ONNX initializer names
    std::vector<Ort::Value>  values;   // non-owning views into `backing`
    Ort::MemoryInfo          memInfo;

    LoraOverrides();
    bool empty() const noexcept { return names.empty(); }
};

// ── PatchedOptions ────────────────────────────────────────────────────────────
// Session options with merged LoRA weights added (AddExternalInitializers),
// and the tensors they point into, as one value: a session built from
// `options` while this value lives has its tensors, whatever the caller does.
// Build the session from it, then let it go. `overrides` is declared first, so
// the options that point into it go before it.
struct PatchedOptions {
    LoraOverrides       overrides;
    Ort::SessionOptions options;   // a clone of the caller's, with the overrides
};

// ── LoraInjector ─────────────────────────────────────────────────────────────
// Per-component LoRA injector.  Create one instance per ONNX model file.
//
// Typical usage per session load:
//   1.  injector.loadModelMetadata(onnxPath)          — parse ONNX once; idempotent
//   2.  patched = injector.applyLoras(opts, weightsPath, loras, component)
//   3.  Ort::Session(env, onnxPath, patched->options)  — or from opts when nullopt
//   4.  patched goes out of scope
//   5.  injector.releaseWeights()                      — merged tensors freed
//
// The base weights are read one tensor at a time while applyLoras() computes
// the merge, and only those an adapter changes.
//
// Between loads an injector keeps only the ONNX metadata (names, shapes).
//
// Base weights are read from a companion safetensors file produced by the
// export script (e.g. unet_weights.safetensors next to unet.onnx).  If the
// file is absent, LoRA injection is silently skipped and opts is not modified.
// The companion holds the linear weights only; the convolution weights a LoCon
// patches are read from the model's own data file (unet.onnx.data).
//
// Thread safety:
//   Concurrent calls to applyLoras() on the same instance are serialised by an
//   internal mutex.  Cache misses block other callers while the matmul is in
//   progress; cache hits are fast.  loadModelMetadata() is NOT thread-safe and
//   must be called before any concurrent use.
//
// Error handling:
//   Per-tensor shape/dtype/name mismatches are logged and skipped.  The method
//   never throws due to LoRA content; it only throws on internal logic errors.

class LoraInjector;

// The LoRA injectors of a model's files, one per .onnx path. They belong to
// the model cache (ModelManager), which hands them to each load: kept across
// loads, the ONNX metadata of a file is parsed once. The weights are NOT kept:
// each load releases them when its sessions are built, and drops the injectors
// of any other model's files.
using LoraInjectors = std::unordered_map<std::string, LoraInjector>;

// The injector of one .onnx file in `all`, made on its first use. The only
// way to make a LoraInjector: one made anywhere else would merge the weights
// again and hold a second copy of them.
LoraInjector& injectorFor(LoraInjectors& all, const std::string& onnxPath);

class LoraInjector {
public:
    // What only injectorFor() can make, so that only it constructs an injector.
    class Key {
        friend LoraInjector& injectorFor(LoraInjectors&, const std::string&);
        Key() {}
    };
    explicit LoraInjector(Key) {}

    // Parse ONNX graph for initializer metadata (names, shapes, dtypes).
    // Idempotent for the same onnxPath.  Throws on I/O or parse errors.
    void loadModelMetadata(const std::string& onnxPath);

    // Compute merged weights (W_base + Σ scale_i * delta_i, applied in input
    // order) and add them to a clone of `opts` via AddExternalInitializers.
    //
    // weightsPath : companion <stem>_weights.safetensors file.
    // loras       : applied in order for deterministic multi-LoRA results.
    // component   : which of the adapter's layers this model takes (a text
    //               encoder never sees UNet keys, nor the other encoder's).
    //
    // Returns the clone and the merged tensors as one value (PatchedOptions);
    // nullopt when nothing matched (load from `opts`). `opts` is never modified.
    // Thread-safe (serialised by internal mutex).
    // Throws LoadStopped when `stop` is triggered between two LoRAs, two
    // layers or two merged tensors.
    std::optional<PatchedOptions> applyLoras(const Ort::SessionOptions& opts,
                             const std::string&             weightsPath,
                             const std::vector<LoraEntry>& loras,
                             LoraComponent                  component,
                             std::stop_token                stop = {});

    // Free the merged tensors. Call once the sessions that use this injector
    // are built; the next applyLoras() merges again. The ONNX metadata is kept.
    void releaseWeights();

private:
    // One cached tensor: computed merged weight (fp32 or fp16 raw data).
    struct CachedTensor {
        std::string           onnxName;   // exact ONNX initializer name (with dots)
        std::vector<int64_t>  shape;
        int32_t               dtype;      // 1 = float32, 10 = float16
        std::vector<uint16_t> fp16Data;   // non-empty for dtype == 10
        std::vector<float>    fp32Data;   // non-empty for dtype == 1
    };

    // Set once by loadModelMetadata(); read-only afterwards.
    std::string             onnxPath_;
    OnnxExternalIndex       extIndex_;
    OnnxExternalSuffixIndex extSuffixIndex_;

    // Merged-tensor cache: avoids recomputing matmuls when the same LoRA
    // configuration is asked for twice during ONE model load (the CPU-fallback
    // UNet session). Holds a single entry; freed by releaseWeights().
    // Shared with the LoraOverrides handed out, which point into the tensors.
    std::unordered_map<size_t, std::shared_ptr<std::vector<CachedTensor>>> mergeCache_;
    std::mutex cacheMutex_;

    // Compute merged tensors for the given LoRA set, target tensor by target
    // tensor. Reads extSuffixIndex_ and the base weights from `companion` (the
    // opened companion file) or the model's data file; must be called with
    // cacheMutex_ held.
    std::vector<CachedTensor> computeMerge(const std::vector<LoraEntry>& loras,
                                           LoraComponent                  component,
                                           SafetensorsFile&               companion,
                                           const std::stop_token&         stop);

    // Build a LoraOverrides: Ort::Value views into the cached tensors, which
    // it then co-owns. Must be called with cacheMutex_ held.
    void buildOverrides(const std::shared_ptr<std::vector<CachedTensor>>& tensors,
                        LoraOverrides&                                     out) const;

    // Stable cache key: FNV-1a over the canonical (onnxPath, weightsPath, loras) string.
    static size_t makeCacheKey(const std::string&             onnxPath,
                                const std::string&             weightsPath,
                                const std::vector<LoraEntry>& loras);
};

} // namespace sd
