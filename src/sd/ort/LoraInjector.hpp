#pragma once
#include "../core/SdOnnxPatcher.hpp"
#include "../core/LoraEntry.hpp"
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
// The base weights are held only while applyLoras() computes the merge.
//
// Between loads an injector keeps only the ONNX metadata (names, shapes): the
// base weights of an SDXL model are about 12 GB once upcast to fp32, and used
// to stay in memory for the life of the process.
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

class LoraInjector {
public:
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
    // Throws LoadStopped when `stop` is triggered between two LoRAs or two
    // layers of the merge (not during the read of the base weights).
    std::optional<PatchedOptions> applyLoras(const Ort::SessionOptions& opts,
                             const std::string&             weightsPath,
                             const std::vector<LoraEntry>& loras,
                             LoraComponent                  component,
                             std::stop_token                stop = {});

    // Free the merged tensors (and the base weights, if a merge left any). Call
    // once the sessions that use this injector are built; the next applyLoras()
    // reads the companion file again. The ONNX metadata is kept.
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

    // Base weights loaded from the companion safetensors file.
    // Loaded by applyLoras() on a cache miss and freed when its merge is done.
    std::string                                          loadedWeightsPath_;
    std::unordered_map<std::string, std::vector<float>> baseWeights_;

    // Merged-tensor cache: avoids recomputing matmuls when the same LoRA
    // configuration is asked for twice during ONE model load (the CPU-fallback
    // UNet session). Holds a single entry; freed by releaseWeights().
    // Shared with the LoraOverrides handed out, which point into the tensors.
    std::unordered_map<size_t, std::shared_ptr<std::vector<CachedTensor>>> mergeCache_;
    std::mutex cacheMutex_;

    // Load base weights from weightsPath into baseWeights_.
    // Returns false if the file is absent or fails to parse.
    bool ensureBaseWeights(const std::string& weightsPath);

    // Compute merged tensors for the given LoRA set.
    // Reads extSuffixIndex_ and takes the tensors it patches out of
    // baseWeights_; must be called with cacheMutex_ held.
    std::vector<CachedTensor> computeMerge(const std::vector<LoraEntry>& loras,
                                           LoraComponent                  component,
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
