#pragma once
#include "SdTypes.hpp"
#include "../core/LoraEntry.hpp"
#include <memory>
#include <stop_token>
#include <string>
#include <unordered_map>
#include <vector>

namespace sd {

// ── Cache key ─────────────────────────────────────────────────────────────────
// Identifies one fully-loaded model: directory + model schema + LoRA selection.
//
// Construction guarantees:
//   • modelDir  is weakly_canonical (resolves ./ and symlinks, no trailing slash)
//   • loras[]   is sorted by path so {A,B} and {B,A} map to the same key
//   • scales    are stored as int(lround(scale * 1000)) — fixed-point, rounded,
//               so representation noise ≤ 0.0005 never causes a spurious miss
//
// Both operator== and ModelCacheKeyHash operate on these canonical fields.
// They are always consistent because the key is normalised at construction time.

struct ModelCacheKey {
    std::string            modelDir;
    ModelConfig            cfg;    // type + resolution from model.json
    std::vector<LoraEntry> loras;  // sorted by path; scales rounded to 0.001

    // Factory: normalises modelDir and loras before storing them.
    static ModelCacheKey make(const ModelConfig&            cfg,
                              const std::string&            modelDir,
                              const std::vector<LoraEntry>& loras);

    bool operator==(const ModelCacheKey& o) const noexcept;
};

struct ModelCacheKeyHash {
    // Uses XXH64 over a single contiguous string buffer so the hash quality
    // does not depend on the stdlib's std::hash<std::string> implementation.
    size_t operator()(const ModelCacheKey& k) const noexcept;
};

// ── ModelManager ──────────────────────────────────────────────────────────────
// Caches the most recently loaded ModelInstance keyed by ModelCacheKey.
//
// Bounded to ONE resident model: loading a different configuration evicts the
// previous one first, so GPU memory never holds two models at once. This is
// deliberate — SD1.5 + SDXL sessions coexisting overflow a 12 GB card into
// (very slow) Windows shared GPU memory. The cost is a reload when switching
// back to a previously used model, which is far cheaper than the VRAM spill.
//
// On get():
//   cache hit  → reuse the stored ModelInstance; evict any stragglers; reset run_opts.
//   cache miss → evict the resident model, call loadModels(), store, reset run_opts.
//
// The returned GenerationContext& stays valid until the next get() with a
// DIFFERENT key (which evicts it). Generation is serialised (one thread at a
// time), so the pipeline always finishes using the reference before the next
// get() runs. Never cache the reference across generation runs.

class ModelManager {
public:
    // Returns a reference to the context for the requested configuration.
    // Resets run_opts on every call so a previous SetTerminate() never carries over.
    // A load stopped through `stop` throws LoadStopped and caches nothing (the
    // model resident before is already evicted then, as for a failed load).
    GenerationContext& get(const ModelConfig&            cfg,
                           const std::string&            modelDir,
                           const std::vector<LoraEntry>& loras,
                           std::stop_token               stop = {});

    // Drop the resident model and free its GPU sessions. Any reference handed
    // out by get() is dead afterwards: never call it while a generation runs.
    void clear();

    // Whether a model is resident.
    bool empty() const { return cache_.empty(); }

private:
    std::unordered_map<ModelCacheKey, ModelInstance, ModelCacheKeyHash> cache_;
};

} // namespace sd
