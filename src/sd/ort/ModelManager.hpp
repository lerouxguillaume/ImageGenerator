#pragma once
#include "SdLoader.hpp"   // LoraInjectors
#include "SdTypes.hpp"
#include "../core/LoraEntry.hpp"
#include <memory>
#include <optional>
#include <stop_token>
#include <string>
#include <utility>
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
// operator== compares these canonical fields: the key is normalised at
// construction time.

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
//   cache hit  → reuse the stored ModelInstance; reset its stoppable runs.
//   cache miss → evict the resident model, call loadModels(), store, reset its stoppable runs.
//
// The returned GenerationContext& stays valid until the next get() with a
// DIFFERENT key (which evicts it). Generation is serialised (one thread at a
// time), so the pipeline always finishes using the reference before the next
// get() runs. Never cache the reference across generation runs.

class ModelManager {
public:
    // Returns a reference to the context for the requested configuration.
    // Resets ctx.stoppable on every call so a previous SetTerminate() never carries over.
    // A load stopped through `stop` throws LoadStopped and caches nothing (the
    // model resident before is already evicted then, as for a failed load).
    GenerationContext& get(const ModelConfig&            cfg,
                           const std::string&            modelDir,
                           const std::vector<LoraEntry>& loras,
                           std::stop_token               stop = {});

    // The text encoders of the resident model `ctx` loaded again after a
    // release (SdLoader.hpp, reloadTextEncoders), with the arguments the model
    // was loaded with. Throws LoadStopped as get() does.
    void reloadTextEncoders(GenerationContext& ctx, const ModelConfig& cfg,
                            const std::string& modelDir, const std::vector<LoraEntry>& loras,
                            std::stop_token stop = {});

    // Drop the resident model and free its GPU sessions. Any reference handed
    // out by get() is dead afterwards: never call it while a generation runs.
    void clear();

    // Forget what was parsed from the model files (the LoRA injectors' ONNX
    // metadata). To call, after clear(), when a model's files are replaced on
    // disk: the metadata describes the files that go.
    void forgetFiles() { injectors_.clear(); }

    // Whether a model is resident.
    bool empty() const { return !resident_.has_value(); }

    // ONNX Runtime's profiler on the sessions of the loads from now on
    // (Pipeline::profileSessions). Empty: off.
    void profileSessions(std::string prefix) { profilePrefix_ = std::move(prefix); }

private:
    // The one resident model and its key (a map once, for a cache cleared
    // before every insert: audit S8).
    std::optional<std::pair<ModelCacheKey, ModelInstance>> resident_;
    // The LoRA injectors of the resident model's files (SdLoader.hpp): the
    // only ones there are, handed to every load.
    LoraInjectors injectors_;
    std::string   profilePrefix_;   // handed to every load; empty: no profile
};

} // namespace sd
