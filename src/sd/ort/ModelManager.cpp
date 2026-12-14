#include "ModelManager.hpp"
#include "SdLoader.hpp"
#include "../../managers/Logger.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <string>

namespace sd {

// ── Helpers ───────────────────────────────────────────────────────────────────

// Round a LoRA scale to the nearest 0.001 and return it as a fixed-point int.
// Using lround (not a plain cast) ensures 0.9995f → 1000, not 999.
static int scaleKey(float s) noexcept {
    return static_cast<int>(std::lround(s * 1000.0f));
}

// Normalise a filesystem path to a canonical string:
//   • resolves "." and ".." components
//   • removes trailing separators
//   • does NOT require the path to exist (weakly_canonical)
static std::string canonicalPath(const std::string& p) {
    return std::filesystem::weakly_canonical(p).string();
}

// ── ModelCacheKey::make ───────────────────────────────────────────────────────
// Single construction point that enforces all normalisation invariants so that
// operator== and the hash function never need to re-derive them.

ModelCacheKey ModelCacheKey::make(const ModelConfig&            cfg,
                                   const std::string&            modelDir,
                                   const std::vector<LoraEntry>& loras) {
    ModelCacheKey k;
    k.cfg      = cfg;
    k.modelDir = canonicalPath(modelDir);

    k.loras.reserve(loras.size());
    for (const auto& lo : loras)
        k.loras.push_back({ canonicalPath(lo.path), lo.scale });

    // Sort by canonical path so {A,B} and {B,A} produce the same key.
    // LoRA application is commutative in terms of which weights end up merged.
    std::sort(k.loras.begin(), k.loras.end(),
              [](const LoraEntry& a, const LoraEntry& b) { return a.path < b.path; });

    return k;
}

// ── ModelCacheKey::operator== ─────────────────────────────────────────────────
// Operates on already-normalised fields (canonical paths, sorted loras).
// Scales are compared via scaleKey() so representation noise ≤ 0.0005 is ignored.

bool ModelCacheKey::operator==(const ModelCacheKey& o) const noexcept {
    if (cfg.type  != o.cfg.type)  return false;
    if (modelDir  != o.modelDir)  return false;
    if (loras.size() != o.loras.size()) return false;
    for (size_t i = 0; i < loras.size(); ++i) {
        if (loras[i].path != o.loras[i].path) return false;
        if (scaleKey(loras[i].scale) != scaleKey(o.loras[i].scale)) return false;
    }
    return true;
}

// ── ModelManager::clear ───────────────────────────────────────────────────────

void ModelManager::clear() {
    if (!resident_) return;
    Logger::info("ModelManager: releasing 1 cached model(s) on request.");
    resident_.reset();
}

void ModelManager::reloadTextEncoders(GenerationContext& ctx, const ModelConfig& cfg,
                                      const std::string& modelDir, const std::vector<LoraEntry>& loras,
                                      std::stop_token stop) {
    sd::reloadTextEncoders(ctx, cfg, modelDir, loras, injectors_, std::move(stop));
}

// ── ModelManager::get ─────────────────────────────────────────────────────────

GenerationContext& ModelManager::get(const ModelConfig&            cfg,
                                      const std::string&            modelDir,
                                      const std::vector<LoraEntry>& loras,
                                      std::stop_token               stop) {
    const ModelCacheKey key = ModelCacheKey::make(cfg, modelDir, loras);

    if (!resident_ || !(resident_->first == key)) {
        // Bounded cache: keep only one model resident. Free the previously
        // loaded model's GPU sessions BEFORE loading the new one, so peak VRAM
        // never holds two models simultaneously. Without this the cache grows
        // unbounded across model switches; on a 12 GB card a second SDXL UNet
        // overflows into Windows shared GPU memory and every subsequent step
        // (even after switching back) crawls at ~4 s instead of ~85 ms.
        if (resident_) {
            Logger::info("ModelManager: evicting 1 cached model(s) to free GPU memory before load.");
            resident_.reset();
        }
        Logger::info("ModelManager: cache miss — loading models.");
        ModelInstance inst = loadModels(cfg, modelDir, loras, injectors_, std::move(stop), profilePrefix_);
        inst.config = cfg;
        resident_.emplace(key, std::move(inst));
    } else {
        Logger::info("ModelManager: cache hit — reusing loaded sessions.");
    }

    // Always reset the stoppable runs so a SetTerminate() from a previous cancelled run
    // does not affect the new run.
    resident_->second.ctx.stoppable.reset();
    return resident_->second.ctx;
}

} // namespace sd
