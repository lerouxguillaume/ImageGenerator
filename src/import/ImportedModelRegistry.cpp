#include "ImportedModelRegistry.hpp"
#include "ImportPlan.hpp"
#include "../family/ModelFormat.hpp"
#include "../platform/JsonFileIO.hpp"
#include "../managers/Logger.hpp"

#include <algorithm>
#include <chrono>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <nlohmann/json.hpp>
#include <sstream>

// ── Timestamp helper ──────────────────────────────────────────────────────────

static std::string utcNow() {
    const auto now  = std::chrono::system_clock::now();
    const auto time = std::chrono::system_clock::to_time_t(now);
    // Not std::gmtime: it returns a buffer shared by every thread.
    std::tm tm{};
#if defined(_WIN32)
    gmtime_s(&tm, &time);
#else
    gmtime_r(&time, &tm);
#endif
    std::ostringstream ss;
    ss << std::put_time(&tm, "%Y-%m-%dT%H:%M:%SZ");
    return ss.str();
}

// ── Constructor ───────────────────────────────────────────────────────────────

ImportedModelRegistry::ImportedModelRegistry(std::filesystem::path registryPath)
    : registryPath_(std::move(registryPath))
{
    load();
}

// ── Public interface ──────────────────────────────────────────────────────────

void ImportedModelRegistry::refreshFromDisk() {
    std::error_code ec;
    if (!std::filesystem::exists(registryPath_, ec)) return;
    ImportedModelRegistry onDisk(registryPath_);
    // A file that no longer reads is not a reason to forget what is known.
    if (onDisk.unreadable_) return;
    models_     = std::move(onDisk.models_);
    unresolved_ = std::move(onDisk.unresolved_);
    missing_    = std::move(onDisk.missing_);
    outdated_   = std::move(onDisk.outdated_);
    unreadable_ = false;
}

void ImportedModelRegistry::add(const ImportedModel& model) {
    // Load, change, save: this object lives as long as the app, and another
    // instance of the app (or this one's own repair at start) may have written
    // the file since it was read. Saving the old copy erased their models.
    refreshFromDisk();
    // Replace existing entry with same id
    // A fresh import supersedes any unresolved entry with the same id.
    std::erase_if(unresolved_, [&](const std::string& raw) {
        const auto j = nlohmann::json::parse(raw, nullptr, false);
        return j.is_object() && j.contains("id") && j["id"].is_string()
               && j["id"].get<std::string>() == model.id;
    });
    std::erase_if(missing_, [&](const MissingModel& m) { return m.id == model.id; });
    std::erase_if(outdated_, [&](const MissingModel& m) { return m.id == model.id; });
    // Stamp the import date here, in memory: save() only fills a missing date in
    // the file, so an entry left undated in this long-lived object was given a
    // new "now" by every later save (two models imported in one session ended
    // up with the same date).
    ImportedModel stamped = model;
    if (stamped.importedAt.empty()) stamped.importedAt = utcNow();
    for (auto& m : models_) {
        if (m.id == stamped.id) {
            m = stamped;
            save();
            return;
        }
    }
    models_.push_back(stamped);
    save();
}

std::vector<ImportedModel> ImportedModelRegistry::listNewestFirst() const {
    std::vector<ImportedModel> sorted = models_;
    // importedAt is ISO 8601 UTC ("2026-12-01T19:05:12Z"): string order is time
    // order, and the empty string sorts last under '>'.
    std::stable_sort(sorted.begin(), sorted.end(),
                     [](const ImportedModel& a, const ImportedModel& b) {
                         return a.importedAt > b.importedAt;
                     });
    return sorted;
}

bool ImportedModelRegistry::exists(const std::string& id) const {
    for (const auto& m : models_)
        if (m.id == id) return true;
    return false;
}

// ── Path storage ──────────────────────────────────────────────────────────────

std::filesystem::path ImportedModelRegistry::registryDir() const {
    const auto parent = registryPath_.parent_path();
    return parent.empty() ? std::filesystem::path(".") : parent;
}

// Last component of a path string written on any platform ('/' or '\\').
static std::string leafName(const std::string& s) {
    const auto end = s.find_last_not_of("/\\");
    if (end == std::string::npos) return {};
    const auto sep   = s.find_last_of("/\\", end);
    const auto start = sep == std::string::npos ? 0 : sep + 1;
    return s.substr(start, end - start + 1);
}

std::filesystem::path ImportedModelRegistry::resolveStoredPath(const std::string& stored) const {
    if (stored.empty()) return {};
    const std::filesystem::path p(stored);
    std::filesystem::path direct =
        p.is_absolute() ? p : (registryDir() / p).lexically_normal();
    std::error_code ec;
    if (std::filesystem::exists(direct, ec)) return direct;

    // Legacy absolute path (possibly written on another OS / drive letter) that
    // no longer exists: the app folder moved. Imported models sit next to the
    // registry, so look for the same directory name there.
    const std::string leaf = leafName(stored);
    if (!leaf.empty() && leaf != "." && leaf != "..") {
        const std::filesystem::path sibling = registryDir() / leaf;
        if (std::filesystem::is_directory(sibling, ec)) return sibling;
    }
    return direct;
}

std::string ImportedModelRegistry::storedPath(const std::filesystem::path& p) const {
    std::error_code ec;
    const auto dir = std::filesystem::absolute(registryDir(), ec).lexically_normal();
    if (!ec) {
        const auto abs = std::filesystem::absolute(p, ec).lexically_normal();
        if (!ec) {
            const auto rel = abs.lexically_relative(dir);
            // Only a path strictly inside the registry directory is stored relative.
            if (!rel.empty() && rel != "." && *rel.begin() != "..")
                return rel.generic_string();
        }
    }
    return p.string();
}

// ── Persistence ───────────────────────────────────────────────────────────────

// The engine's format has no file per capability: its model.json says all
// (the VAE's folder holds the encoder with the decoder).
static ModelCapabilities loadCapabilities(const std::filesystem::path& onnxPath) {
    ModelCapabilities caps;
    std::ifstream f(onnxPath / "model.json");
    if (f) {
        try {
            const auto j = nlohmann::json::parse(f);
            if (j.contains("capabilities")) {
                const auto& c = j["capabilities"];
                caps.vaeEncoderAvailable = c.value("vae_encoder_available", true);
                caps.loraCompatible      = c.value("lora_compatible",       true);
                // Default false: models imported before this key existed are
                // not known to have a dynamic-H/W VAE, so treat them as static.
                caps.hiresCapable        = c.value("hires_capable",         false);
                // Default false: a static VAE encoder (any pre-dynamic-encoder
                // export, incl. every earlier SDXL import) cannot re-encode an
                // upscaled image, so pixel-mode hires is unavailable.
                caps.pixelHiresCapable   = c.value("pixel_hires_capable",   false);
            }
        } catch (...) {}   // NOLINT(bugprone-empty-catch): a model.json that cannot be read leaves the defaults
    }
    return caps;
}

void ImportedModelRegistry::load() {
    // Absent: a first start, nothing to say.
    std::error_code existsEc;
    if (!std::filesystem::exists(registryPath_, existsEc)) return;

    nlohmann::json j;
    std::string    why;
    {
        std::ifstream f(registryPath_);
        if (!f) {
            why = "cannot be opened";
        } else {
            try {
                j = nlohmann::json::parse(f);
                if (!j.is_object() || !j.contains("models") || !j["models"].is_array())
                    why = "has no \"models\" list";
            } catch (const std::exception& ex) {
                why = std::string("is not valid JSON: ") + ex.what();
            }
        }
    }   // file closed before it is copied (Windows)

    if (!why.empty()) {
        // The next add() writes the registry from this (empty) in-memory state
        // and the rotating `.bak` survives one save only: keep the original,
        // as config.json does. It is the list of every model.
        unreadable_ = true;
        const std::string kept = JsonFileIO::preserveCorrupt(registryPath_);
        Logger::error("ImportedModelRegistry: " + registryPath_.string() + " " + why
                      + " - no model is listed"
                      + (kept.empty() ? "" : "; original kept as " + kept));
        return;
    }

    for (const auto& entry : j["models"]) {
        // Per-entry isolation: one malformed entry (wrong type, hand edit)
        // must not discard the entries that follow it.
        try {
            ImportedModel m;
            m.id         = entry.value("id",         std::string{});
            m.name       = entry.value("name",       std::string{});
            m.arch       = entry.value("arch",       std::string{});
            m.onnxPath   = resolveStoredPath(entry.value("onnxPath", std::string{}));
            m.importedAt = entry.value("importedAt", std::string{});
            if (m.id.empty()) continue;
            if (exists(m.id)) {
                Logger::info("ImportedModelRegistry: ignoring duplicate id '" + m.id + "'");
                continue;
            }
            std::error_code ec;
            if (m.onnxPath.empty() || !std::filesystem::exists(m.onnxPath, ec)) {
                Logger::error("ImportedModelRegistry: model '"
                              + (m.name.empty() ? m.id : m.name)
                              + "' is registered but its folder is missing: "
                              + m.onnxPath.string());
                missing_.push_back({m.id, m.name.empty() ? m.id : m.name, m.onnxPath});
                unresolved_.push_back(entry.dump());
                continue;
            }
            // A model of before the engine: not one this app runs. Kept in the
            // file like a missing one, and said (the Models page, `list`).
            if (import_plan::modelFormat(m.onnxPath) != model_format::kEngine) {
                Logger::warn("ImportedModelRegistry: model '" + (m.name.empty() ? m.id : m.name)
                             + "' was imported by an earlier version of the app (ONNX): import its file again. "
                             + m.onnxPath.string());
                outdated_.push_back({m.id, m.name.empty() ? m.id : m.name, m.onnxPath});
                unresolved_.push_back(entry.dump());
                continue;
            }
            m.capabilities = loadCapabilities(m.onnxPath);
            models_.push_back(std::move(m));
        } catch (const std::exception& ex) {
            Logger::error(std::string("ImportedModelRegistry: skipping malformed entry: ") + ex.what());
            unresolved_.push_back(entry.dump());
        }
    }
}

std::vector<std::string> ImportedModelRegistry::rebuildFromFolders() {
    std::vector<std::string> added;
    for (const import_plan::FinishedExport& found : import_plan::finishedExports(registryDir())) {
        const auto sameId = [&](const MissingModel& m) { return m.id == found.id; };
        const bool known = exists(found.id)
            || std::any_of(missing_.begin(), missing_.end(), sameId)
            || std::any_of(outdated_.begin(), outdated_.end(), sameId);
        if (known) continue;
        ImportedModel m;
        m.id           = found.id;
        m.name         = found.id;
        m.arch         = found.arch;
        m.onnxPath     = found.dir;
        m.importedAt   = utcNow();
        m.capabilities = loadCapabilities(found.dir);
        models_.push_back(std::move(m));
        added.push_back(found.id);
    }
    if (!added.empty()) save();
    return added;
}

bool ImportedModelRegistry::forget(const std::string& id) {
    refreshFromDisk();
    if (std::none_of(missing_.begin(), missing_.end(), [&](const MissingModel& m) { return m.id == id; }))
        return false;
    std::erase_if(missing_, [&](const MissingModel& m) { return m.id == id; });
    std::erase_if(unresolved_, [&](const std::string& raw) {
        const auto j = nlohmann::json::parse(raw, nullptr, false);
        return j.is_object() && j.contains("id") && j["id"].is_string() && j["id"].get<std::string>() == id;
    });
    save();
    Logger::info("ImportedModelRegistry: model '" + id + "' forgotten (its folder was missing)");
    return true;
}

void ImportedModelRegistry::save() const {
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& m : models_) {
        arr.push_back({
            {"id",         m.id},
            {"name",       m.name},
            {"arch",       m.arch},
            {"onnxPath",   storedPath(m.onnxPath)},
            {"importedAt", m.importedAt.empty() ? utcNow() : m.importedAt},
        });
    }
    for (const auto& raw : unresolved_) {
        auto j = nlohmann::json::parse(raw, nullptr, false);
        if (!j.is_discarded()) arr.push_back(std::move(j));
    }
    JsonFileIO::atomicWrite(registryPath_, nlohmann::json{{"models", arr}}, 2);
}
