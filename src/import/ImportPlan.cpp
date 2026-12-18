#include "ImportPlan.hpp"
#include "../family/ModelFamily.hpp"
#include "../family/ModelFormat.hpp"
#include "../platform/AtomicFile.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace import_plan {

namespace fs = std::filesystem;

SourceFingerprint fingerprintOf(const fs::path& source) {
    SourceFingerprint fp;
    fp.size  = fs::file_size(source);
    fp.mtime = std::chrono::duration_cast<std::chrono::seconds>(
                   fs::last_write_time(source).time_since_epoch()).count();
    fp.path  = source.string();
    return fp;
}

std::optional<SourceFingerprint> readFingerprint(const fs::path& modelDir) {
    try {
        std::ifstream f(modelDir / kFingerprintFile);
        if (!f) return std::nullopt;
        const auto j = nlohmann::json::parse(f);
        SourceFingerprint fp;
        fp.size  = j.at("size").get<std::uintmax_t>();
        fp.mtime = j.at("mtime").get<std::int64_t>();
        fp.path  = j.value("path", std::string{});
        // Absent in a record written before the hash existed.
        if (const auto it = j.find("sha256"); it != j.end() && it->is_string())
            fp.sha256 = it->get<std::string>();
        return fp;
    } catch (...) {
        return std::nullopt;   // absent, truncated or wrong-typed: unknown origin
    }
}

failure::Result<void> writeFingerprint(const fs::path& modelDir, const SourceFingerprint& fp) {
    const fs::path path = modelDir / kFingerprintFile;
    nlohmann::json j;
    j["size"]  = fp.size;
    j["mtime"] = fp.mtime;
    j["path"]  = fp.path;
    if (!fp.sha256.empty()) j["sha256"] = fp.sha256;
    // Never cut: a cut record is read as "unknown origin" (C3).
    if (!platform::writeFileAtomic(path, j.dump(2)))
        return failure::input("cannot write " + path.string());
    return {};
}

// model.json as an object, or a discarded value.
static nlohmann::json readModelJson(const fs::path& modelDir) {
    std::ifstream f(modelDir / "model.json");
    if (!f) return nlohmann::json(nlohmann::json::value_t::discarded);
    return nlohmann::json::parse(f, nullptr, false);
}

static int formatOf(const nlohmann::json& j) {
    const auto format = j.is_object() ? j.find("format") : j.end();
    return format != j.end() && format->is_number_integer() ? format->get<int>() : model_format::kOnnx;
}

int modelFormat(const fs::path& modelDir) { return formatOf(readModelJson(modelDir)); }

bool exportFinished(const fs::path& modelDir) {
    const nlohmann::json j = readModelJson(modelDir);
    return formatOf(j) == model_format::kEngine && j.contains("capabilities") && j["capabilities"].is_object();
}

// An ONNX graph directly in the folder: what an export of before the engine
// wrote there, one file per part.
static bool holdsOnnxGraphs(const fs::path& dir) {
    std::error_code ec;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec))
        if (it->path().extension() == ".onnx") return true;
    return false;
}

// A folder that can be a model: not what an import leaves beside one
// (`<id>.staging`, `<id>.old`). Any other '.' is the model's own: a model
// imported from the command line keeps its file's name (`NoobAI-XL-v1.1`).
static bool modelFolder(const fs::directory_entry& entry) {
    std::error_code ec;
    if (!entry.is_directory(ec)) return false;
    const fs::path ext = entry.path().extension();
    return ext != kStagingSuffix && ext != kReplacedSuffix;
}

std::string exportedArch(const fs::path& modelDir) {
    const nlohmann::json j = readModelJson(modelDir);
    const auto type = j.is_object() ? j.find("type") : j.end();
    if (type == j.end() || !type->is_string()) return {};
    const std::string arch = type->get<std::string>();
    return modelfamily::fromId(arch) ? arch : std::string();
}

std::vector<FinishedExport> finishedExports(const fs::path& managedDir) {
    std::vector<FinishedExport> out;
    std::error_code ec;
    for (fs::directory_iterator it(managedDir, ec), end; !ec && it != end; it.increment(ec)) {
        const fs::path& dir = it->path();
        if (!modelFolder(*it) || !exportFinished(dir)) continue;
        const std::string arch = exportedArch(dir);
        if (arch.empty()) continue;
        out.push_back({dir.filename().string(), arch, dir});
    }
    std::sort(out.begin(), out.end(),
              [](const FinishedExport& a, const FinishedExport& b) { return a.id < b.id; });
    return out;
}

std::vector<std::string> foldersLeftOut(const fs::path& managedDir) {
    std::vector<std::string> taken;
    for (const FinishedExport& found : finishedExports(managedDir)) taken.push_back(found.id);
    std::vector<std::string> out;
    std::error_code ec;
    for (fs::directory_iterator it(managedDir, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code dirEc;
        const std::string name = it->path().filename().string();
        if (!modelFolder(*it)) continue;
        if (!fs::exists(it->path() / "model.json", dirEc)) continue;
        if (std::find(taken.begin(), taken.end(), name) == taken.end()) out.push_back(name);
    }
    std::sort(out.begin(), out.end());
    return out;
}

// Names Windows keeps for devices, whatever the case and the extension: a
// folder called `con` or `aux` cannot be made there.
static bool windowsDeviceName(const std::string& id) {
    std::string up;
    for (char c : id) up += static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    if (up == "CON" || up == "PRN" || up == "AUX" || up == "NUL") return true;
    return up.size() == 4 && (up.compare(0, 3, "COM") == 0 || up.compare(0, 3, "LPT") == 0)
        && up[3] >= '1' && up[3] <= '9';
}

std::string sanitizeId(const std::string& stem) {
    std::string id;
    id.reserve(stem.size());
    for (char c : stem)
        id += (std::isalnum(static_cast<unsigned char>(c)) || c == '-') ? c : '_';
    if (id.size() > kMaxIdLength) id.resize(kMaxIdLength);
    if (windowsDeviceName(id)) id = "model_" + id;
    return id;
}

Plan planImport(const fs::path& managedDir,
                const fs::path& source,
                const SourceFingerprint& sourceFp,
                const std::vector<std::string>& registeredIds) {
    // Never an empty id: <managedDir>/"" is the managed directory itself, which
    // holds every imported model and the registry.
    std::string base = sanitizeId(source.stem().string());
    if (base.empty()) base = "model";

    // The suffix search is bounded only as a guard against a pathological
    // directory; in practice it stops at the first free or matching slot.
    // Where the script writes, once the mode is known.
    const auto finish = [&](Plan plan) {
        plan.exportDir     = plan.outDir;
        plan.resume        = plan.mode == Mode::Resume;
        plan.wipeExportDir = plan.mode == Mode::WipeAndFresh;
        if (plan.mode == Mode::Reimport) {
            plan.exportDir = managedDir / (plan.id + kStagingSuffix);
            std::error_code ec;
            if (fs::exists(plan.exportDir, ec)) {
                const auto staged = readFingerprint(plan.exportDir);
                plan.resume        = staged && staged->sameSource(sourceFp);
                plan.wipeExportDir = !plan.resume;
            }
        }
        return plan;
    };

    // A folder whose record says it was exported from this same checkpoint.
    const auto sameCheckpoint = [&](Plan plan) {
        std::error_code ec;
        const bool complete   = fs::exists(plan.outDir / "model.json", ec);
        const bool registered = std::find(registeredIds.begin(), registeredIds.end(), plan.id)
                                != registeredIds.end();
        // Not complete, with graphs of before the engine: none of it is a part
        // the conversion can keep.
        const bool ofBefore = !complete && holdsOnnxGraphs(plan.outDir);
        plan.mode = ofBefore                                      ? (registered ? Mode::Reimport : Mode::WipeAndFresh)
                  : !complete                                     ? Mode::Resume
                  : !registered && exportFinished(plan.outDir)    ? Mode::AlreadyExported
                  :                                                 Mode::Reimport;
        return finish(plan);
    };

    // By the hash, whatever the folder's name (see the header).
    if (!sourceFp.sha256.empty()) {
        std::vector<std::string> ids;
        std::error_code ec;
        for (fs::directory_iterator it(managedDir, ec), end; !ec && it != end; it.increment(ec)) {
            if (!modelFolder(*it)) continue;
            const auto existing = readFingerprint(it->path());
            if (existing && existing->size == sourceFp.size && existing->sha256 == sourceFp.sha256)
                ids.push_back(it->path().filename().string());
        }
        if (!ids.empty()) {
            Plan plan;
            plan.id     = *std::min_element(ids.begin(), ids.end());
            plan.outDir = managedDir / plan.id;
            return sameCheckpoint(plan);
        }
    }

    for (int n = 1; n < 10000; ++n) {
        Plan plan;
        plan.id     = n == 1 ? base : base + "_" + std::to_string(n);
        plan.outDir = managedDir / plan.id;

        std::error_code ec;
        if (!fs::exists(plan.outDir, ec)) {
            plan.mode = Mode::Fresh;
            return finish(plan);
        }
        const bool complete = fs::exists(plan.outDir / "model.json", ec);

        if (const auto existing = readFingerprint(plan.outDir)) {
            if (!existing->sameSource(sourceFp)) continue;   // someone else's directory
            return sameCheckpoint(plan);
        }

        // No fingerprint: only the base id may be claimed (see the header).
        if (n != 1) continue;
        const bool registered = std::find(registeredIds.begin(), registeredIds.end(), plan.id)
                                != registeredIds.end();
        plan.mode = (complete || registered) ? Mode::Reimport : Mode::WipeAndFresh;
        return finish(plan);
    }
    throw std::runtime_error("no free model id for " + base);
}

std::string controlNetId(const std::string& stem) {
    std::string id = sanitizeId(stem);
    static const std::string suffix = "_fp16";
    if (id.size() > suffix.size()
        && id.compare(id.size() - suffix.size(), suffix.size(), suffix) == 0)
        id.erase(id.size() - suffix.size());
    return id.empty() ? "controlnet" : id;
}

Plan planControlNetImport(const fs::path& controlnetDir,
                          const fs::path& source,
                          const SourceFingerprint& sourceFp) {
    Plan plan;
    plan.id        = controlNetId(source.stem().string());
    plan.outDir    = controlnetDir / plan.id;
    plan.exportDir = controlnetDir / (plan.id + kStagingSuffix);
    std::error_code ec;
    plan.mode = fs::exists(plan.outDir, ec) ? Mode::Reimport : Mode::Fresh;
    if (fs::exists(plan.exportDir, ec)) {
        const auto staged = readFingerprint(plan.exportDir);
        plan.resume        = staged && staged->sameSource(sourceFp);
        plan.wipeExportDir = !plan.resume;
    }
    return plan;
}

// A model's or a ControlNet's description: the folder is one, not a half-made export.
static bool holdsModel(const fs::path& dir) {
    std::error_code ec;
    return fs::exists(dir / "model.json", ec) || fs::exists(dir / "controlnet.json", ec);
}

Installed installStaged(const fs::path& outDir, const fs::path& stagingDir) {
    std::error_code ec;
    if (fs::exists(outDir, ec)) return swapStaged(outDir, stagingDir);
    fs::rename(stagingDir, outDir, ec);
    if (ec) return {Installed::State::Unchanged, ec.message(), {}};
    return {};
}

bool madeByImport(const fs::path& dir) {
    std::error_code ec;
    return fs::exists(dir / kFingerprintFile, ec) || holdsModel(dir);
}

Installed swapStaged(const fs::path& outDir, const fs::path& stagingDir) {
    fs::path replaced = outDir;
    replaced += kReplacedSuffix;
    std::error_code ec;
    // Left by a swap that was interrupted. One that no import made is not
    // ours to delete: the rename below then fails and nothing has changed.
    // So does one of ours that could not be deleted.
    if (madeByImport(replaced)) fs::remove_all(replaced, ec);
    fs::rename(outDir, replaced, ec);
    if (ec) return {Installed::State::Unchanged, ec.message(), {}};   // nothing has changed
    fs::rename(stagingDir, outDir, ec);
    if (ec) {
        const std::string why = ec.message();
        fs::rename(replaced, outDir, ec);   // put the old model back
        if (ec)
            return {Installed::State::LeftAside,
                    why + "; and the old one could not be moved back (" + ec.message() + ")", replaced};
        return {Installed::State::Unchanged, why, {}};
    }
    // The new model is in place; a leftover of the old one is only disk space.
    fs::remove_all(replaced, ec);
    return {};
}

ReplacedRecovery recoverReplaced(const fs::path& managedDir) {
    std::vector<fs::path> found;
    std::error_code ec;
    for (fs::directory_iterator it(managedDir, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code dirEc;
        if (it->is_directory(dirEc) && it->path().extension() == kReplacedSuffix
            && madeByImport(it->path()))
            found.push_back(it->path());
    }
    ReplacedRecovery out;
    for (const fs::path& old : found) {
        fs::path model = old;
        model.replace_extension();          // `<id>.old` → `<id>`
        const std::string id = model.filename().string();
        std::error_code opEc;
        if (!fs::exists(model, opEc)) {
            fs::rename(old, model, opEc);
            (opEc ? out.kept : out.restored).push_back(id);
        } else if (holdsModel(model)) {
            fs::remove_all(old, opEc);
            (opEc ? out.kept : out.removed).push_back(id);
        } else {
            out.kept.push_back(id);
        }
    }
    std::sort(out.restored.begin(), out.restored.end());
    std::sort(out.removed.begin(), out.removed.end());
    std::sort(out.kept.begin(), out.kept.end());
    return out;
}

std::vector<std::string> removeStagingDirs(const fs::path& managedDir) {
    std::vector<fs::path> found;
    std::error_code ec;
    for (fs::directory_iterator it(managedDir, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code dirEc;
        // The fingerprint is written before the export starts: a folder without
        // it was not made by an import, whatever its name.
        if (it->is_directory(dirEc) && it->path().extension() == kStagingSuffix
            && fs::exists(it->path() / kFingerprintFile, dirEc))
            found.push_back(it->path());
    }
    std::vector<std::string> removed;
    for (const fs::path& dir : found) {
        std::error_code rmEc;
        fs::remove_all(dir, rmEc);
        if (!rmEc) removed.push_back(dir.filename().string());
    }
    std::sort(removed.begin(), removed.end());
    return removed;
}

std::string runHeader(const std::string& dateTime,
                      const std::string& checkpointFile, bool resume) {
    return "===== import " + dateTime + " | " + checkpointFile + " | "
         + (resume ? "resume" : "full") + " =====";
}

std::string statusLine(const std::vector<std::string>& outputLines) {
    const auto isWarning = [](const std::string& l) {
        const auto py = l.find(".py:");
        return py != std::string::npos && l.find("Warning: ", py) != std::string::npos;
    };
    for (std::size_t i = outputLines.size(); i-- > 0;) {
        const std::string& l = outputLines[i];
        if (isWarning(l)) continue;
        const bool sourceLine = i > 0 && isWarning(outputLines[i - 1])
                             && !l.empty() && (l[0] == ' ' || l[0] == '\t');
        if (sourceLine) continue;
        return l;
    }
    return {};
}

ArchRow archRow(const SafetensorsInfo& info) {
    if (info.valid && info.modelType == SafetensorsInfo::ModelType::LoRA)
        return {"LoRA  \xc2\xb7  not imported here (put it in the LoRA folder)", false};
    const bool isControlNet = info.valid && info.modelType == SafetensorsInfo::ModelType::ControlNet;
    const bool familyKnown  = info.valid && info.architecture != SafetensorsInfo::Architecture::Unknown;
    if (!familyKnown && !isControlNet) return {"Auto-detected from file on import", false};
    std::string text;
    if (isControlNet) text = "ControlNet  \xc2\xb7  ";
    if (familyKnown)  text += std::string(info.architectureName()) + "  \xc2\xb7  ";
    return {text + info.dtype + "   (auto-detected)", true};
}

std::optional<ExportStep> exportStepOf(const std::string& line) {
    const auto space = [&](std::size_t i) { return std::isspace(static_cast<unsigned char>(line[i])) != 0; };
    const auto digit = [&](std::size_t i) { return std::isdigit(static_cast<unsigned char>(line[i])) != 0; };
    std::size_t i = 0;
    while (i < line.size() && space(i)) ++i;
    if (i < line.size() && line[i] == '[') ++i;
    while (i < line.size() && space(i)) ++i;
    const std::size_t d0 = i;
    while (i < line.size() && digit(i)) ++i;
    if (i == d0 || i >= line.size() || line[i] != '/') return std::nullopt;
    ExportStep out;
    out.step = std::atoi(line.substr(d0, i - d0).c_str());
    ++i;
    const std::size_t d1 = i;
    while (i < line.size() && digit(i)) ++i;
    if (i == d1) return std::nullopt;
    out.total = std::atoi(line.substr(d1, i - d1).c_str());
    if (out.total <= 0 || out.total > 12 || out.step < 0 || out.step > out.total) return std::nullopt;
    // The name: what follows, up to the closing bracket, without the spaces around it.
    while (i < line.size() && space(i)) ++i;
    std::size_t end = line.find(']', i);
    if (end == std::string::npos) end = line.size();
    while (end > i && space(end - 1)) --end;
    out.name = line.substr(i, end - i);
    return out;
}

} // namespace import_plan
