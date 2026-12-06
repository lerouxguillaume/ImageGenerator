#include "ImportPlan.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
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
        return fp;
    } catch (...) {
        return std::nullopt;   // absent, truncated or wrong-typed: unknown origin
    }
}

void writeFingerprint(const fs::path& modelDir, const SourceFingerprint& fp) {
    const fs::path path = modelDir / kFingerprintFile;
    nlohmann::json j;
    j["size"]  = fp.size;
    j["mtime"] = fp.mtime;
    j["path"]  = fp.path;
    std::ofstream f(path, std::ios::trunc);
    f << j.dump(2);
    f.flush();
    if (!f) throw std::runtime_error("cannot write " + path.string());
}

std::string sanitizeId(const std::string& stem) {
    std::string id;
    id.reserve(stem.size());
    for (char c : stem)
        id += (std::isalnum(static_cast<unsigned char>(c)) || c == '-') ? c : '_';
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
            plan.mode = complete ? Mode::Reimport : Mode::Resume;
            return finish(plan);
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

void installStaged(const fs::path& outDir, const fs::path& stagingDir) {
    std::error_code ec;
    if (fs::exists(outDir, ec)) swapStaged(outDir, stagingDir);
    else                        fs::rename(stagingDir, outDir);
}

void swapStaged(const fs::path& outDir, const fs::path& stagingDir) {
    fs::path replaced = outDir;
    replaced += kReplacedSuffix;
    fs::remove_all(replaced);          // left by a swap that was interrupted
    fs::rename(outDir, replaced);      // throws: nothing has changed
    try {
        fs::rename(stagingDir, outDir);
    } catch (...) {
        std::error_code ec;
        fs::rename(replaced, outDir, ec);   // put the old model back
        throw;
    }
    // The new model is in place; a leftover of the old one is only disk space.
    std::error_code ec;
    fs::remove_all(replaced, ec);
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

} // namespace import_plan
