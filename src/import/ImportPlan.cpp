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
    for (int n = 1; n < 10000; ++n) {
        Plan plan;
        plan.id     = n == 1 ? base : base + "_" + std::to_string(n);
        plan.outDir = managedDir / plan.id;

        std::error_code ec;
        if (!fs::exists(plan.outDir, ec)) {
            plan.mode = Mode::Fresh;
            return plan;
        }
        const bool complete = fs::exists(plan.outDir / "model.json", ec);

        if (const auto existing = readFingerprint(plan.outDir)) {
            if (!existing->sameSource(sourceFp)) continue;   // someone else's directory
            plan.mode = complete ? Mode::ReimportInPlace : Mode::Resume;
            return plan;
        }

        // No fingerprint: only the base id may be claimed (see the header).
        if (n != 1) continue;
        const bool registered = std::find(registeredIds.begin(), registeredIds.end(), plan.id)
                                != registeredIds.end();
        plan.mode = (complete || registered) ? Mode::ReimportInPlace : Mode::WipeAndFresh;
        return plan;
    }
    throw std::runtime_error("no free model id for " + base);
}

std::string runHeader(const std::string& dateTime,
                      const std::string& checkpointFile, Mode mode) {
    return "===== import " + dateTime + " | " + checkpointFile + " | "
         + (mode == Mode::Resume ? "resume" : "full") + " =====";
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
