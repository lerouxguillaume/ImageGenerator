#pragma once

#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace JsonFileIO {

inline void atomicWrite(const std::filesystem::path& path,
                        const nlohmann::json&       json,
                        int                         indent,
                        bool                        keepBackup = true) {
    if (path.empty())
        throw std::runtime_error("empty JSON output path");

    const std::filesystem::path parent = path.parent_path();
    if (!parent.empty())
        std::filesystem::create_directories(parent);

    std::filesystem::path tmp = path;
    tmp += ".tmp";
    std::filesystem::path bak = path;
    bak += ".bak";

    try {
        {
            std::ofstream f;
            f.exceptions(std::ios::badbit | std::ios::failbit);
            f.open(tmp, std::ios::out | std::ios::trunc);
            f << json.dump(indent);
            f.flush();
            f.close();
        }

        if (keepBackup && std::filesystem::exists(path)) {
            // Delete any existing backup first: some Windows shared-folder
            // filesystems reject copy_file's overwrite_existing and fail with
            // "File exists", so copy into a guaranteed-absent destination.
            std::error_code rmec;
            std::filesystem::remove(bak, rmec);
            // Best-effort: a backup that cannot be written must not abort the
            // save of the new content.
            std::error_code cpec;
            std::filesystem::copy_file(
                path,
                bak,
                std::filesystem::copy_options::overwrite_existing,
                cpec);
        }

        // rename overwrites the target on compliant filesystems; on shared
        // folders that reject an in-place replace, fall back to remove+rename
        // (the .bak we just wrote covers the brief window where path is absent).
        std::error_code mvec;
        std::filesystem::rename(tmp, path, mvec);
        if (mvec) {
            std::filesystem::remove(path);
            std::filesystem::rename(tmp, path);
        }
    } catch (...) {
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
        throw;
    }
}

} // namespace JsonFileIO
