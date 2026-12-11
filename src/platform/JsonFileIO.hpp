#pragma once

#include <algorithm>
#include <cerrno>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <type_traits>

namespace JsonFileIO {

// ── A backup held after a repair ─────────────────────────────────────────────
// After a load that had to repair the file (preserveCorrupt), the `.bak` on
// disk is the last good copy, and the next saves write what the repair made
// (defaults, a shorter list). The rotating `.bak` would then be replaced by that
// at the second save (QA pass 18: two saves when the Generate screen opens).
// So the `.bak` of a repaired file is held: atomicWrite leaves it alone for the
// rest of the process. Not released by a clean load: the registry is read again
// whenever its file changes, so right after the repair's own saves. At the next
// start the backup rotates again; `.corrupt` still holds the original.
// releaseBackup is for the tests, which repair the same file several times.
namespace detail {
inline std::mutex& heldMutex() { static std::mutex m; return m; }
inline std::set<std::string>& held() { static std::set<std::string> s; return s; }
inline std::string heldKey(const std::filesystem::path& path) {
    std::error_code ec;
    const auto abs = std::filesystem::absolute(path, ec);
    return (ec ? path : abs).lexically_normal().string();
}
} // namespace detail

inline void holdBackup(const std::filesystem::path& path) {
    std::lock_guard<std::mutex> lock(detail::heldMutex());
    detail::held().insert(detail::heldKey(path));
}

inline void releaseBackup(const std::filesystem::path& path) {
    std::lock_guard<std::mutex> lock(detail::heldMutex());
    detail::held().erase(detail::heldKey(path));
}

inline bool backupHeld(const std::filesystem::path& path) {
    std::lock_guard<std::mutex> lock(detail::heldMutex());
    return detail::held().count(detail::heldKey(path)) > 0;
}

namespace detail {
// Why a step of the write failed, for the log: the step, the file and the
// system's own reason when it gave one (errno, which the streams set in
// practice and do not promise). The stream's own exception said only
// "basic_ios::clear: iostream error", under a banner that sends the user to
// the log for the reason (QA pass 35b).
inline std::string writeFailure(const char* step, const std::filesystem::path& file, int error) {
    std::string text = std::string(step) + " " + file.string();
    if (error != 0) text += ": " + std::generic_category().message(error);
    return text;
}
} // namespace detail

inline void atomicWrite(const std::filesystem::path& path,
                        const nlohmann::json&       json,
                        int                         indent,
                        bool                        keepBackup = true) {
    if (path.empty())
        throw std::logic_error("empty JSON output path");

    const std::filesystem::path parent = path.parent_path();
    if (!parent.empty())
        std::filesystem::create_directories(parent);

    std::filesystem::path tmp = path;
    tmp += ".tmp";
    std::filesystem::path bak = path;
    bak += ".bak";

    try {
        {
            const std::string text = json.dump(indent);
            errno = 0;
            std::ofstream f(tmp, std::ios::out | std::ios::trunc);
            if (!f) throw std::runtime_error(detail::writeFailure("cannot open for writing", tmp, errno));
            f << text;
            f.flush();
            if (!f) throw std::runtime_error(detail::writeFailure("cannot write", tmp, errno));
            f.close();
            if (f.fail()) throw std::runtime_error(detail::writeFailure("cannot write", tmp, errno));
        }

        // A file that is not JSON at all (cut short, emptied) is not a backup:
        // the `.bak` of the save before stays, it is the last good copy.
        // (preserveCorrupt keeps the broken file itself, as `.corrupt`.)
        const auto reads = [&path] {
            std::ifstream f(path);
            return f && nlohmann::json::accept(f);
        };
        // A held backup (above) is the last good copy: not replaced.
        if (keepBackup && !backupHeld(path) && std::filesystem::exists(path) && reads()) {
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

// ── Lenient reads ─────────────────────────────────────────────────────────────
// A hand-edited file with one wrong-typed value must cost the user that one
// value, not the whole file.

namespace detail {
template <typename T>
bool typeMatches(const nlohmann::json& v) {
    if constexpr (std::is_same_v<T, bool>)             return v.is_boolean();
    else if constexpr (std::is_same_v<T, std::string>) return v.is_string();
    else if constexpr (std::is_unsigned_v<T>)          return v.is_number_unsigned();
    else if constexpr (std::is_integral_v<T>)          return v.is_number_integer();
    else if constexpr (std::is_floating_point_v<T>)    return v.is_number();
    else                                               return false;
}
} // namespace detail

// Assigns obj[key] to `out` when the key is present with a compatible type.
// An absent key leaves `out` untouched. A wrong-typed value also leaves `out`
// untouched and increments `skipped`, so the caller knows data was dropped.
template <typename T>
void readField(const nlohmann::json& obj, const char* key, T& out, int& skipped) {
    if (!obj.is_object()) return;
    const auto it = obj.find(key);
    if (it == obj.end()) return;
    if (!detail::typeMatches<T>(*it)) { ++skipped; return; }
    out = it->template get<T>();
}

namespace detail {
inline bool sameBytes(const std::filesystem::path& a, const std::filesystem::path& b) {
    std::error_code ea, eb;
    if (std::filesystem::file_size(a, ea) != std::filesystem::file_size(b, eb) || ea || eb) return false;
    std::ifstream fa(a, std::ios::binary), fb(b, std::ios::binary);
    if (!fa || !fb) return false;
    return std::equal(std::istreambuf_iterator<char>(fa), std::istreambuf_iterator<char>(),
                      std::istreambuf_iterator<char>(fb), std::istreambuf_iterator<char>());
}
} // namespace detail

// Copies `path` to `<path>.corrupt`, and holds its `.bak` (holdBackup). Call
// after a load that dropped anything: the next saves rewrite `path` from the
// in-memory state. The copy of an earlier repair is not replaced (QA pass 17):
// the new one is `<path>.corrupt.2`, then `.3`... unless the last copy already
// holds these very bytes (a broken file read at two starts with no save
// between). Best-effort; returns the copy's path, "" when it could not be made
// (the backup is held all the same).
inline std::string preserveCorrupt(const std::filesystem::path& path) {
    holdBackup(path);
    const auto name = [&path](int n) {
        std::filesystem::path p = path;
        p += n == 1 ? std::string(".corrupt") : ".corrupt." + std::to_string(n);
        return p;
    };
    std::error_code ec;
    int n = 1;
    while (std::filesystem::exists(name(n), ec)) ++n;
    if (n > 1 && detail::sameBytes(path, name(n - 1))) return name(n - 1).string();
    const std::filesystem::path dst = name(n);
    ec.clear();
    std::filesystem::copy_file(path, dst, ec);
    return ec ? std::string() : dst.string();
}

} // namespace JsonFileIO
