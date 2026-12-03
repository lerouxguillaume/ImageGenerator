#pragma once
// Where an import goes and whether it may reuse what is already on disk.
// Headless (filesystem + JSON only) so the rules are covered by the domain tests.
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace import_plan {

// Identifies the checkpoint an output directory was exported from. Two imports
// are "the same model" when size and mtime match; the path is informational, so
// moving the checkpoint to another folder does not make it a different model.
struct SourceFingerprint {
    std::uintmax_t size  = 0;
    std::int64_t   mtime = 0;   // seconds, filesystem clock
    std::string    path;        // as given at import time; not compared

    bool sameSource(const SourceFingerprint& o) const {
        return size == o.size && mtime == o.mtime;
    }
};

inline constexpr const char* kFingerprintFile = "import_source.json";

// Throws std::filesystem::filesystem_error if the source cannot be stat'ed.
SourceFingerprint fingerprintOf(const std::filesystem::path& source);

// nullopt when the file is absent or unusable (never throws).
std::optional<SourceFingerprint> readFingerprint(const std::filesystem::path& modelDir);

// Throws std::runtime_error if the file cannot be written.
void writeFingerprint(const std::filesystem::path& modelDir, const SourceFingerprint& fp);

// File stem → directory-safe id: every byte that is not [A-Za-z0-9-] becomes '_'.
// Not injective ("my model" and "my_model", any non-ASCII name), which is why
// planImport() checks the fingerprint before reusing a directory.
std::string sanitizeId(const std::string& stem);

enum class Mode {
    Fresh,          // directory absent: plain export
    Resume,         // same source, export unfinished: skip completed components
    ReimportInPlace,// same source (or a model predating fingerprints): full re-export
    WipeAndFresh,   // unfinished export of unknown origin: delete it, then export
};

struct Plan {
    std::string           id;
    std::filesystem::path outDir;
    Mode                  mode = Mode::Fresh;
};

// Decide the id / directory / mode for importing `source` into `managedDir`.
//
//   <id>/ absent                         → Fresh
//   fingerprint matches, no model.json   → Resume
//   fingerprint matches, model.json      → ReimportInPlace
//   fingerprint differs                  → a different model: try <id>_2, <id>_3, …
//   no fingerprint, model.json           → ReimportInPlace (imported before
//                                          fingerprints existed; keeps its id so
//                                          presets and the re-import flow still work)
//   no fingerprint, no model.json        → WipeAndFresh, unless the id is in
//                                          `registeredIds` (then ReimportInPlace:
//                                          never delete a model the user can select)
//
// The two "no fingerprint" rules apply to the base id only; a suffixed directory
// is reused only on a fingerprint match.
Plan planImport(const std::filesystem::path& managedDir,
                const std::filesystem::path& source,
                const SourceFingerprint& sourceFp,
                const std::vector<std::string>& registeredIds = {});

// First line a run writes to `export.log`. The file is appended across runs (a
// resume needs the first half), so this line is what separates one import from
// the next: `===== import <date time> | <checkpoint file> | full / resume =====`.
std::string runHeader(const std::string& dateTime,
                      const std::string& checkpointFile, Mode mode);

// The line of the script output to show as the dialog's live status: the last
// one that is not a Python warning. A warning is two lines, the location
// (`...\file.py:1109: TracerWarning: ...`) and the source line it points at
// (`  if dim % default_overall_up_factor != 0:`), and the export prints dozens.
// Empty when there is no other line.
std::string statusLine(const std::vector<std::string>& outputLines);

} // namespace import_plan
