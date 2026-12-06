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
    Reimport,       // same source (or a model predating fingerprints): the model
                    // exists; the new export is made next to it and swapped in
    WipeAndFresh,   // unfinished export of unknown origin: delete it, then export
};

inline constexpr const char* kStagingSuffix  = ".staging";
inline constexpr const char* kReplacedSuffix = ".old";

struct Plan {
    std::string           id;
    std::filesystem::path outDir;      // where the model lives once imported
    Mode                  mode = Mode::Fresh;

    // Where the export script writes. `outDir`, except for Mode::Reimport: an
    // existing model is never written over. Its new export goes to
    // `<outDir>.staging` and replaces it only when it is complete
    // (swapStaged()), so a cancelled or failed re-import leaves the model as it
    // was. A model id never contains a '.', so no model can own that name.
    std::filesystem::path exportDir;
    // Skip the components `exportDir` already holds: an unfinished export of
    // this same checkpoint (Mode::Resume, or a re-import whose staging
    // directory is left from an earlier attempt).
    bool resume = false;
    // Empty `exportDir` first: Mode::WipeAndFresh, or a staging directory left
    // by the re-import of another file.
    bool wipeExportDir = false;

    bool staged() const { return exportDir != outDir; }
};

// Decide the id / directory / mode for importing `source` into `managedDir`.
//
//   <id>/ absent                         → Fresh
//   fingerprint matches, no model.json   → Resume
//   fingerprint matches, model.json      → Reimport
//   fingerprint differs                  → a different model: try <id>_2, <id>_3, …
//   no fingerprint, model.json           → Reimport (imported before
//                                          fingerprints existed; keeps its id so
//                                          presets and the re-import flow still work)
//   no fingerprint, no model.json        → WipeAndFresh, unless the id is in
//                                          `registeredIds` (then Reimport:
//                                          never delete a model the user can select)
//
// The two "no fingerprint" rules apply to the base id only; a suffixed directory
// is reused only on a fingerprint match.
//
// Reimport then looks at `<id>.staging`: absent → a full export into it; left by
// an earlier attempt on this same checkpoint → resumed; anything else → emptied.
Plan planImport(const std::filesystem::path& managedDir,
                const std::filesystem::path& source,
                const SourceFingerprint& sourceFp,
                const std::vector<std::string>& registeredIds = {});

// A ControlNet: where it goes inside `controlnetDir` (config.controlnetDir).
//
// The id is the sanitized file stem without a final `_fp16`: the export is
// fp16 whatever the file was, and the two published files of one ControlNet
// are then one ControlNet. There is no `_2`: the same name imported again
// replaces the ControlNet and keeps its id, which is what presets and the
// generation data of the images refer to.
//
// The export always goes to `<id>.staging`, which becomes `<id>` only when it
// is complete (installStaged()): controlnet::scan() never lists a half-made
// folder. `mode` is Fresh or Reimport (the ControlNet exists). A staging
// folder left by an earlier attempt on this same file is resumed, any other is
// emptied.
std::string controlNetId(const std::string& stem);
Plan planControlNetImport(const std::filesystem::path& controlnetDir,
                          const std::filesystem::path& source,
                          const SourceFingerprint& sourceFp);

// End of a staged export: `stagingDir` becomes `outDir`, by swapStaged() when
// `outDir` exists and by a plain rename when it does not. Throws like it.
void installStaged(const std::filesystem::path& outDir, const std::filesystem::path& stagingDir);

// End of a staged re-import: `stagingDir` becomes `outDir`. The model that was
// there is moved aside first (`<outDir>.old`) and deleted last, and is put back
// if the new one cannot be moved in, so `outDir` holds a whole model at every
// step but between the two renames. Nothing may have a file of `outDir` open
// (Windows refuses the rename): the caller unloads the model first.
// Throws std::filesystem::filesystem_error; `outDir` is then the old model and
// `stagingDir` is untouched.
void swapStaged(const std::filesystem::path& outDir, const std::filesystem::path& stagingDir);

// App start: delete every `<id>.staging` directory of `managedDir`, left by a
// re-import that was cancelled or failed. A resume from one is therefore only
// possible within the session that made it. Only a directory that holds the
// fingerprint file (written before an export starts) is deleted: the ControlNet
// folder is a setting, and a `something.staging` put there by another tool is
// not ours. `<id>.old` is left alone: after an interrupted swap it can hold the
// only copy of a model. Returns the names of the directories removed; one that
// cannot be removed is skipped. Never throws.
std::vector<std::string> removeStagingDirs(const std::filesystem::path& managedDir);

// First line a run writes to `export.log`. The file is appended across runs (a
// resume needs the first half), so this line is what separates one import from
// the next: `===== import <date time> | <checkpoint file> | full / resume =====`.
std::string runHeader(const std::string& dateTime,
                      const std::string& checkpointFile, bool resume);

// The line of the script output to show as the dialog's live status: the last
// one that is not a Python warning. A warning is two lines, the location
// (`...\file.py:1109: TracerWarning: ...`) and the source line it points at
// (`  if dim % default_overall_up_factor != 0:`), and the export prints dozens.
// Empty when there is no other line.
std::string statusLine(const std::vector<std::string>& outputLines);

} // namespace import_plan
