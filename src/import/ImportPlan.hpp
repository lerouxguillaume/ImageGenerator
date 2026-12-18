#pragma once
// Where an import goes and whether it may reuse what is already on disk.
// Headless (filesystem + JSON only) so the rules are covered by the domain tests.
#include "../failure/Failure.hpp"
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "SafetensorsInspector.hpp"

namespace import_plan {

// Identifies the checkpoint an output directory was exported from. Two imports
// are "the same model" when the size and the SHA-256 of the file match: the
// name, the folder and the date of the file do not count, so a checkpoint that
// was moved, copied or renamed is still the same model. The date used to
// decide, and the Windows build reads it one hour off across a change of
// summer time: the same file could be imported again as another model.
// A record written before the hash existed has none: for it, and for a
// fingerprint that was not hashed (fingerprintOf() alone), size and mtime
// decide as they did.
struct SourceFingerprint {
    std::uintmax_t size  = 0;
    std::int64_t   mtime = 0;   // seconds, filesystem clock; decides only without a hash
    std::string    path;        // as given at import time; not compared
    std::string    sha256;      // 64 lowercase hex characters; empty = not known

    bool sameSource(const SourceFingerprint& o) const {
        if (size != o.size) return false;
        if (!sha256.empty() && !o.sha256.empty()) return sha256 == o.sha256;
        return mtime == o.mtime;
    }
};

inline constexpr const char* kFingerprintFile = "import_source.json";

// Size, date and path: the file is not read, `sha256` is left empty (the
// importer fills it with sha256::ofFile(), on its own thread).
// Throws std::filesystem::filesystem_error if the source cannot be stat'ed.
SourceFingerprint fingerprintOf(const std::filesystem::path& source);

// nullopt when the file is absent or unusable (never throws).
std::optional<SourceFingerprint> readFingerprint(const std::filesystem::path& modelDir);

// An Input failure if the file cannot be written.
failure::Result<void> writeFingerprint(const std::filesystem::path& modelDir, const SourceFingerprint& fp);

// The longest id. The id is a folder name, and Windows refuses a path over 260
// characters: a long file name could push `<id>.staging\text_encoder_2.onnx.data`
// past it. Every id met so far is under 40.
inline constexpr std::size_t kMaxIdLength = 80;

// File stem → directory-safe id: every byte that is not [A-Za-z0-9-] becomes '_',
// the result is cut at kMaxIdLength, and a name Windows keeps for a device
// (`con`, `aux`, `nul`, `com1`…, in any case) gets the prefix `model_`.
// Not injective ("my model" and "my_model", any non-ASCII name, two long names
// with the same start), which is why planImport() checks the fingerprint before
// reusing a directory.
std::string sanitizeId(const std::string& stem);

enum class Mode {
    Fresh,          // directory absent: plain export
    Resume,         // same source, export unfinished: skip completed components
    Reimport,       // same source (or a model predating fingerprints): the model
                    // exists; the new export is made next to it and swapped in
    WipeAndFresh,   // unfinished export of unknown origin: delete it, then export
    AlreadyExported,// same source, the export ran to its end, and the registry
                    // does not list it: nothing is exported, the folder is
                    // registered as it is
};

// The format `model.json` of a folder says (model_format, src/family/
// ModelFormat.hpp): kOnnx when it names none, when it cannot be read and when
// there is no such file, as the exports of before the engine had none. Never
// throws.
int modelFormat(const std::filesystem::path& modelDir);

// True when the import in `modelDir` ran to its end, in the format this app
// runs: `model.json` says the engine's format and holds the `capabilities`
// block. The conversion writes the file last and whole; an ONNX export of
// before wrote it early and the block last, and is not "finished" here
// whatever it holds: it is imported again. Never throws.
bool exportFinished(const std::filesystem::path& modelDir);

// The family `model.json` of an export says ("sd15" | "sdxl"); "" when it
// has none, or another. Never throws.
std::string exportedArch(const std::filesystem::path& modelDir);

// A model folder whose export ran to its end, found on disk.
struct FinishedExport {
    std::string           id;     // the folder's name
    std::string           arch;   // "sd15" | "sdxl", from model.json
    std::filesystem::path dir;
};

// Every folder of `managedDir` whose export finished (exportFinished()) as an
// SD 1.5 or SDXL model, sorted by id. The fingerprint file is not asked for: a
// model imported from the command line, or before the file existed, has none,
// and the capabilities block already says that the export ended. For
// rebuilding a registry that was lost: it is NOT how the app finds its models
// (the registry is). `<id>.staging` and `<id>.old` folders are never models;
// any other '.' in a name is (a command-line import keeps its file's name).
// Never throws.
std::vector<FinishedExport> finishedExports(const std::filesystem::path& managedDir);

// The other folders of `managedDir` that hold a `model.json` (`.staging` and
// `.old` left aside as above), sorted: what a rebuild of the registry does not
// take, so that it can be said. An export that did not end, or a type the app
// does not run. Never throws.
std::vector<std::string> foldersLeftOut(const std::filesystem::path& managedDir);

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
// First, when the source's hash is known: a folder of `managedDir`, whatever
// its name, whose record has that size and hash IS this checkpoint, and is the
// one taken (Resume / Reimport / AlreadyExported as in the "fingerprint
// matches" rows). That is how a model imported from the command line into a
// folder of another name (`NoobAI-XL-v1.1`, where the dialog would name it
// `NoobAI-XL-v1_1`) is found. Several such folders: the first by name.
// Otherwise, by the name the file gives:
//
//   <id>/ absent                         → Fresh
//   fingerprint matches, no model.json   → Resume; but when the folder holds
//                                          ONNX graphs (an export of before the
//                                          engine that did not end), nothing of
//                                          it is of use: WipeAndFresh, and
//                                          Reimport when the id is in
//                                          `registeredIds` (replaced whole,
//                                          never deleted first)
//   fingerprint matches, model.json      → Reimport; but AlreadyExported when
//                                          the export is finished
//                                          (exportFinished()) and the id is not
//                                          in `registeredIds`: the export ended
//                                          and was never registered (the app
//                                          closed at that moment, the registry
//                                          was lost), so the folder is
//                                          registered, not exported again
//   fingerprint differs                  → a different model: try <id>_2, <id>_3, …
//   no fingerprint, model.json           → Reimport (imported before
//                                          fingerprints existed; keeps its id so
//                                          the settings and the re-import flow still work)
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
// replaces the ControlNet and keeps its id, which is what the settings and the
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

// True when `dir` holds what an import leaves in a folder it made: the
// fingerprint file, or the description of a model (`model.json`) or of a
// ControlNet (`controlnet.json`) for the ones made before fingerprints or by
// the scripts. What decides that a `.staging` or `.old` folder may be deleted
// or moved: the ControlNet folder is a setting, other tools may write there.
bool madeByImport(const std::filesystem::path& dir);

// How the end of a staged export went. Three states, so its own type and not
// a failure::Result: the caller words each one (ModelImporter).
struct Installed {
    enum class State {
        Done,        // `outDir` is the new export
        Unchanged,   // not done: `outDir` is as it was and `stagingDir` is untouched
        LeftAside,   // not done, and the old model could not be put back: `outDir`
                     // does not exist and the model is whole in `heldIn`
                     // (`<outDir>.old`), where recoverReplaced() finds it at the
                     // next start
    };
    State                 state = State::Done;
    std::string           why;      // the filesystem's reason, when not Done
    std::filesystem::path heldIn;   // LeftAside only

    bool done() const { return state == State::Done; }
};

// End of a staged export: `stagingDir` becomes `outDir`, by swapStaged() when
// `outDir` exists and by a plain rename when it does not.
[[nodiscard]] Installed installStaged(const std::filesystem::path& outDir,
                                      const std::filesystem::path& stagingDir);

// End of a staged re-import: `stagingDir` becomes `outDir`. The model that was
// there is moved aside first (`<outDir>.old`) and deleted last, and is put back
// if the new one cannot be moved in, so `outDir` holds a whole model at every
// step but between the two renames. Nothing may have a file of `outDir` open
// (Windows refuses the rename): the caller unloads the model first.
// A rename that fails gives Unchanged, and LeftAside in the one case where the
// old model could not be moved back. An `<outDir>.old` that is already there
// is deleted first only when an import made it (madeByImport()); another one
// makes the first rename fail, and nothing has changed.
[[nodiscard]] Installed swapStaged(const std::filesystem::path& outDir,
                                   const std::filesystem::path& stagingDir);

// App start, before removeStagingDirs(): what a swap that was interrupted left
// in `managedDir`. For each `<id>.old` an import made:
//   `<id>` absent                 → the process died between the two renames, or
//                                    the old model could not be moved back:
//                                    `<id>.old` is the only copy and becomes
//                                    `<id>` again (`restored`);
//   `<id>` holds a model          → the swap was done but for its last step:
//   (`model.json` /                 `<id>.old` is deleted (`removed`);
//    `controlnet.json`)
//   `<id>` is there without one   → an unfinished export sits where the model
//                                    was (started before this rule existed):
//                                    nothing is touched (`kept`), `<id>.old` may
//                                    be the only whole copy.
// The lists hold ids, sorted. One that cannot be moved or deleted goes to
// `kept`. Never throws.
struct ReplacedRecovery {
    std::vector<std::string> restored;
    std::vector<std::string> removed;
    std::vector<std::string> kept;
};
ReplacedRecovery recoverReplaced(const std::filesystem::path& managedDir);

// App start: delete every `<id>.staging` directory of `managedDir`, left by a
// re-import that was cancelled or failed. A resume from one is therefore only
// possible within the session that made it. Only a directory that holds the
// fingerprint file (written before an export starts) is deleted: the ControlNet
// folder is a setting, and a `something.staging` put there by another tool is
// not ours. `<id>.old` is left alone here: recoverReplaced() deals with it.
// Returns the names of the directories removed; one that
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

// The Arch row of the import dialog for what the file's header says. What the
// file is comes first, as it decides where the import goes (the ControlNet
// folder, not the models): `SD 1.5  ·  F16   (auto-detected)`, `ControlNet  ·
// SD 1.5  ·  F16   (auto-detected)`. A LoRA is not imported: the row says so and
// where it goes, as a note (`detected` false). Nothing known (no file yet, a
// file that could not be read, an unknown family): the row's standing text.
struct ArchRow {
    std::string text;
    bool        detected = false;   // drawn as a value; false: as a note
};
ArchRow archRow(const SafetensorsInfo& info);

// ── The import script's PROGRESS: lines ──────────────────────────────────────
// Where scripts/import_model.py says it is (the <what> of a PROGRESS: line,
// read by script_protocol::parse). "converting" (a model) and
// "exporting_controlnet" are one step. "verifying" is said by no script since
// the import converts (the check by a run comes back with the engine,
// roadmap_engine.md step 2). Other: "done", and a step of a newer script, which
// moves nothing.
enum class ScriptStep { Analyzing, Exporting, Validating, Verifying, Other };
constexpr ScriptStep scriptStepOf(std::string_view what) {
    if (what == "analyzing") return ScriptStep::Analyzing;
    if (what == "converting" || what.starts_with("exporting")) return ScriptStep::Exporting;
    if (what == "validating") return ScriptStep::Validating;
    if (what == "verifying") return ScriptStep::Verifying;
    return ScriptStep::Other;
}

// ── The export scripts' step lines ───────────────────────────────────────────
// A step of the conversion or of an export as its script announces it:
// "[2/4  UNet]" (convert_checkpoint() in scripts/convert_checkpoint.py,
// export_step() in scripts/export_common.py). None for any other line: the numbers must lead
// the line, after the bracket, so that a ratio elsewhere is not a step, and a
// total over 12 is not one.
struct ExportStep {
    int         step  = 0;
    int         total = 0;
    std::string name;      // "UNet"; empty when the line gives none
};
std::optional<ExportStep> exportStepOf(const std::string& line);

} // namespace import_plan
