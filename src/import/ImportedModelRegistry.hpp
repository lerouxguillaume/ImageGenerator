#pragma once
#include <filesystem>
#include <string>
#include <vector>

struct ModelCapabilities {
    bool vaeEncoderAvailable = true;  // false → img2img / reference not supported
    bool loraCompatible      = true;  // false → LoRA injection not supported
    bool hiresCapable        = false; // true → UNet + VAE decoder have dynamic H/W (hires pass)
    bool pixelHiresCapable   = false; // true → VAE encoder has dynamic H/W (pixel-mode hires re-encode)
};

struct ImportedModel {
    std::string           id;
    std::string           name;
    std::string           arch;         // "sd15" | "sdxl"
    std::filesystem::path onnxPath;     // resolved path to the ONNX directory (see registry.json note below)
    std::string           importedAt;   // ISO 8601 UTC
    ModelCapabilities     capabilities; // populated from model.json at load time
};

// A registered model that list() leaves out: its directory is not there
// (missing()), or it holds a model of the format of before the engine
// (outdated()).
struct MissingModel {
    std::string           id;
    std::string           name;   // display name (the id when the entry has none)
    std::filesystem::path path;   // where it was looked for
};

// registry.json stores `onnxPath` relative to the registry's own directory when
// the model lives under it (the normal case: models/imported/<id>/), so the app
// folder can be moved or mounted under another drive letter / OS. A model
// outside that directory keeps an absolute path. In memory, onnxPath is always
// resolved. Older registries with absolute paths still load; if such a path no
// longer exists, the directory of the same name next to registry.json is used.
class ImportedModelRegistry {
public:
    explicit ImportedModelRegistry(std::filesystem::path registryPath);

    // Adds or replaces the entry of that id and saves. The file is read again
    // first, so what another instance of the app registered since this object
    // was built is kept; a file that has become unreadable is not read (the
    // list in memory is saved instead).
    void add(const ImportedModel& model);
    bool exists(const std::string& id) const;
    const std::vector<ImportedModel>& list() const { return models_; }
    // list() ordered for display: most recently imported first (a re-import
    // refreshes the date). Entries without a date keep their registry order,
    // after the dated ones.
    std::vector<ImportedModel> listNewestFirst() const;
    // Registered models whose directory is missing (deleted, or a share that is
    // not mounted). They stay in registry.json; the UI says they are unavailable
    // rather than letting them vanish from the list.
    const std::vector<MissingModel>& missing() const { return missing_; }
    // Registered models whose folder is there and is not of the format this
    // app runs (import_plan::modelFormat: an ONNX export of before the
    // engine). Left out of list(), kept in registry.json; importing the file
    // again replaces the folder and lists the model under the same id. Never
    // forgotten by forget(): the folder is there.
    const std::vector<MissingModel>& outdated() const { return outdated_; }
    // The file was there and could not be read (not JSON, no "models" list). The
    // list is then empty and the file was copied to `registry.json.corrupt`
    // before anything can write over it.
    bool unreadable() const { return unreadable_; }
    // For a registry that was lost: registers every finished export found next
    // to the registry file (import_plan::finishedExports()) whose id is not
    // registered, saves once, and returns their ids. Nothing is written when
    // there is none. This is a repair, not how models are found: the caller
    // runs it only when the registry could not be read or is not there.
    std::vector<std::string> rebuildFromFolders();
    // Takes a registered model whose folder is missing out of the file (the
    // Models page's Forget): nothing on disk is touched. The file is read again
    // first, as add() does. False: no missing model of that id (one that is
    // there is never forgotten: a folder that came back is a model again).
    bool forget(const std::string& id);

private:
    void load();
    void refreshFromDisk();
    void save() const;
    std::filesystem::path registryDir() const;
    std::filesystem::path resolveStoredPath(const std::string& stored) const;
    std::string           storedPath(const std::filesystem::path& p) const;

    std::filesystem::path    registryPath_;
    std::vector<ImportedModel> models_;
    // Raw JSON of registry entries that could not be resolved at load time
    // (directory currently missing — e.g. an unmounted share — or malformed).
    // They are hidden from list() but written back by save(), so one add()
    // never silently erases the rest of the user's registry.
    std::vector<std::string>   unresolved_;
    std::vector<MissingModel>  missing_;
    std::vector<MissingModel>  outdated_;
    bool                       unreadable_ = false;
};
