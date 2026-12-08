#pragma once
#include <string>
#include <vector>

#include <SFML/Graphics.hpp>

#include "../../import/ModelImporter.hpp"

class ImportModelModal {
public:
    // ── Action flags (read by controller each frame) ─────────────────────────
    bool                  browseRequested  = false;
    bool                  importRequested  = false;  // read filePath + archArg()
    bool                  cancelRequested  = false;
    bool                  closeRequested   = false;

    // ── Input state (written by controller) ──────────────────────────────────
    std::string           filePath;         // set by controller after file-picker
    // The header of that file, read by the controller when it is chosen: the
    // Arch row and the list of steps show it until an import analyses the file.
    SafetensorsInfo       pickedInspection;

    // ── Render / event ───────────────────────────────────────────────────────

    // Call once per frame before render() to pull latest importer state.
    void syncFrom(const ModelImporter& importer);

    void         render(sf::RenderWindow& win);
    // Returns true if the event was consumed (prevents menu from handling it).
    bool         handleEvent(const sf::Event& e, sf::RenderWindow& win);

    // Arch is always inferred from the file — the import script re-detects when
    // passed "auto", so the UI never lets the user override it.
    std::string archArg() const { return "auto"; }

private:
    void  drawProgressBar(sf::RenderWindow& win, float x, float y, float w);
    void  drawChecklist(sf::RenderWindow& win, float x, float y, float w);
    float overallProgress() const;   // 0..1 across all phases
    // A run is in progress (not Idle, not ended).
    bool  importing() const {
        return importerState_ != ModelImporter::State::Idle
            && importerState_ != ModelImporter::State::Done
            && importerState_ != ModelImporter::State::Failed
            && importerState_ != ModelImporter::State::Cancelled;
    }

    // Modal geometry (computed in render, reused in handleEvent)
    sf::FloatRect modalRect_{};
    sf::FloatRect btnBrowse_{};
    sf::FloatRect btnAction_{}; // Import or Cancel
    sf::FloatRect btnClose_{};
    sf::FloatRect fileFieldRect_{};

    // Display state synced from ModelImporter
    ModelImporter::State  importerState_  = ModelImporter::State::Idle;
    // Phase a Failed / Cancelled run stopped in (Idle otherwise).
    ModelImporter::State  stoppedPhase_   = ModelImporter::State::Idle;
    std::string           exportLogPath_;   // shown under the reason of a failure
    std::string           statusMsg_;
    std::string           latestLog_;       // last log line, shown as live caption
    SafetensorsInfo       inspection_;      // detected arch/dtype (after Analyzing)
    std::vector<ModelImporter::VerifyCheck> verifyChecks_;
    double                elapsed_    = 0.0; // seconds since start
    int                   exportStep_ = 0;
    int                   exportTotal_= 0;
};
