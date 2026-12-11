#pragma once
// The CONTROLNET card in the window: whether it is on, the ControlNet chosen
// for each model family, the image given and how it is read, the list the
// selected model's family can run with, and what the card's preview was last
// asked for. One owner: the window draws it and calls it, and nothing else
// writes these values. Headless; the preview itself (reading the image, a
// detector) is made by the window's worker from what previewStep() asks.
#include "ControlImageSpec.hpp"
#include "ControlNetCatalog.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace controlnet {

// The card as config.json keeps it, so a restart comes back on it.
// `settings.id` is the ControlNet of the family in use when it was written;
// `idSd15` / `idSdxl` the one chosen for each family (QA pass 16: a start on
// a model of the other family lost the first family's choice). A file from
// before 2026-12-08 has `id` only: both are read from it.
struct SavedCard {
    bool         on = false;
    CardSettings settings;
    std::string  idSd15;
    std::string  idSdxl;
    bool operator==(const SavedCard&) const = default;
};

// A detector the card can use, of one task (pose or depth).
struct DetectorChoice {
    std::string id;
    std::string name;
};

// A preview to make: the image as the model will read it, at the run's size.
// `key` says what it depends on and comes back with the result.
struct PreviewRequest {
    std::string key;
    std::string image;
    ImageSpec   spec;
    int         width  = 0;
    int         height = 0;
};

class CardState {
public:
    // ── What is installed, and the model's family ─────────────────────────────
    // The ControlNets of the folder (a new scan). The selection is kept by id.
    void setInstalled(std::vector<Entry> all);
    // The detectors of the folder (a new scan). The preview is asked for again.
    void setDetectors(std::vector<DetectorChoice> pose, std::vector<DetectorChoice> depth);
    // The selected model's family: the list follows it, each family on its own
    // ControlNet. Nothing happens when the family is the same.
    void setFamily(ModelType family);

    // ── The card set from outside ─────────────────────────────────────────────
    // Both take the family of the model selected at that moment (a preset and
    // Reuse select their model first): the way a photo is read is matched to
    // the ControlNet of that family, not of the one before.
    // As it was left at the last run of the app. An image that is no longer on
    // disk is not put back.
    void restore(const SavedCard& saved, ModelType family);
    // A preset, Reuse: the image, the method, the edge detail, the strength
    // and the detector (clamped), and the ControlNet `card.id` selected for
    // its own family; the other family keeps its choice. An id that is not
    // installed selects nothing.
    void put(const CardSettings& card, ModelType family);
    void setOn(bool on) { on_ = on; }

    // ── The card's controls ───────────────────────────────────────────────────
    // The switch: live only with a ControlNet installed for the family.
    void toggle();
    // "Type": the next ControlNet of the list. A photo is then read the way
    // the new one was trained on.
    void nextNet();
    // The method button: the next way to read the image (controlnet::nextMethod).
    void nextMethod();
    // "Detector": the next of the method's detectors.
    void nextDetector();
    void setImage(const std::string& path) { image_ = path; }
    void clearImage();   // the card's × button
    void setEdgeDetail(float detail);   // 0 to 1
    void setStrength(float strength);   // 0 to kStrengthMax

    // ── What the card holds ───────────────────────────────────────────────────
    bool on() const { return on_; }
    // On, as the card shows it: off while nothing is installed for the family.
    bool shownOn() const { return on_ && !nets_.empty(); }
    // True when a run started now would use the ControlNet.
    bool active() const { return on_ && !image_.empty() && selected() != nullptr; }
    const std::vector<Entry>& nets() const { return nets_; }   // of the family only
    std::size_t  netIndex() const { return index_; }
    const Entry* selected() const { return index_ < nets_.size() ? &nets_[index_] : nullptr; }
    // What the selected ControlNet reads; Unknown when none is listed.
    Reads reads() const { return selected() ? selected()->reads : Reads::Unknown; }
    const std::string& image() const { return image_; }
    ImageMethod        method() const { return method_; }
    float              edgeDetail() const { return edgeDetail_; }
    float              strength() const { return strength_; }
    const std::string& detector() const { return detector_; }
    // The detectors the method chooses among; none for a method that runs no
    // detector. The one in use is detectorIndex() (the first when the card's
    // id is empty or not in the list).
    const std::vector<DetectorChoice>& detectorChoices() const;
    std::size_t detectorIndex() const;
    const std::vector<DetectorChoice>& poseDetectors() const { return pose_; }
    const std::vector<DetectorChoice>& depthDetectors() const { return depth_; }

    // The card as a preset keeps it. An empty id when no ControlNet is listed.
    CardSettings settings() const;
    // The card as config.json keeps it: each family's ControlNet, and in
    // `settings.id` the current family's even when none of it is listed.
    SavedCard saved() const;

    // ── The preview ───────────────────────────────────────────────────────────
    // The picture in the card: none, its place kept while one is being made
    // (a card shorter for those frames pulled a rail scrolled to its bottom up
    // by the preview's height, and it stayed there: QA pass 22), or shown.
    enum class Picture { None, Awaited, Shown };
    Picture picture() const { return picture_; }
    // Each frame: the preview to make, when what it depends on changed (the
    // image, the run's size, the method and its settings). A pose or a depth
    // needs a detector, and waits for the end of a run (`busy`): the detector
    // would take the CPU from it.
    std::optional<PreviewRequest> previewStep(int runW, int runH, bool busy);
    // A finished preview is the one asked for last.
    bool previewIsFor(const std::string& key) const { return key == previewKey_; }
    // ... and it was made: shown.
    void previewMade();
    // ... there is none (no pose found): `why` is said in its place.
    void previewFailed(std::string why);
    // ... the image could not be read: it is not kept (a run would fail on
    // it). Returns the path dropped.
    std::string dropUnreadableImage();
    // What the card says where the preview would be: why there is none. ""
    // when there is nothing to say or the picture's place is on screen.
    std::string note() const;
    // What is said inside the picture's place while it is being made.
    const std::string& previewNote() const { return previewNote_; }

private:
    static std::size_t slot(ModelType family) { return family == ModelType::SDXL ? 1 : 0; }
    void setValues(const CardSettings& card);
    void refill();
    void matchMethodToNet();

    std::vector<Entry>          all_;
    ModelType                   family_ = ModelType::SD15;
    std::vector<Entry>          nets_;      // of family_
    std::size_t                 index_ = 0;
    // The ControlNet of each family ([0] SD 1.5, [1] SDXL), by id: the one
    // selected, or the one to select when the family's list has it.
    std::array<std::string, 2>  wanted_;

    bool        on_ = false;
    std::string image_;
    ImageMethod method_     = ImageMethod::Canny;
    float       edgeDetail_ = 0.4f;
    float       strength_   = 1.0f;
    std::string detector_;

    std::vector<DetectorChoice> pose_;
    std::vector<DetectorChoice> depth_;

    std::string previewKey_;
    std::string previewNote_;
    Picture     picture_ = Picture::None;
};

} // namespace controlnet
