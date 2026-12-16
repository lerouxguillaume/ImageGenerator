#pragma once
// The guide of Create (the CONTROLNET card of the window of before): whether it is on, the ControlNet chosen
// for each model family, the image given and how it is read, the list the
// selected model's family can run with, and what the card's preview was last
// asked for. One owner: the window draws it and calls it, and nothing else
// writes these values. Headless; the preview itself (reading the image, a
// detector) is made by the window's worker from what previewStep() asks.
#include "ControlImageSpec.hpp"
#include "ControlNetCatalog.hpp"
#include "../slider/SliderValue.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace controlnet {

// The ends and the step of its two sliders (clamped()).
inline constexpr slider::Range kStrengthRange{0.0, kStrengthMax, 0.05};
inline constexpr slider::Range kDetailRange{0.0, 1.0, 0.05};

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
    // ControlNet. What is read stays (a pose stays a pose: QA pass 42, F1) when
    // the family has a ControlNet for it, also back from one that has none.
    // Nothing happens when the family is the same.
    void setFamily(ModelType family);

    // ── The card set from outside ─────────────────────────────────────────────
    // Both take the family of the model selected at that moment (a preset and
    // Reuse select their model first): the way a photo is read is matched to
    // the ControlNet of that family, not of the one before.
    // As it was left at the last run of the app. An image that is no longer on
    // disk is not put back, nor that of a card that was off.
    void restore(const SavedCard& saved, ModelType family);
    // A preset, Reuse: the image, the method, the edge detail, the strength
    // and the detector (clamped), and the ControlNet `card.id` selected for
    // its own family; the other family keeps its choice. An id that is not
    // installed selects nothing.
    void put(const CardSettings& card, ModelType family);
    void setOn(bool on) { on_ = on; }

    // ── The guide's controls ──────────────────────────────────────────────────
    // A picture given turns it on, and taking it away (clearImage) off: the
    // window has no switch.
    void setImage(const std::string& path);
    void clearImage();
    // What is read in the picture: the family's first ControlNet of that kind,
    // or the one in use when it is one. False: none is installed.
    bool setKind(Reads kind);
    // One of the family's by its id. A photo is then read the way the new one
    // was trained on. False: not one.
    bool setNet(const std::string& id);
    // How the picture is read: one of methods(). False: not one.
    bool setMethod(ImageMethod method);
    // One of detectorChoices() by its id. False: not one.
    bool setDetector(const std::string& id);
    void setEdgeDetail(float detail);   // within kDetailRange
    void setStrength(float strength);   // within kStrengthRange

    // ── What the card holds ───────────────────────────────────────────────────
    bool on() const { return on_; }
    // On, as the card shows it: off while nothing is installed for the family.
    bool shownOn() const { return on_ && !nets_.empty(); }
    // True when a run started now would use the ControlNet.
    bool active() const { return on_ && !image_.empty() && selected() != nullptr; }
    const std::vector<Entry>& nets() const { return nets_; }   // of the family only
    std::size_t  netIndex() const { return index_; }
    const Entry* selected() const { return index_ < nets_.size() ? &nets_[index_] : nullptr; }
    // The family's that read what the selected one reads; whether one reads it.
    std::vector<Entry> netsOfKind() const;
    bool               has(Reads kind) const;
    // Why no run can be asked for: Guide is in hand without a picture, or a
    // photo is to be read by a detector that is not installed; "" when one can.
    std::string whyNotRun(bool inHand) const;
    // What the selected ControlNet reads; Unknown when none is listed.
    Reads reads() const { return selected() ? selected()->reads : Reads::Unknown; }
    const std::string& image() const { return image_; }
    ImageMethod        method() const { return method_; }
    float              edgeDetail() const { return edgeDetail_; }
    float              strength() const { return strength_; }
    const std::string& detector() const { return detector_; }
    // The ways to read a picture that can be used now (methodsFor, without
    // those whose detector is not installed).
    std::vector<ImageMethod> methods() const;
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
    void refill(bool keepKind = false);
    void matchMethodToNet();

    std::vector<Entry>          all_;
    ModelType                   family_ = ModelType::SD15;
    std::vector<Entry>          nets_;      // of family_
    std::size_t                 index_ = 0;
    // The ControlNet of each family ([0] SD 1.5, [1] SDXL), by id: the one
    // selected, or the one to select when the family's list has it.
    std::array<std::string, 2>  wanted_;
    // What is to be read, as last chosen; Unknown: what the selected one reads.
    Reads                       kind_ = Reads::Unknown;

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
