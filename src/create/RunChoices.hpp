#pragma once
// What the panel of Create holds for a run beside the prompt and the model:
// the size, and the steps and guidance of Fine-tune. Headless: the window
// only shows it (window::RunSettings).
//
//  - The size is one of the family's named ones. It is kept by its name when
//    the model changes (Portrait on SD 1.5 is Portrait on SDXL:
//    imagesize::fitFamily). A model exported at one size has that one, and
//    the size chosen before comes back with a model that takes it.
//  - The steps and the guidance are a model's: they start from what the
//    settings say of it (AppConfig::stepsFor, guidanceFor), and what is
//    changed here is kept for that model until the app closes. Nothing is
//    written: profiles are out for now (docs/ui.md, "Create"). So is the tick
//    of "Sharpen during the run", not ticked at first, which a model exported
//    at one size cannot have.
//  - The count of images and their sheet are the same for every model, and
//    are 1 and none at each start: a run of four is asked for, not found.
//  - The seed: a new one for each run, or one that is locked, typed or taken
//    from an image, which every run uses until it is let go, whatever the
//    model (QA pass 42: it was the "Keep" of the image's toolbar, which said
//    nothing of a seed). A run is then of one image: another one would need
//    another seed, and so be another composition.
//  - An image to redraw (edit::Session's source): the run has its size, as
//    the model can run it, with what is added on its sides, and no pass that sharpens. What was chosen comes
//    back when it is let go.
//  - An image opened (open()): its values are the choices, the seed locked, and
//    what has no control here is given by the image (create::Given) until it is
//    crossed. A size chosen, or the tick of the pass, takes the place of the
//    one given.
#include "FromImage.hpp"
#include "../config/AppConfig.hpp"
#include "../models/ModelSelection.hpp"
#include "../sheet/SheetLayout.hpp"
#include "../size/ImageSize.hpp"
#include "../size/RunPlan.hpp"
#include "../slider/SliderValue.hpp"

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>

namespace create {

// What a run takes from it.
struct Run {
    imagesize::Size size;
    int             steps    = 0;
    float           guidance = 0.0f;
    int             images   = 1;
    bool            sheet    = false;   // the images side by side in one more file
    std::optional<std::int64_t> seed = std::nullopt;   // the one locked; none: a fresh one
    bool            sharpen  = false;   // each image sharpened as it is made (sharpen::duringRun)
    // What an opened image gives beside these; its size is in `size`.
    Given           given   = {};
    bool operator==(const Run&) const = default;
};

// The most images of one press of Generate.
// What the sheet of them holds. Each is written as it is made and nothing of it
// stays in memory, so a long run costs its time only.
inline constexpr int kMaxImages = sheet::kMaxImages;
// The counts chosen with one click; the others are typed.
inline constexpr int kImagesListed = 4;

// The file Create shows once a run that was asked to write at `outputPath` is
// over, however it ended: its sheet when there is one, else the last image it
// wrote. "" when it wrote none.
std::string shownAfter(const std::string& outputPath, const Run& run);

class RunChoices {
public:
    // The model now selected; null: none, and the choices stay as they are.
    void setModel(const models::Entry* model, const AppConfig& settings);

    Run run() const { return {size(), steps(), guidance(), images(), sheet(), seed_, sharpens(), givenToRun()}; }

    void open(const Opened& image);
    // What counts now of what the image gives: no size and no pass with a
    // source, or on a model of one size.
    Given given() const;
    bool  dropGiven(std::string_view id) { return given_.drop(id); }

    imagesize::Size size() const;
    // Which of imagesize::named() it is; -1: none of them (a source's).
    int  sizeIndex() const;
    // Why no other size can be chosen; "" when one can.
    std::string sizeFixed() const;
    // By its name ("Portrait"). False: no such name, or the size is fixed.
    bool setSize(std::string_view name);

    int   steps() const;
    float guidance() const;
    void  setSteps(double steps);
    void  setGuidance(double guidance);
    // Why no run can be sharpened; "" when one can.
    std::string sharpenFixed() const { return sizeFixed(); }
    // False, and nothing changed: the model has one size, or an image is redrawn.
    bool sharpens() const;
    bool setSharpens(bool sharpens);
    int  images() const { return seed_ ? 1 : images_; }
    // Why no other count can be chosen; "" when one can.
    std::string imagesFixed() const;
    // Over kMaxImages it is kMaxImages. False, and nothing changed: under 1.
    bool setImages(int images);
    // The tick is kept while one image is asked for, and means nothing then.
    bool sheet() const { return sheet_ && images() > 1; }
    bool sheetTicked() const { return sheet_; }
    void setSheet(bool sheet) { sheet_ = sheet; }
    // The seed of every run; none: a new one for each.
    void lockSeed(std::optional<std::int64_t> seed) { seed_ = seed; }
    // As typed: a whole number from 0; an empty text lets it go. False, and
    // nothing changed: not one.
    bool setSeed(std::string_view typed);
    bool seedLocked() const { return seed_.has_value(); }
    // "" when it is not locked.
    std::string seedText() const { return seed_ ? std::to_string(*seed_) : std::string(); }
    // The size of the image the runs start from, and the sides they extend it
    // by; none: they start from nothing.
    void setSource(std::optional<imagesize::Size> source, outpaint::Sides extend = {}) {
        source_ = source;
        extend_ = extend;
    }
    // The sliders: their usual ends, further when the model's own value in
    // the settings is, which must not be cut by being shown.
    slider::Range stepsRange() const;
    slider::Range guidanceRange() const;

private:
    Given givenToRun() const;

    struct Tuned {
        std::optional<int>   steps;
        std::optional<float> guidance;
        bool                 sharpens = false;
        // An opened image's: the sliders reach them.
        std::optional<int>   stepsGiven;
        std::optional<float> guidanceGiven;
    };

    ModelType                    family_ = ModelType::SD15;
    bool                         anySize_ = true;   // the model takes other sizes than its own
    imagesize::Capable           capable_;
    std::optional<imagesize::Size> source_;
    outpaint::Sides              extend_;
    imagesize::Size              chosen_  = imagesize::native(ModelType::SD15);
    Given                        given_;
    std::string                  model_;            // its id, "" before the first one
    int                          ownSteps_    = 25;
    float                        ownGuidance_ = 7.0f;
    int                          images_ = 1;
    bool                         sheet_  = false;
    std::optional<std::int64_t>  seed_;
    std::map<std::string, Tuned> tuned_;            // what was changed here, by model id
};

}  // namespace create
