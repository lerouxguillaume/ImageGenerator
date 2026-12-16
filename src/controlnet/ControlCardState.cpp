#include "ControlCardState.hpp"

#include <algorithm>
#include <filesystem>
#include <system_error>
#include <utility>

namespace controlnet {

// ── What is installed ─────────────────────────────────────────────────────────

void CardState::setInstalled(std::vector<Entry> all) {
    all_ = std::move(all);
    refill();
}

void CardState::setDetectors(std::vector<DetectorChoice> pose, std::vector<DetectorChoice> depth) {
    pose_  = std::move(pose);
    depth_ = std::move(depth);
    previewKey_.clear();
}

void CardState::setFamily(ModelType family) {
    if (family == family_) return;
    family_ = family;
    refill(true);
}

// The family's list, with its ControlNet selected by id: the first one when
// the id is not in it. A family without any keeps the id it had. `keepKind`:
// one of another kind than the one chosen gives its place to the family's
// first of that kind, when it has one.
void CardState::refill(bool keepKind) {
    nets_  = forModel(all_, family_);
    index_ = 0;
    std::string& wanted = wanted_[slot(family_)];
    for (std::size_t i = 0; i < nets_.size(); ++i)
        if (nets_[i].id == wanted) index_ = i;
    if (keepKind && kind_ != Reads::Unknown && reads() != kind_)
        for (std::size_t i = nets_.size(); i-- > 0;)
            if (nets_[i].reads == kind_) index_ = i;
    if (!nets_.empty()) wanted = nets_[index_].id;
    if (kind_ == Reads::Unknown) kind_ = reads();
    matchMethodToNet();
}

// A photo is read the way the selected ControlNet was trained on. The
// detector chosen was one of the method left, so it goes with it.
void CardState::matchMethodToNet() {
    const ImageMethod before = method_;
    method_ = methodForNet(reads(), method_);
    if (method_ != before) detector_.clear();
}

// ── The card set from outside ─────────────────────────────────────────────────

void CardState::setValues(const CardSettings& given) {
    const CardSettings card = clamped(given);
    image_      = card.image;
    method_     = card.method;
    edgeDetail_ = card.edgeDetail;
    strength_   = card.strength;
    detector_   = card.detector;
}

void CardState::restore(const SavedCard& saved, ModelType family) {
    family_ = family;
    CardSettings card = saved.settings;
    std::error_code ec;
    if (!saved.on || card.image.empty() || !std::filesystem::is_regular_file(card.image, ec)) card.image.clear();
    on_ = saved.on;
    setValues(card);
    // Each family comes back on its own ControlNet, whichever model the app
    // starts on.
    wanted_ = {saved.idSd15, saved.idSdxl};
    kind_   = Reads::Unknown;
    refill();
}

void CardState::put(const CardSettings& card, ModelType family) {
    family_ = family;
    setValues(card);
    // Its own family only: the id written for both made the other family lose
    // its choice and fall back on its first ControlNet.
    for (const Entry& e : all_)
        if (e.id == card.id) wanted_[slot(e.type)] = card.id;
    kind_ = Reads::Unknown;
    refill();
}

// ── The guide's controls ──────────────────────────────────────────────────────

void CardState::setImage(const std::string& path) {
    if (path.empty()) {
        clearImage();
        return;
    }
    image_ = path;
    on_    = true;
    // Read again: the file of that path may be another one now.
    previewKey_.clear();
    picture_ = Picture::None;
}

void CardState::clearImage() {
    image_.clear();
    on_      = false;
    picture_ = Picture::None;
    previewKey_.clear();
    previewNote_.clear();
}

bool CardState::setKind(Reads kind) {
    if (selected() && reads() == kind) return true;
    for (const Entry& net : nets_)
        if (net.reads == kind) return setNet(net.id);
    return false;
}

bool CardState::setNet(const std::string& id) {
    for (std::size_t i = 0; i < nets_.size(); ++i) {
        if (nets_[i].id != id) continue;
        index_                 = i;
        wanted_[slot(family_)] = id;
        kind_                  = reads();
        matchMethodToNet();
        return true;
    }
    return false;
}

bool CardState::setMethod(ImageMethod method) {
    const std::vector<ImageMethod> offered = methods();
    if (std::find(offered.begin(), offered.end(), method) == offered.end()) return false;
    if (method != method_) detector_.clear();   // the one chosen was a detector of the method left
    method_ = method;
    return true;
}

bool CardState::setDetector(const std::string& id) {
    for (const DetectorChoice& choice : detectorChoices()) {
        if (choice.id != id) continue;
        detector_ = id;
        return true;
    }
    return false;
}

void CardState::setEdgeDetail(float detail) {
    CardSettings card;
    card.edgeDetail = detail;
    edgeDetail_ = clamped(card).edgeDetail;
}

void CardState::setStrength(float strength) {
    CardSettings card;
    card.strength = strength;
    strength_ = clamped(card).strength;
}

// ── What the card holds ───────────────────────────────────────────────────────

std::vector<Entry> CardState::netsOfKind() const {
    std::vector<Entry> out;
    for (const Entry& net : nets_)
        if (net.reads == reads()) out.push_back(net);
    return out;
}

bool CardState::has(Reads kind) const {
    return std::any_of(nets_.begin(), nets_.end(), [kind](const Entry& net) { return net.reads == kind; });
}

std::string CardState::whyNotRun(bool inHand) const {
    if (inHand && image_.empty()) return "Choose a picture to guide by first.";
    if (!active()) return {};
    if (method_ == ImageMethod::Pose && pose_.empty()) return "No pose detector installed.";
    if (method_ == ImageMethod::Depth && depth_.empty()) return "No depth detector installed.";
    return {};
}

std::vector<ImageMethod> CardState::methods() const {
    std::vector<ImageMethod> out = methodsFor(reads());
    std::erase_if(out, [this](ImageMethod m) {
        return (m == ImageMethod::Pose && pose_.empty()) || (m == ImageMethod::Depth && depth_.empty());
    });
    return out;
}

const std::vector<DetectorChoice>& CardState::detectorChoices() const {
    static const std::vector<DetectorChoice> none;
    return method_ == ImageMethod::Pose ? pose_ : method_ == ImageMethod::Depth ? depth_ : none;
}

std::size_t CardState::detectorIndex() const {
    const auto& choices = detectorChoices();
    std::size_t at = 0;
    for (std::size_t i = 0; i < choices.size(); ++i)
        if (choices[i].id == detector_) at = i;
    return at;
}

CardSettings CardState::settings() const {
    CardSettings card;
    if (const Entry* net = selected()) card.id = net->id;
    card.image      = image_;
    card.method     = method_;
    card.edgeDetail = edgeDetail_;
    card.strength   = strength_;
    card.detector   = detector_;
    return card;
}

SavedCard CardState::saved() const {
    SavedCard card{on_, settings(), wanted_[0], wanted_[1]};
    card.settings.id = wanted_[slot(family_)];
    return card;
}

// ── The preview ───────────────────────────────────────────────────────────────

std::optional<PreviewRequest> CardState::previewStep(int runW, int runH, bool busy) {
    if (!on_ || image_.empty()) {
        if (!previewKey_.empty()) {
            previewKey_.clear();
            picture_ = Picture::None;
        }
        previewNote_.clear();
        return {};
    }
    const ImageSpec spec  = imageSpec(settings());
    const auto*     canny = std::get_if<CannyEdges>(&spec);
    const bool      pose  = std::holds_alternative<PoseOf>(spec);
    const bool      depth = std::holds_alternative<DepthOf>(spec);
    // An image given as it is: cut to the run's shape or with bars, by the kind
    // of the ControlNet. That is part of the key (QA pass 21, H1: from an edge
    // ControlNet to a depth one the preview kept its bars until another image
    // was chosen).
    const auto* given = std::get_if<AsGiven>(&spec);
    std::string key = image_ + "|" + std::to_string(runW) + "x" + std::to_string(runH)
        + (canny ? "|edges " + std::to_string(canny->high)
           : pose || depth ? "|" + recordName(spec) + " " + detectorOf(spec)
                           : given && given->crop ? "|as given, cut" : "|as given");
    if (key == previewKey_) return {};
    // The key is left as it was in both cases below, so the preview is asked
    // for at the first frame after the run, or once a detector is installed.
    if ((pose || depth) && detectorChoices().empty()) {
        picture_ = Picture::None;
        return {};
    }
    if ((pose || depth) && busy) {
        picture_ = Picture::None;   // what was shown is not of this
        previewNote_.clear();
        return {};
    }
    previewKey_  = key;
    picture_     = Picture::Awaited;
    previewNote_ = pose ? "Detecting pose..." : depth ? "Estimating depth..." : "";
    return PreviewRequest{std::move(key), image_, spec, runW, runH};
}

void CardState::previewMade() {
    picture_ = Picture::Shown;
    previewNote_.clear();
}

void CardState::previewFailed(std::string why) {
    picture_     = Picture::None;
    previewNote_ = std::move(why);
}

std::string CardState::dropUnreadableImage() {
    std::string dropped = image_;
    clearImage();
    previewNote_.clear();
    previewKey_.clear();
    return dropped;
}

std::string CardState::note() const {
    if (!shownOn()) return {};
    if (method_ == ImageMethod::Pose && pose_.empty())   return "No pose detector installed";
    if (method_ == ImageMethod::Depth && depth_.empty()) return "No depth detector installed";
    return !image_.empty() && picture_ == Picture::None ? previewNote_ : std::string();
}

} // namespace controlnet
