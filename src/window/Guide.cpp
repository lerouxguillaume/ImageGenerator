#include "Guide.hpp"

#include "Session.hpp"
#include "../family/ModelFamily.hpp"
#include "../managers/Logger.hpp"
#include "../platform/ExecutablePath.hpp"

#include <QMetaObject>

#include <algorithm>
#include <filesystem>
#include <system_error>
#include <utility>

namespace window {

using controlnet::ImageMethod;
using controlnet::Reads;

namespace {

constexpr int kSaveAfterMs = 500;

struct Kind {
    Reads       reads;
    const char* name;   // as create.guidekind is asked
    const char* words;
};
// The last one is a ControlNet whose name does not say what it reads: it is
// offered only when one is installed.
constexpr Kind kKinds[] = {{Reads::Pose, "pose", "Pose"},
                           {Reads::Edges, "edges", "Edges"},
                           {Reads::Depth, "depth", "Depth"},
                           {Reads::Unknown, "other", "Other"}};

const char* wordsOf(ImageMethod method, Reads reads) {
    switch (method) {
        case ImageMethod::Pose:    return "A photo: find the pose";
        case ImageMethod::Canny:   return "A photo: find its edges";
        case ImageMethod::Depth:   return "A photo: find its depth";
        case ImageMethod::AsGiven: break;
    }
    switch (reads) {
        case Reads::Pose:    return "Already a drawn pose";
        case Reads::Edges:   return "Already drawn edges";
        case Reads::Depth:   return "Already a depth map";
        case Reads::Unknown: break;
    }
    return "Use it as it is";
}

ModelType familyOf(const Session& session) {
    const models::Entry* model = session.models.current();
    return model ? model->type : ModelType::SD15;
}

}  // namespace

Guide::Guide(Session& session, Raise raise, QObject* parent)
    : QObject(parent), session_(session), raise_(std::move(raise)),
      maker_([this](GuidePreview::Result made) {
          QMetaObject::invokeMethod(this, [this, made = std::move(made)] { take(made); }, Qt::QueuedConnection);
      }) {
    card_.restore(session_.settings.get().controlCard, familyOf(session_));
    saving_.setSingleShot(true);
    saving_.setInterval(kSaveAfterMs);
    connect(&saving_, &QTimer::timeout, this, &Guide::save);
}

Guide::~Guide() {
    if (saving_.isActive()) save();
}

void Guide::save() {
    const controlnet::SavedCard now = card_.saved();
    if (now == session_.settings.get().controlCard) return;
    session_.settings.change([&now](AppConfig& config) { config.controlCard = now; });
}

void Guide::touched() {
    saving_.start();
    askPreview();
    emit changed();
}

void Guide::askPreview() {
    if (!inHand_ || size_.w <= 0) return;
    if (auto ask = card_.previewStep(size_.w, size_.h, busy_))
        maker_.request(std::move(*ask), platform::appPath(session_.settings.get().detectorDir));
}

void Guide::take(const GuidePreview::Result& made) {
    if (!card_.previewIsFor(made.key)) return;
    if (made.unreadable) {
        // Not kept: a run would fail on it.
        const std::string file = card_.dropUnreadableImage();
        Logger::warn("Guide: " + file + ": " + made.error);
        raise_(notice::Kind::Error, "Not a guide", "This file is not an image the app reads (PNG, JPEG...).");
        preview_ = {};
        touched();
        return;
    }
    preview_ = made.picture;
    if (!preview_.isNull()) card_.previewMade();
    else card_.previewFailed(made.error == sd::kNoPoseFound ? "No pose found in this picture" : made.error);
    emit changed();
}

void Guide::readModel() {
    const bool was = card_.active();
    card_.setFamily(familyOf(session_));
    if (was && !card_.active()) {
        const std::string family = modelfamily::of(familyOf(session_)).name;
        Logger::info("Guide on hold: no ControlNet for " + family);
        raise_(notice::Kind::Done, "Guide on hold", "No ControlNet for " + family + " is installed.");
    }
    touched();
}

void Guide::refill(const std::vector<controlnet::Entry>& nets) {
    card_.setInstalled(nets);
    touched();
}

void Guide::refillDetectors(const std::vector<detect::DetectorInfo>& detectors) {
    std::vector<controlnet::DetectorChoice> pose, depth;
    for (const detect::DetectorInfo& one : detectors) {
        if (one.task == detect::Task::Pose) pose.push_back({one.id, one.name});
        if (one.task == detect::Task::Depth) depth.push_back({one.id, one.name});
    }
    card_.setDetectors(std::move(pose), std::move(depth));
    touched();
}

void Guide::setInHand(bool inHand) {
    if (inHand == inHand_) return;
    inHand_ = inHand;
    askPreview();
    emit changed();
}

void Guide::setRun(imagesize::Size size, int steps) {
    if (size == size_ && steps == steps_) return;
    size_  = size;
    steps_ = steps;
    askPreview();
    emit changed();
}

void Guide::setBusy(bool busy) {
    if (busy == busy_) return;
    busy_ = busy;
    askPreview();
    emit changed();
}

bool Guide::setPicture(const QString& file) {
    const QUrl        url(file);
    const std::string path = (url.isLocalFile() ? url.toLocalFile() : file).toStdString();
    std::error_code   ec;
    if (!std::filesystem::is_regular_file(path, ec)) {
        Logger::warn("Guide: not a file: " + path);
        raise_(notice::Kind::Error, "Not a guide", "What was given is not a file.");
        return false;
    }
    Logger::info("Guide: " + path);
    card_.setImage(path);
    preview_ = {};
    touched();
    return true;
}

void Guide::remove() {
    card_.clearImage();
    preview_ = {};
    touched();
}

void Guide::put(const gallery::GenerationRecord::Control& control, const std::string& picture, bool otherDetector) {
    // What the record does not say (how many edges, in an old one) stays.
    controlnet::CardSettings card = card_.settings();
    card.id       = control.model;
    card.image    = picture;
    card.strength = control.strength;
    controlnet::applyImageSpec(control.image, card);
    if (otherDetector) card.detector.clear();
    card_.setOn(true);
    card_.put(card, familyOf(session_));
    preview_ = {};
    touched();
}

bool Guide::setKind(const QString& name) {
    for (const Kind& kind : kKinds) {
        if (name != QLatin1String(kind.name) || !card_.setKind(kind.reads)) continue;
        touched();
        return true;
    }
    return false;
}

bool Guide::setNet(const QString& id) {
    if (!card_.setNet(id.toStdString())) return false;
    touched();
    return true;
}

bool Guide::setWay(const QString& name) {
    ImageMethod method{};
    if (!controlnet::methodFromName(name.toStdString(), method) || !card_.setMethod(method)) return false;
    touched();
    return true;
}

bool Guide::setDetector(const QString& id) {
    if (!card_.setDetector(id.toStdString())) return false;
    touched();
    return true;
}

void Guide::setStrength(double strength) {
    card_.setStrength(static_cast<float>(strength));
    touched();
}

void Guide::setDetail(double detail) {
    card_.setEdgeDetail(static_cast<float>(detail));
    touched();
}

QString Guide::whyNot() const {
    if (!session_.models.current()) return QStringLiteral("No model yet: import one first.");
    return installed() ? QString()
                       : QStringLiteral("No ControlNet for %1 is installed.")
                             .arg(QString::fromLatin1(modelfamily::of(familyOf(session_)).name));
}

QString Guide::chipText() const {
    for (const Kind& kind : kKinds)
        if (kind.reads == card_.reads() && kind.reads != Reads::Unknown)
            return QStringLiteral("Guide: ") + QLatin1String(kind.words);
    return QStringLiteral("Guide");
}

QUrl Guide::picture() const {
    return hasPicture() ? QUrl::fromLocalFile(QString::fromStdString(card_.image())) : QUrl();
}

QString Guide::pictureName() const {
    return QString::fromStdString(std::filesystem::path(card_.image()).filename().string());
}

QUrl Guide::folder() const {
    const std::filesystem::path near =
        hasPicture() ? std::filesystem::path(card_.image()).parent_path()
                     : std::filesystem::path(platform::appPath(session_.settings.get().outputDir));
    std::error_code ec;
    return std::filesystem::is_directory(near, ec) ? QUrl::fromLocalFile(QString::fromStdString(near.string())) : QUrl();
}

QStringList Guide::kinds() const {
    QStringList out;
    for (const Kind& kind : kKinds)
        if (kind.reads != Reads::Unknown || card_.has(Reads::Unknown)) out.push_back(QString::fromLatin1(kind.words));
    return out;
}

QList<bool> Guide::kindsThere() const {
    QList<bool> out;
    for (const Kind& kind : kKinds) out.push_back(card_.has(kind.reads));
    return out;
}

int Guide::kind() const {
    if (!installed()) return -1;
    for (int i = 0; i < static_cast<int>(std::size(kKinds)); ++i)
        if (kKinds[i].reads == card_.reads()) return i;
    return -1;
}

QString Guide::kindNameAt(int index) const {
    return index >= 0 && index < static_cast<int>(std::size(kKinds)) ? QString::fromLatin1(kKinds[index].name)
                                                                     : QString();
}

QStringList Guide::nets() const {
    QStringList out;
    for (const controlnet::Entry& net : card_.netsOfKind()) out.push_back(QString::fromStdString(net.name));
    return out;
}

int Guide::net() const {
    const std::vector<controlnet::Entry> nets = card_.netsOfKind();
    for (std::size_t i = 0; i < nets.size(); ++i)
        if (card_.selected() && nets[i].id == card_.selected()->id) return static_cast<int>(i);
    return -1;
}

QString Guide::netIdAt(int index) const {
    const std::vector<controlnet::Entry> nets = card_.netsOfKind();
    return index >= 0 && static_cast<std::size_t>(index) < nets.size()
               ? QString::fromStdString(nets[static_cast<std::size_t>(index)].id) : QString();
}

QStringList Guide::ways() const {
    QStringList out;
    for (const ImageMethod method : card_.methods()) out.push_back(QString::fromLatin1(wordsOf(method, card_.reads())));
    return out;
}

int Guide::way() const {
    const std::vector<ImageMethod> methods = card_.methods();
    const auto at = std::find(methods.begin(), methods.end(), card_.method());
    return at == methods.end() ? -1 : static_cast<int>(at - methods.begin());
}

// Also of a way whose detector is gone, which is not among them.
QString Guide::wayText() const { return QString::fromLatin1(wordsOf(card_.method(), card_.reads())); }

QString Guide::wayNameAt(int index) const {
    const std::vector<ImageMethod> methods = card_.methods();
    return index >= 0 && static_cast<std::size_t>(index) < methods.size()
               ? QString::fromLatin1(controlnet::methodName(methods[static_cast<std::size_t>(index)])) : QString();
}

QStringList Guide::detectors() const {
    QStringList out;
    for (const controlnet::DetectorChoice& one : card_.detectorChoices()) out.push_back(QString::fromStdString(one.name));
    return out;
}

QString Guide::detectorIdAt(int index) const {
    const auto& choices = card_.detectorChoices();
    return index >= 0 && static_cast<std::size_t>(index) < choices.size()
               ? QString::fromStdString(choices[static_cast<std::size_t>(index)].id) : QString();
}

QString Guide::previewText() const {
    if (!hasPicture()) return {};
    if (const std::string note = card_.note(); !note.empty()) return QString::fromStdString(note);
    if (card_.picture() == controlnet::CardState::Picture::Awaited) return QString::fromStdString(card_.previewNote());
    const bool detects = card_.method() == ImageMethod::Pose || card_.method() == ImageMethod::Depth;
    return busy_ && detects && card_.picture() == controlnet::CardState::Picture::None
               ? QStringLiteral("Read when the run is over") : QString();
}

}  // namespace window
