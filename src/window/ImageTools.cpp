#include "ImageTools.hpp"

#include "Session.hpp"
#include "ShownImage.hpp"
#include "../job/GenerationJobBuilder.hpp"
#include "../managers/Logger.hpp"
#include "../size/RunPlan.hpp"

#include <filesystem>
#include <iterator>
#include <string_view>
#include <utility>

namespace window {

ImageTools::ImageTools(Session& session, ShownImage& shown, Raise raise, QObject* parent)
    : QObject(parent), session_(session), shown_(shown), raise_(std::move(raise)) {
    // Whether the source is the image shown.
    connect(&shown_, &ShownImage::changed, this, &ImageTools::changed);
}

void ImageTools::tell() {
    emit maskChanged();
    emit changed();
}

void ImageTools::putDown() {
    tools_.putDown();
    // The source may be gone with it.
    tell();
}

void ImageTools::takePaint() {
    tools_.paint(shown_.strip().shown(), shown_.size());
    tell();
}

void ImageTools::takeExtend() {
    tools_.extend(shown_.strip().shown(), shown_.size());
    tell();
}

void ImageTools::takeGuide() {
    tools_.guide();
    tell();
}

void ImageTools::takeRegions() {
    tools_.regions();
    tell();
}

void ImageTools::lookAtImage() {
    if (tools_.lookAtImage()) emit changed();
}

void ImageTools::redraw() {
    tools_.redraw(shown_.strip().shown(), shown_.size());
    Logger::info("Redraw from " + edit().source() + " (" + std::to_string(edit().sourceSize().w) + "x"
                 + std::to_string(edit().sourceSize().h) + ")");
    tell();
}

void ImageTools::stop() {
    tools_.stop();
    tell();
}

void ImageTools::deleted(const std::string& file) {
    if (tools_.imageDeleted(std::filesystem::path(file))) tell();
}

void ImageTools::readModel() {
    const models::Entry* model = session_.models.current();
    if (model && !model->capabilities.vaeEncoderAvailable && tools_.modelCannotEdit()) {
        Logger::info("Redraw ended: " + model->displayName + " cannot start from an image");
        raise_(notice::Kind::Done, "Redraw stopped", model->displayName + " cannot start from an image.");
    } else if (model && !imagesize::canExtend(jobbuilder::capableOf(model->capabilities))
               && tools_.modelCannotExtend()) {
        Logger::info("Extend ended: " + model->displayName + " has one size");
        raise_(notice::Kind::Done, "Extend stopped", model->displayName + " has one size: it cannot extend an image.");
    }
    tell();
}

bool ImageTools::beginStroke(bool erase) {
    const std::string before = edit().source();
    if (!tools_.beginStroke(shown_.strip().shown(), shown_.size(), erase || edit().erases())) return false;
    if (edit().source() == before) return true;
    Logger::info("Paint goes on from " + edit().source() + " (" + std::to_string(edit().sourceSize().w) + "x"
                 + std::to_string(edit().sourceSize().h) + ")");
    tell();
    return true;
}

void ImageTools::stroke(QPointF from, QPointF to, bool erase) {
    inpaint::MaskCanvas& mask     = tools_.edit().mask();
    const unsigned       revision = mask.revision();
    const bool           was      = mask.empty();
    const bool           undoes   = mask.canUndo();
    mask.stroke(static_cast<float>(from.x()), static_cast<float>(from.y()), static_cast<float>(to.x()),
                static_cast<float>(to.y()), edit().brushRadius(), !erase && !edit().erases());
    if (mask.revision() == revision) return;
    emit maskChanged();
    // At each move of the mouse: the rest is told only what it goes by.
    if (mask.empty() != was || mask.canUndo() != undoes) emit changed();
}

void ImageTools::undoStroke() {
    inpaint::MaskCanvas& mask = tools_.edit().mask();
    mask.undo();
    // In the middle of a stroke: what is left of it is another one.
    mask.beginStroke();
    tell();
}

void ImageTools::clearPaint() {
    tools_.edit().clearMask();
    tell();
}

void ImageTools::setErases(bool erases) {
    tools_.edit().setErases(erases);
    emit changed();
}

void ImageTools::setBrushSize(double size) {
    tools_.edit().setBrushSize(size);
    emit changed();
}

void ImageTools::stepBrush(int way) { setBrushSize(brushSize() + 2 * way * brushStep()); }

bool ImageTools::setFill(const QString& name) {
    const std::string id   = name.toStdString();
    const auto        fill = inpaint::maskFillFromId(id == "original" ? "" : id);
    if (!fill) return false;
    tools_.edit().setFill(*fill);
    emit changed();
    return true;
}

bool ImageTools::setFillColour(const QString& hex) {
    const auto colour = inpaint::colourFromHex(hex.trimmed().toStdString());
    if (colour) tools_.edit().setFillColour(*colour);
    // Refused too: the field shows the colour it keeps.
    emit changed();
    return colour.has_value();
}

bool ImageTools::setRecolour(const QString& hex) {
    const auto colour = inpaint::colourFromHex(hex.trimmed().toStdString());
    if (colour) tools_.edit().setRecolour(*colour);
    emit changed();
    return colour.has_value();
}

bool ImageTools::setSoftEdge(const QString& asked) {
    bool      number = false;
    const int pixels = asked.toInt(&number);
    if (asked != QLatin1String("auto") && (!number || pixels < 0)) return false;
    tools_.edit().setSoftEdge(number ? pixels : edit::kAutoEdge);
    emit changed();
    return true;
}

QString ImageTools::whyNotRedraw() const {
    if (shown_.strip().shown().empty()) return QStringLiteral("No image is shown.");
    const models::Entry* model = session_.models.current();
    if (!model) return QStringLiteral("No model yet: import one first.");
    if (!model->capabilities.vaeEncoderAvailable) return QStringLiteral("This model cannot start from an image.");
    return shown_.size().w > 0 ? QString() : QStringLiteral("The image could not be read.");
}

// An image being redrawn is enough, whatever is shown.
QString ImageTools::whyNotPaint() const { return redraws() ? QString() : whyNotRedraw(); }

QString ImageTools::whyNotExtend() const {
    if (const QString why = whyNotPaint(); !why.isEmpty()) return why;
    const models::Entry* model = session_.models.current();
    return model && imagesize::canExtend(jobbuilder::capableOf(model->capabilities))
               ? QString() : QStringLiteral("This model has one size.");
}

QString ImageTools::whyNotRun() const {
    const models::Entry* model = session_.models.current();
    return QString::fromStdString(tools_.whyNotRun(model ? model->type : ModelType::SD15));
}

bool ImageTools::paints() const { return tools_.paintsOn(shown_.strip().shown()) && shown_.size().w > 0; }

namespace {
struct Fill {
    MaskFill    fill;
    const char* name;    // as create.fill is asked
    const char* words;
};
constexpr Fill kFills[] = {
    {MaskFill::Original, "original", "From the image"},
    {MaskFill::Surroundings, "surroundings", "From its surroundings"},
    {MaskFill::Colour, "colour", "From a colour"},
    {MaskFill::Noise, "noise", "From noise"},
};
}  // namespace

namespace {
struct Side {
    int         side;    // as edit::Session counts them
    const char* name;    // as create.extendside is asked
    const char* words;
};
constexpr Side kSides[] = {{0, "left", "Left"}, {2, "right", "Right"}, {1, "top", "Top"}, {3, "bottom", "Bottom"}};

QString textOf(imagesize::Size size) { return QStringLiteral("%1 × %2").arg(size.w).arg(size.h); }
}  // namespace

QStringList ImageTools::sides() const {
    QStringList out;
    for (const Side& side : kSides) out.push_back(QString::fromLatin1(side.words));
    return out;
}

QList<bool> ImageTools::sidesOn() const {
    const outpaint::Sides& on     = edit().extend();
    const int              all[4] = {on.left, on.top, on.right, on.bottom};
    QList<bool> out;
    for (const Side& side : kSides) out.push_back(all[side.side] > 0);
    return out;
}

bool ImageTools::toggleSide(const QString& name) {
    for (const Side& side : kSides) {
        if (name != QLatin1String(side.name)) continue;
        tools_.edit().toggleExtend(side.side);
        emit changed();
        return true;
    }
    return false;
}

QString ImageTools::sideNameAt(int index) const {
    return index >= 0 && index < static_cast<int>(std::size(kSides)) ? QString::fromLatin1(kSides[index].name)
                                                                     : QString();
}

void ImageTools::setExtendAmount(double amount) {
    tools_.edit().setExtendAmount(amount);
    emit changed();
}

outpaint::Plan ImageTools::plan() const {
    const models::Entry*  model  = session_.models.current();
    const imagesize::Size source = edit().sourceSize();
    if (!model || source.w <= 0 || source.h <= 0) return {};
    return outpaint::plan(source.w, source.h, edit().extend(), model->type);
}

QString ImageTools::extendText() const {
    const outpaint::Plan plan = this->plan();
    if (plan.base.w <= 0) return {};
    return plan.added.any() ? textOf(plan.base) + QStringLiteral(" → ") + textOf(plan.canvas) : textOf(plan.base);
}

QString ImageTools::extendLimit() const {
    // The amount is in whole steps: what differs is what did not fit.
    return plan().differsFrom(edit().extend()) ? QStringLiteral("The most this model takes") : QString();
}

QRectF ImageTools::extended() const {
    const outpaint::Plan plan = this->plan();
    if (!plan.added.any()) return {0, 0, 1, 1};
    const double w = plan.base.w, h = plan.base.h;
    return {-plan.x / w, -plan.y / h, plan.canvas.w / w, plan.canvas.h / h};
}

double ImageTools::sourceShape() const {
    const imagesize::Size source = edit().sourceSize();
    return source.w > 0 && source.h > 0 ? static_cast<double>(source.w) / source.h : 1.0;
}

QStringList ImageTools::fills() const {
    QStringList out;
    for (const Fill& fill : kFills) out.push_back(QString::fromLatin1(fill.words));
    return out;
}

int ImageTools::fill() const {
    for (int i = 0; i < static_cast<int>(std::size(kFills)); ++i)
        if (kFills[i].fill == edit().fill()) return i;
    return 0;
}

QString ImageTools::fillNameAt(int index) const {
    return index >= 0 && index < static_cast<int>(std::size(kFills)) ? QString::fromLatin1(kFills[index].name)
                                                                     : QString();
}

QString ImageTools::fillColour() const { return QString::fromStdString(inpaint::hexOfColour(edit().fillColour())); }

QString ImageTools::recolour() const { return QString::fromStdString(inpaint::hexOfColour(edit().recolour())); }

int ImageTools::softEdge() const {
    const models::Entry* model = session_.models.current();
    const imagesize::Size source = edit().sourceSize();
    if (!model || source.w <= 0) return 0;
    // An extension's own is wider (outpaint::featherRadius).
    if (const outpaint::Plan plan = this->plan(); plan.added.any() && edit().softEdge() < 0)
        return outpaint::featherRadius(plan.canvas.w, plan.canvas.h);
    const imagesize::Size run = imagesize::forSource(source.w, source.h, model->type);
    return inpaint::featherRadiusFor(run.w, run.h, edit().softEdge());
}

QString ImageTools::tool() const {
    const std::string_view id = create::idOf(tools_.tool());
    return QString::fromLatin1(id.data(), static_cast<qsizetype>(id.size()));
}

QUrl ImageTools::source() const {
    return redraws() ? QUrl::fromLocalFile(QString::fromStdString(edit().source())) : QUrl();
}

QString ImageTools::sourceName() const {
    return QString::fromStdString(std::filesystem::path(edit().source()).filename().string());
}

bool ImageTools::sourceShown() const { return redraws() && shown_.strip().shown() == edit().source(); }

double ImageTools::change() const { return static_cast<double>(edit().strength()); }

void ImageTools::setChange(double change) {
    tools_.edit().setStrength(change);
    emit changed();
}

}  // namespace window
