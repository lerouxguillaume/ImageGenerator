#include "ImageTools.hpp"

#include "Session.hpp"
#include "ShownImage.hpp"
#include "../managers/Logger.hpp"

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

void ImageTools::select() {
    tools_.select();
    emit changed();
}

void ImageTools::takePaint() {
    tools_.paint(shown_.strip().shown(), shown_.size());
    tell();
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
    }
    tell();
}

void ImageTools::beginStroke() { tools_.edit().mask().beginStroke(); }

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

bool ImageTools::paints() const { return tools_.paintsOn(shown_.strip().shown()); }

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
