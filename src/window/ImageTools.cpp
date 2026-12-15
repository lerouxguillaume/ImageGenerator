#include "ImageTools.hpp"

#include "Session.hpp"
#include "ShownImage.hpp"
#include "../managers/Logger.hpp"

#include <filesystem>
#include <string_view>
#include <utility>

namespace window {

ImageTools::ImageTools(Session& session, ShownImage& shown, Raise raise, QObject* parent)
    : QObject(parent), session_(session), shown_(shown), raise_(std::move(raise)) {
    // Whether the source is the image shown.
    connect(&shown_, &ShownImage::changed, this, &ImageTools::changed);
}

void ImageTools::take(create::Tool tool) {
    tools_.take(tool);
    emit changed();
}

void ImageTools::redraw() {
    const std::string& file = shown_.strip().shown();
    edit_.begin(file, shown_.size());
    Logger::info("Redraw from " + file + " (" + std::to_string(edit_.sourceSize().w) + "x"
                 + std::to_string(edit_.sourceSize().h) + ")");
    emit changed();
}

void ImageTools::stop() {
    edit_.leave();
    emit changed();
}

void ImageTools::deleted(const std::string& file) {
    if (edit_.imageDeleted(std::filesystem::path(file))) emit changed();
}

void ImageTools::readModel() {
    const models::Entry* model = session_.models.current();
    if (model && !model->capabilities.vaeEncoderAvailable && edit_.modelCannotEdit()) {
        Logger::info("Redraw ended: " + model->displayName + " cannot start from an image");
        raise_(notice::Kind::Done, "Redraw stopped", model->displayName + " cannot start from an image.");
    }
    emit changed();
}

QString ImageTools::whyNotRedraw() const {
    if (shown_.strip().shown().empty()) return QStringLiteral("No image is shown.");
    const models::Entry* model = session_.models.current();
    if (!model) return QStringLiteral("No model yet: import one first.");
    if (!model->capabilities.vaeEncoderAvailable) return QStringLiteral("This model cannot start from an image.");
    return shown_.size().w > 0 ? QString() : QStringLiteral("The image could not be read.");
}

QString ImageTools::tool() const {
    const std::string_view id = create::idOf(tools_.tool());
    return QString::fromLatin1(id.data(), static_cast<qsizetype>(id.size()));
}

QUrl ImageTools::source() const {
    return redraws() ? QUrl::fromLocalFile(QString::fromStdString(edit_.source())) : QUrl();
}

QString ImageTools::sourceName() const {
    return QString::fromStdString(std::filesystem::path(edit_.source()).filename().string());
}

bool ImageTools::sourceShown() const { return redraws() && shown_.strip().shown() == edit_.source(); }

double ImageTools::change() const { return static_cast<double>(edit_.strength()); }

void ImageTools::setChange(double change) {
    edit_.setStrength(change);
    emit changed();
}

}  // namespace window
