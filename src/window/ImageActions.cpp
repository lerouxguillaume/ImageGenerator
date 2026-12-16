#include "ImageActions.hpp"

#include "FavouriteImages.hpp"
#include "Notices.hpp"
#include "Session.hpp"
#include "ShownImage.hpp"
#include "../gallery/OutputGallery.hpp"
#include "../gallery/Trash.hpp"
#include "../job/VaryJobBuilder.hpp"
#include "../managers/Logger.hpp"
#include "../platform/ExecutablePath.hpp"

#include <QClipboard>
#include <QGuiApplication>
#include <QImage>

#include <filesystem>
#include <system_error>
#include <utility>

namespace window {

ImageActions::ImageActions(Session& session, ShownImage& shown, Notices& notices, FavouriteImages& favourites,
                           std::function<std::vector<std::string>()> loras,
                           std::function<std::vector<detect::DetectorInfo>()> detectors,
                           std::function<const upscale::UpscalerInfo*()> upscaler, std::function<long long()> cardMb,
                           QObject* parent)
    : QObject(parent), session_(session), shown_(shown), notices_(notices), favourites_(favourites), loras_(std::move(loras)),
      detectors_(std::move(detectors)), upscaler_(std::move(upscaler)), cardMb_(std::move(cardMb)) {
    connect(&shown_, &ShownImage::changed, this, &ImageActions::read);
    connect(&favourites_, &FavouriteImages::changed, this, &ImageActions::changed);
}

std::string ImageActions::outputDir() const {
    return gallery::absoluteOutputDir(session_.settings.get().outputDir, platform::executableDir());
}

void ImageActions::read() {
    // The data of a file that stays shown is not read again.
    if (const std::string& file = shown_.strip().shown(); file != file_) {
        file_   = file;
        record_ = file.empty() ? std::nullopt : gallery::readRecord(std::filesystem::path(file));
        inOutput_ = !file.empty()
                    && gallery::isDirectChild(std::filesystem::path(file), std::filesystem::path(outputDir()));
    }
    emit changed();
}

std::optional<std::int64_t> ImageActions::seed() const {
    return record_ ? std::optional<std::int64_t>(record_->seed) : std::nullopt;
}

QString ImageActions::whyNotShown() const { return file_.empty() ? QStringLiteral("No image is shown.") : QString(); }

QString ImageActions::whyNotVary() const {
    if (const QString none = whyNotShown(); !none.isEmpty()) return none;
    return QString::fromStdString(
        vary::requestFromRecord(record_ ? &*record_ : nullptr, session_.models.list(), loras_(), 0, {}).whyNot);
}

QString ImageActions::whyNotSeed() const {
    if (const QString none = whyNotShown(); !none.isEmpty()) return none;
    return record_ ? QString() : QStringLiteral("This image has no settings of the app.");
}

detail::Installed ImageActions::installed() const {
    detail::Installed out;
    for (const models::Entry& m : session_.models.list())
        out.models.push_back({m.id, m.path, m.capabilities.vaeEncoderAvailable, m.capabilities.loraCompatible});
    out.loras     = loras_();
    out.detectors = detectors_();
    return out;
}

QString ImageActions::whyNotFaces() const {
    if (const QString none = whyNotShown(); !none.isEmpty()) return none;
    return QString::fromStdString(detail::requestFromRecord(record_ ? &*record_ : nullptr, installed()).whyNot());
}

sharpen::Installed ImageActions::forSharpen() const {
    const upscale::UpscalerInfo* upscaler = upscaler_();
    return {.models = session_.models.list(), .loras = loras_(),
            .upscaler = upscaler ? std::optional(*upscaler) : std::nullopt, .cardMb = cardMb_()};
}

sharpen::FromRecord ImageActions::sharpenRequest() const {
    return sharpen::requestFromRecord(record_ ? &*record_ : nullptr, forSharpen());
}

QString ImageActions::whyNotSharpen() const {
    if (const QString none = whyNotShown(); !none.isEmpty()) return none;
    return QString::fromStdString(sharpenRequest().whyNot);
}

QString ImageActions::sharpenSaid() const {
    const imagesize::Size size = sharpenRequest().size;
    return size.w > 0 ? QStringLiteral("Sharpen detail · %1 × %2").arg(size.w).arg(size.h)
                      : QStringLiteral("Sharpen detail");
}

bool ImageActions::favourite() const {
    return inOutput_ && favourites_.has(std::filesystem::path(file_).filename().string());
}

QString ImageActions::whyNotDelete() const {
    if (const QString none = whyNotShown(); !none.isEmpty()) return none;
    return inOutput_ ? QString() : QStringLiteral("It is not in the output folder.");
}

QString ImageActions::whyNotUndo() const {
    return shown_.strip().gone().empty() ? QStringLiteral("Nothing was deleted.") : QString();
}

bool ImageActions::copy(const std::string& file) {
    const QImage picture(QString::fromStdString(file));
    if (picture.isNull()) {
        Logger::warn("Copy: the image could not be read: " + file);
        notices_.post(notice::Kind::Error, "Not copied", "The image could not be read.");
        return false;
    }
    QGuiApplication::clipboard()->setImage(picture);
    notices_.post(notice::Kind::Done, "Image copied", "");
    return true;
}

bool ImageActions::remove(const std::string& asked) {
    // The one shown by that name, however its path is written (one dropped):
    // the strip knows it so.
    std::error_code   ec;
    const std::string file = std::filesystem::equivalent(asked, file_, ec) ? file_ : asked;
    const gallery::Deleted deleted = gallery::deleteImage(std::filesystem::path(file), outputDir());
    if (!deleted.ok) {
        const std::string why = deleted.refused ? "It is not an image of the output folder." : deleted.error;
        Logger::error("Image not deleted: " + file + ": " + why);
        notices_.post(notice::Kind::Error, "Image not deleted", why);
        return false;
    }
    Logger::info("Image deleted: " + file + " (now " + deleted.trashed + ")");
    shown_.change([&file](create::ImageStrip& strip) { strip.removed(file); });
    // One card for several in a row: its Undo takes back the last of them,
    // then the one before.
    undoNotice_ = notices_.post(notice::Kind::Done, "Image deleted", "", {"frame.undodelete", "Undo"});
    return true;
}

std::string ImageActions::undo() {
    const std::vector<std::string> gone = shown_.strip().gone();
    if (gone.empty()) return {};
    const std::string& file = gone.back();
    const auto         fail = [this, &file](const std::string& why) {
        Logger::error("Image not restored: " + file + ": " + why);
        notices_.post(notice::Kind::Error, "Image not restored", why);
        return std::string();
    };
    // The record's last deletion can be another program's (the delete command).
    const auto last = gallery::lastDeleted(outputDir());
    if (!last || last->name != std::filesystem::path(file).filename().string())
        return fail("It is no longer the last image deleted: it is in the trash folder of the output folder.");
    const gallery::Restored restored = gallery::restoreLastDeleted(outputDir());
    if (!restored.ok) return fail(restored.error);
    Logger::info("Image restored: " + restored.path);
    shown_.change([&file](create::ImageStrip& strip) { strip.restored(file); });
    if (shown_.strip().gone().empty()) notices_.close(undoNotice_);
    return restored.path;
}

}  // namespace window
