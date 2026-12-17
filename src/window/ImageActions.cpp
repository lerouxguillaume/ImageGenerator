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

#include <algorithm>
#include <filesystem>
#include <system_error>
#include <utility>

namespace window {
namespace {

// "Image deleted", "12 images deleted".
std::string titleOf(std::size_t count, const std::string& what) {
    return count == 1 ? "Image " + what : std::to_string(count) + " images " + what;
}

// A notice has room for a few lines; the log has them all.
std::string shortList(const std::vector<std::string>& lines) {
    constexpr std::size_t kSaid = 3;
    std::string           out;
    for (std::size_t i = 0; i < std::min(lines.size(), kSaid); ++i) out += (i > 0 ? "\n" : "") + lines[i];
    if (lines.size() > kSaid) out += "\nand " + std::to_string(lines.size() - kSaid) + " more";
    return out;
}

}  // namespace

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

QString ImageActions::seedText() const { return record_ ? QString::number(record_->seed) : QString(); }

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

std::vector<std::string> ImageActions::remove(const std::vector<std::string>& asked) {
    std::vector<std::string> gone;
    std::vector<std::string> kept;
    for (const std::string& one : asked) {
        // The one shown by that name, however its path is written (one
        // dropped): the strip knows it so.
        std::error_code        ec;
        const std::string      file    = std::filesystem::equivalent(one, file_, ec) ? file_ : one;
        const gallery::Deleted deleted = gallery::deleteImage(std::filesystem::path(file), outputDir());
        if (deleted.ok) {
            Logger::info("Image deleted: " + file + " (now " + deleted.trashed + ")");
            gone.push_back(file);
            continue;
        }
        const std::string why = deleted.refused ? "It is not an image of the output folder." : deleted.error;
        Logger::error("Image not deleted: " + file + ": " + why);
        kept.push_back(asked.size() == 1 ? why : std::filesystem::path(file).filename().string() + ": " + why);
    }
    if (!kept.empty()) notices_.post(notice::Kind::Error, titleOf(kept.size(), "not deleted"), shortList(kept));
    if (gone.empty()) return gone;
    shown_.change([&gone](create::ImageStrip& strip) { strip.removed(gone); });
    // One card at a time: its Undo takes back the last deletion, then the one
    // before. Another of as many images is the same card.
    const int before = undoNotice_;
    undoOf_          = gone.size();
    undoNotice_ = notices_.post(notice::Kind::Done, titleOf(undoOf_, "deleted"), "", {"frame.undodelete", "Undo"});
    if (before != undoNotice_) notices_.close(before);
    return gone;
}

std::vector<std::string> ImageActions::undo() {
    std::vector<std::string> files = shown_.strip().goneLast();
    std::reverse(files.begin(), files.end());
    std::vector<std::string> back;
    std::vector<std::string> lost;
    for (const std::string& file : files) {
        // By its name: another program (the delete command) can have deleted
        // others since. In the folder it was deleted from, which is the
        // output folder of that moment: Settings may have changed it since.
        const std::string       name   = std::filesystem::path(file).filename().string();
        const std::string       parent = std::filesystem::path(file).parent_path().string();
        const std::string       folder = parent.empty() ? outputDir() : parent;
        const auto              last   = gallery::lastDeleted(folder, name);
        const gallery::Restored restored =
            last ? gallery::restore(*last, folder) : gallery::Restored{false, "", "It is no longer in the trash."};
        if (restored.ok) {
            Logger::info("Image restored: " + restored.path);
            back.push_back(file);
            continue;
        }
        Logger::error("Image not restored: " + file + ": " + restored.error);
        lost.push_back(files.size() == 1 ? restored.error : name + ": " + restored.error);
    }
    if (!lost.empty()) notices_.post(notice::Kind::Error, titleOf(lost.size(), "not restored"), shortList(lost));
    shown_.change([&files, &back](create::ImageStrip& strip) {
        for (const std::string& file : files) {
            if (std::find(back.begin(), back.end(), file) != back.end()) strip.restored(file);
            else strip.forget(file);
        }
    });
    // The card stays for the deletion before when it says the same.
    if (shown_.strip().goneLast().size() != undoOf_) notices_.close(undoNotice_);
    return back;
}

std::vector<std::string> ImageActions::restore(const std::vector<gallery::Trashed>& images) {
    std::vector<std::string> back;
    std::vector<std::string> lost;
    for (const gallery::Trashed& image : images) {
        const gallery::Restored restored = gallery::restore(image, outputDir());
        if (restored.ok) {
            Logger::info("Image restored: " + restored.path);
            back.push_back(restored.path);
            continue;
        }
        Logger::error("Image not restored: " + image.trashed + ": " + restored.error);
        lost.push_back(images.size() == 1 ? restored.error : image.name + ": " + restored.error);
    }
    if (!lost.empty()) notices_.post(notice::Kind::Error, titleOf(lost.size(), "not restored"), shortList(lost));
    if (back.empty()) return back;
    // Those deleted since the start are no longer Undo's, and have their
    // place in the strip again. The others leave Create as it is.
    shown_.change([&back](create::ImageStrip& strip) {
        const std::vector<std::string> gone = strip.gone();
        for (auto file = gone.rbegin(); file != gone.rend(); ++file)
            for (const std::string& path : back)
                if (std::filesystem::path(*file).filename() == std::filesystem::path(path).filename())
                    strip.restored(*file);
    });
    if (shown_.strip().goneLast().size() != undoOf_) notices_.close(undoNotice_);
    notices_.post(notice::Kind::Done, titleOf(back.size(), "restored"), "");
    return back;
}

}  // namespace window
