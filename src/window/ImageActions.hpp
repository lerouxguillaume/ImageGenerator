#pragma once
// What the toolbar of Create does with the image shown, but for the runs
// (JobQueue's): copy it, delete it, bring back the last one deleted (these
// three the Library's too), and its
// data, which Vary and the reuse of its seed go by. Each action is a command, with why it is not
// offered; the pages read only what a tip says of the image. The rules are
// gallery::Trash's, vary::requestFromRecord's, sharpen::requestFromRecord's and
// create::ImageStrip's.
#include "../gallery/ImageMetadata.hpp"
#include "../gallery/Trash.hpp"
#include "../job/DetailJobBuilder.hpp"
#include "../job/SharpenJobBuilder.hpp"
#include "../notice/NoticeList.hpp"

#include <QObject>
#include <QString>
#include <QtQml/qqmlregistration.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace window {

class FavouriteImages;
class Notices;
class Session;
class ShownImage;

class ImageActions : public QObject {
    Q_OBJECT
    QML_ELEMENT
    QML_UNCREATABLE("made by the window")

    // It is a favourite.
    Q_PROPERTY(bool favourite READ favourite NOTIFY changed)
    // "Sharpen detail · 1152 × 1152": the size it would make of this image.
    Q_PROPERTY(QString sharpenSaid READ sharpenSaid NOTIFY changed)
    // Its seed, "" when it has none to give.
    Q_PROPERTY(QString seed READ seedText NOTIFY changed)

public:
    // `loras`: the files of the LoRA folder. `detectors`: those installed.
    // `upscaler`: the one in use, null for none; `cardMb`: the card's memory.
    ImageActions(Session& session, ShownImage& shown, Notices& notices, FavouriteImages& favourites,
                 std::function<std::vector<std::string>()> loras,
                 std::function<std::vector<detect::DetectorInfo>()> detectors,
                 std::function<const upscale::UpscalerInfo*()> upscaler, std::function<long long()> cardMb,
                 QObject* parent = nullptr);

    // The file shown, "" for none; its seed, when it was made by the app.
    const std::string&          file() const { return file_; }
    std::optional<std::int64_t> seed() const;
    QString                     seedText() const;

    // What Fix faces looks the names of an image up in.
    detail::Installed installed() const;
    // The same for Sharpen detail, with what enlarges it.
    sharpen::Installed forSharpen() const;
    QString            sharpenSaid() const;
    bool               favourite() const;

    // Why each is not offered; "" when it is.
    QString whyNotShown() const;
    QString whyNotVary() const;
    QString whyNotSeed() const;
    QString whyNotFaces() const;
    QString whyNotSharpen() const;
    QString whyNotDelete() const;
    QString whyNotUndo() const;

    // False: not done, which a notice says.
    // `file`: any image, the one shown or one of the Library.
    bool copy(const std::string& file);
    // To the trash, together: one Undo brings them all back. Returns those
    // that went; a notice says which did not.
    std::vector<std::string> remove(const std::vector<std::string>& files);
    // The last deletion since the app was opened, on either screen. Returns
    // the images that are back; a notice says which are not.
    std::vector<std::string> undo();
    // Those images of the trash, whenever they were deleted; the same.
    std::vector<std::string> restore(const std::vector<gallery::Trashed>& images);

signals:
    // Another image is shown, or its place changed.
    void changed();

private:
    void        read();
    sharpen::FromRecord sharpenRequest() const;
    std::string outputDir() const;

    Session&                                  session_;
    ShownImage&                               shown_;
    Notices&                                  notices_;
    FavouriteImages&                          favourites_;
    std::function<std::vector<std::string>()> loras_;
    std::function<std::vector<detect::DetectorInfo>()> detectors_;
    std::function<const upscale::UpscalerInfo*()>      upscaler_;
    std::function<long long()>                         cardMb_;
    std::string                               file_;
    std::optional<gallery::GenerationRecord>  record_;
    bool                                      inOutput_ = false;   // directly in the output folder
    int                                       undoNotice_ = 0;     // the card that offers Undo
    std::size_t                               undoOf_     = 0;     // how many images it speaks of
};

}  // namespace window
