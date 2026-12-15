#pragma once
// What the toolbar of Create does with the image shown, but for the runs
// (JobQueue's): copy it, delete it, bring back the last one deleted, and its
// data, which Vary and Keep go by. Not seen by the pages: each action is a
// command, with why it is not offered. The rules are gallery::Trash's,
// vary::requestFromRecord's and create::ImageStrip's.
#include "../gallery/ImageMetadata.hpp"
#include "../notice/NoticeList.hpp"

#include <QObject>
#include <QString>

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace window {

class Notices;
class Session;
class ShownImage;

class ImageActions : public QObject {
    Q_OBJECT

public:
    // `loras`: the files of the LoRA folder.
    ImageActions(Session& session, ShownImage& shown, Notices& notices,
                 std::function<std::vector<std::string>()> loras, QObject* parent = nullptr);

    // The file shown, "" for none; its seed, when it was made by the app.
    const std::string&          file() const { return file_; }
    std::optional<std::int64_t> seed() const;

    // Why each is not offered; "" when it is.
    QString whyNotShown() const;
    QString whyNotVary() const;
    QString whyNotKeep() const;
    QString whyNotDelete() const;
    QString whyNotUndo() const;

    // False: not done, which a notice says.
    bool copy();
    bool remove();
    // The last image deleted since the app was opened.
    bool undo();

signals:
    // Another image is shown, or its place changed.
    void changed();

private:
    void        read();
    std::string outputDir() const;

    Session&                                  session_;
    ShownImage&                               shown_;
    Notices&                                  notices_;
    std::function<std::vector<std::string>()> loras_;
    std::string                               file_;
    std::optional<gallery::GenerationRecord>  record_;
    bool                                      inOutput_ = false;   // directly in the output folder
    int                                       undoNotice_ = 0;     // the card that offers Undo
};

}  // namespace window
