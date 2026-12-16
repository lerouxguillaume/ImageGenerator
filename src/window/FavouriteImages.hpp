#pragma once
// The hearts of the output folder's images, for the objects that show one
// (ImageActions, LibraryView, LibraryImages). The rules and the file are
// gallery::Favourites'; here what was read of it last, read again when the
// folder is.
#include "../gallery/Favourites.hpp"

#include <QObject>

#include <filesystem>
#include <set>
#include <string>

namespace window {

class Notices;
class Session;

class FavouriteImages : public QObject {
    Q_OBJECT

public:
    FavouriteImages(Session& session, Notices& notices, QObject* parent = nullptr);

    // By the file's name, in the output folder.
    bool has(const std::string& name) const { return held_.names.contains(name); }
    const std::set<std::string>& names() const { return held_.names; }
    // The heart given or taken. False: not written, which a notice says.
    bool toggle(const std::string& name);
    // The folder changed, or is another one.
    void readAgain();

signals:
    void changed();

private:
    std::filesystem::path folder() const;
    void                  take(gallery::Favourites read);

    Session&            session_;
    Notices&            notices_;
    gallery::Favourites held_;
};

}  // namespace window
