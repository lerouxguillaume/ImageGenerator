#pragma once
// The image of the Library that is looked at, for its pages: where it is in
// the grid, and when it is open its picture, its generation data and what it
// was made from. A thin adapter over library::View (which image), and
// gallery::summarize and gallery::history (what is said of it).
#include "../gallery/RecordSummary.hpp"
#include "../library/View.hpp"

#include <QObject>
#include <QString>
#include <QUrl>
#include <QVariantList>
#include <QtQml/qqmlregistration.h>

#include <optional>
#include <string>
#include <vector>

namespace window {

class FavouriteImages;
class LibraryImages;
class Session;

// The window's word for a row of an image's data.
QString labelOf(const std::string& label);
// The rows of an image's data; none for a file without any.
std::optional<std::vector<gallery::InfoRow>> recordRows(const Session& session, const std::string& file);

class LibraryView : public QObject {
    Q_OBJECT
    QML_ELEMENT
    QML_UNCREATABLE("made by the window")

    // Its row in the list, -1 for none; it is open.
    Q_PROPERTY(int row READ row NOTIFY changed)
    Q_PROPERTY(bool large READ large NOTIFY changed)
    // Of the open one: its file's name, "3 of 305", its size, its picture.
    Q_PROPERTY(QString name READ name NOTIFY changed)
    Q_PROPERTY(QString position READ position NOTIFY changed)
    Q_PROPERTY(QString sizeText READ sizeText NOTIFY changed)
    Q_PROPERTY(QUrl image READ image NOTIFY changed)
    Q_PROPERTY(bool favourite READ favourite NOTIFY changed)
    // Its data, each a map: label, value, block (a long text, under its
    // label); empty for a file without any.
    Q_PROPERTY(QVariantList rows READ rows NOTIFY changed)
    // What it was made from, the first image first and itself last, each a
    // map: file, what, thumb ("" when it is not in the list), here (it is
    // this one). Empty for an image that was not made from another.
    Q_PROPERTY(QVariantList steps READ steps NOTIFY changed)

public:
    LibraryView(Session& session, LibraryImages& images, FavouriteImages& favourites, QObject* parent = nullptr);

    // By the file's name, also one the filters hide. False: the folder does
    // not have it.
    bool open(const QString& name);
    // One of the output folder that the list may not have yet.
    void openNew(const std::string& name);
    // Marked in the grid; the filters are let go when they hide it.
    void selectNew(const std::string& name);
    void close();
    // To the newer one (-1) or the older one (1). False: there is none.
    bool step(int way);
    // Deleted images are back: the last of them is looked at.
    void restored(const std::vector<std::string>& names);

    // The grid's keys move the mark, as a menu's do its row: "left", "right",
    // "up", "down", "home", "end".
    Q_INVOKABLE void move(const QString& key, int columns);
    // The file name at a row, which library.open is asked with.
    Q_INVOKABLE QString nameAt(int row) const;

    // The open image's path; "" when none is open.
    std::string file() const;
    QString     whyNotOpen() const;       // no image is open
    QString     whyNotMarked() const;     // nor is one marked in the grid
    QString     whyNotStep(int way) const;
    QString     whyNotDelete() const;     // none is open, and none is ticked
    QString     whyNotSheet() const;
    QString     whyNotCreate() const;     // none is open, or it has no data

    int          row() const { return view_.row(); }
    bool         large() const { return view_.large(); }
    QString      name() const { return QString::fromStdString(view_.name()); }
    QString      position() const;
    bool         favourite() const;
    QString      sizeText() const { return sizeText_; }
    QUrl         image() const { return image_; }
    QVariantList rows() const { return rows_; }
    QVariantList steps() const { return steps_; }

signals:
    void changed();
    void largeSwitched();
    // Its row is to be brought in sight: it was chosen, and not moved by an
    // image that came before it.
    void chosen();

private:
    void follow(bool read);
    void read();
    void tell(bool chosen);

    Session&       session_;
    LibraryImages& images_;
    FavouriteImages& favourites_;
    library::View  view_;
    bool           wasLarge_ = false;
    QString        sizeText_;
    QUrl           image_;
    QVariantList   rows_;
    QVariantList   steps_;
};

}  // namespace window
