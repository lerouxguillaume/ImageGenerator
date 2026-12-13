#pragma once
// The search of the top bar (Ctrl K), for the pages: whether it is open, the
// text typed, and the commands it lists for that text, the best first. Which
// are listed and in what order is command::match's; this adds, for each row,
// its shortcut as shown and why it is not offered now. A pick closes it and
// asks the window's Commands, as "palette". It is opened and closed by a
// command (frame.search, search.close).
#include "FrameObject.hpp"

#include <QObject>
#include <QString>
#include <QVariantList>
#include <QtQml/qqmlregistration.h>

#include <functional>

namespace window {

class Palette : public QObject {
    Q_OBJECT
    Q_PROPERTY(bool open READ open NOTIFY openChanged)
    // What the user types in its field.
    Q_PROPERTY(QString typed READ typed WRITE type NOTIFY typedChanged)
    // Each a map: id, title, icon (a name of the icons), keys (its shortcut
    // as shown, or ""), why (why it is not offered, or "").
    Q_PROPERTY(QVariantList rows READ rows NOTIFY rowsChanged)

public:
    // `whyNot`: why a command is not offered now, "" when it is. `ask`: runs
    // the command of that id, as asked from the search.
    Palette(std::function<QString(const QString& id)> whyNot, std::function<void(const QString& id)> ask,
            QObject* parent = nullptr);

    bool open() const { return open_; }
    // Opened empty each time.
    void setOpen(bool open);

    QString typed() const { return typed_; }
    void    type(const QString& typed);

    QVariantList rows() const { return rows_; }
    // What a command is offered on has changed.
    void refresh();

    // The row of that command was chosen. One that is not offered changes
    // nothing: the search stays open.
    Q_INVOKABLE void pick(const QString& id);

signals:
    void openChanged();
    void typedChanged();
    void rowsChanged();

private:
    std::function<QString(const QString&)> whyNot_;
    std::function<void(const QString&)>    ask_;
    bool         open_ = false;
    QString      typed_;
    QVariantList rows_;
};

// As the pages name it: Palette, the window's one (FrameObject.hpp).
struct PaletteForPages {
    Q_GADGET
    QML_FOREIGN(window::Palette)
    QML_NAMED_ELEMENT(Palette)
    QML_SINGLETON

public:
    static constexpr const char* kName = "window.palette";
    static Palette* create(QQmlEngine* engine, QJSEngine*) { return frameObject<Palette>(engine, kName); }
};

}  // namespace window
