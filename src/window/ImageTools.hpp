#pragma once
// The tools beside the image of Create, for the pages: the one in hand, and
// the image to redraw with how much of it may change. A thin adapter over
// create::Toolbox and edit::Session, which have the rules. What the row above
// the image says of them is here too.
#include "../create/Tools.hpp"
#include "../edit/EditSession.hpp"
#include "../notice/NoticeList.hpp"

#include <QObject>
#include <QString>
#include <QUrl>
#include <QtQml/qqmlregistration.h>

#include <functional>
#include <string>

namespace window {

class Session;
class ShownImage;

class ImageTools : public QObject {
    Q_OBJECT
    QML_ELEMENT
    QML_UNCREATABLE("made by the window")

    // The tool in hand, by its name ("select").
    Q_PROPERTY(QString tool READ tool NOTIFY changed)
    // The runs start from an image: the image, its name, and whether it is
    // the one shown.
    Q_PROPERTY(bool redraws READ redraws NOTIFY changed)
    Q_PROPERTY(QUrl source READ source NOTIFY changed)
    Q_PROPERTY(QString sourceName READ sourceName NOTIFY changed)
    Q_PROPERTY(bool sourceShown READ sourceShown NOTIFY changed)
    // How much of it may change.
    Q_PROPERTY(double change READ change WRITE setChange NOTIFY changed)
    Q_PROPERTY(double changeMin READ changeMin CONSTANT)
    Q_PROPERTY(double changeMax READ changeMax CONSTANT)
    Q_PROPERTY(double changeStep READ changeStep CONSTANT)

public:
    using Raise = std::function<void(notice::Kind, const std::string& title, const std::string& text)>;

    ImageTools(Session& session, ShownImage& shown, Raise raise, QObject* parent = nullptr);

    const edit::Session& edit() const { return edit_; }

    void take(create::Tool tool);
    // The image shown becomes the one to redraw.
    void redraw();
    void stop();
    // A file was deleted: no redraw from it.
    void deleted(const std::string& file);
    // Another model is selected: one that cannot start from an image ends the
    // redraw, which a notice says.
    void readModel();

    // Why the image shown cannot be redrawn; "" when it can.
    QString whyNotRedraw() const;

    QString tool() const;
    bool    redraws() const { return edit_.active(); }
    QUrl    source() const;
    QString sourceName() const;
    bool    sourceShown() const;
    double  change() const;
    void    setChange(double change);
    double  changeMin() const { return edit::kStrengthRange.min; }
    double  changeMax() const { return edit::kStrengthRange.max; }
    double  changeStep() const { return edit::kStrengthRange.step; }

signals:
    void changed();

private:
    Session&        session_;
    ShownImage&     shown_;
    Raise           raise_;
    create::Toolbox tools_;
    edit::Session   edit_;
};

}  // namespace window
