#pragma once
// The tools beside the image of Create, for the pages: the one in hand, and
// the image to redraw with how much of it may change, and the area painted on
// it (PaintLayer draws it). A thin adapter over create::Toolbox and
// edit::Session, which have the rules. What the row above
// the image says of them is here too.
#include "../create/Tools.hpp"
#include "../notice/NoticeList.hpp"

#include <QColor>
#include <QList>
#include <QObject>
#include <QPointF>
#include <QRectF>
#include <QString>
#include <QStringList>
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

    // What Generate is called with it ("Redraw").
    Q_PROPERTY(QString runName READ runName NOTIFY changed)
    // Why it cannot be pressed for the tool in hand; "" when it can.
    Q_PROPERTY(QString whyNotRun READ whyNotRun NOTIFY changed)
    // The tool in hand, by its name ("paint"); "": none.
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

    // Paint is in hand; and it paints on the image shown.
    Q_PROPERTY(bool paint READ paint NOTIFY changed)
    Q_PROPERTY(bool paints READ paints NOTIFY changed)
    Q_PROPERTY(bool erases READ erases NOTIFY changed)
    Q_PROPERTY(double brushSize READ brushSize WRITE setBrushSize NOTIFY changed)
    Q_PROPERTY(double brushMin READ brushMin CONSTANT)
    Q_PROPERTY(double brushMax READ brushMax CONSTANT)
    Q_PROPERTY(double brushStep READ brushStep CONSTANT)
    // Extend is in hand; which sides are on, in the order of `sides`, and what
    // each adds.
    Q_PROPERTY(bool extend READ extend NOTIFY changed)
    Q_PROPERTY(QStringList sides READ sides CONSTANT)
    Q_PROPERTY(QList<bool> sidesOn READ sidesOn NOTIFY changed)
    Q_PROPERTY(double extendAmount READ extendAmount WRITE setExtendAmount NOTIFY changed)
    Q_PROPERTY(double extendMin READ extendMin CONSTANT)
    Q_PROPERTY(double extendMax READ extendMax CONSTANT)
    Q_PROPERTY(double extendStep READ extendStep CONSTANT)
    // The size before and after ("1024 × 1024 → 1280 × 1024"), and that the
    // model takes no more; "" when it does.
    Q_PROPERTY(QString extendText READ extendText NOTIFY changed)
    Q_PROPERTY(QString extendLimit READ extendLimit NOTIFY changed)
    // The extended image, the source being 0, 0, 1 x 1 (that itself when
    // nothing is added), and the source's width over its height.
    Q_PROPERTY(QRectF extended READ extended NOTIFY changed)
    Q_PROPERTY(double sourceShape READ sourceShape NOTIFY changed)
    // Guide is in hand (window::Guide has the rest).
    Q_PROPERTY(bool guide READ guide NOTIFY changed)
    // Regions is in hand (window::RegionBoxes has the rest).
    Q_PROPERTY(bool regions READ regions NOTIFY changed)
    // What the painted area starts from: the choices, the one chosen, the
    // colour of a plain one (six hex digits), and that noise would show.
    Q_PROPERTY(QStringList fills READ fills CONSTANT)
    Q_PROPERTY(int fill READ fill NOTIFY changed)
    Q_PROPERTY(bool fillIsColour READ fillIsColour NOTIFY changed)
    Q_PROPERTY(QString fillColour READ fillColour NOTIFY changed)
    Q_PROPERTY(QColor fillShown READ fillShown NOTIFY changed)
    // The colour Recolour gives the area, written and shown.
    Q_PROPERTY(QString recolour READ recolour NOTIFY changed)
    Q_PROPERTY(QColor recolourShown READ recolourShown NOTIFY changed)
    Q_PROPERTY(bool noiseStays READ noiseStays NOTIFY changed)
    // The soft edge in pixels, as a run has it; the app chooses it.
    Q_PROPERTY(int softEdge READ softEdge NOTIFY changed)
    Q_PROPERTY(bool softAuto READ softAuto NOTIFY changed)
    Q_PROPERTY(int softMost READ softMost CONSTANT)

public:
    using Raise = std::function<void(notice::Kind, const std::string& title, const std::string& text)>;

    ImageTools(Session& session, ShownImage& shown, Raise raise, QObject* parent = nullptr);

    const edit::Session& edit() const { return tools_.edit(); }

    void putDown();
    void takePaint();
    void takeExtend();
    void takeGuide();
    void takeRegions();
    // A run was asked, or an image picked: it is what is looked at.
    void lookAtImage();
    // The image shown becomes the one to redraw.
    void redraw();
    void stop();
    // A file was deleted: no redraw from it.
    void deleted(const std::string& file);
    // Another model is selected: one that cannot start from an image ends the
    // redraw, one of a single size the extension, which a notice says.
    void readModel();

    // A stroke of the brush, from one point to another of the mask; begun by
    // beginStroke(), which can make the image shown the source; false: there
    // is no stroke. `erase`: whatever the brush does.
    bool beginStroke(bool erase);
    void stroke(QPointF from, QPointF to, bool erase);
    void undoStroke();
    void clearPaint();
    void setErases(bool erases);
    void setBrushSize(double size);
    // One press of the brush's keys: -1 or 1.
    void stepBrush(int way);
    // As create.fill, create.fillcolour and create.softedge are asked. False:
    // not one, and nothing changed.
    bool setFill(const QString& name);
    Q_INVOKABLE bool setFillColour(const QString& hex);
    Q_INVOKABLE bool setRecolour(const QString& hex);
    bool setSoftEdge(const QString& asked);
    // A side on or off, as create.extendside is asked ("left"). False: not one.
    bool toggleSide(const QString& name);
    Q_INVOKABLE QString sideNameAt(int index) const;
    void setExtendAmount(double amount);
    Q_INVOKABLE QString fillNameAt(int index) const;

    // Why the image shown cannot be redrawn, why Paint or Extend cannot be
    // taken, why a run cannot be asked for with the tool in hand; "" when it can.
    QString whyNotRedraw() const;
    QString whyNotPaint() const;
    QString whyNotExtend() const;
    QString whyNotRun() const;

    QString runName() const { return QString::fromStdString(tools_.runName()); }
    bool    paint() const { return tools_.tool() == create::Tool::Paint; }
    bool    paints() const;
    bool    erases() const { return edit().erases(); }
    double  brushSize() const { return edit().brushSize(); }
    double  brushMin() const { return edit::kBrushRange.min; }
    double  brushMax() const { return edit::kBrushRange.max; }
    double  brushStep() const { return edit::kBrushRange.step; }
    bool    extend() const { return tools_.tool() == create::Tool::Extend; }
    bool    guide() const { return tools_.tool() == create::Tool::Guide; }
    bool    regions() const { return tools_.tool() == create::Tool::Regions; }
    QStringList sides() const;
    QList<bool> sidesOn() const;
    double  extendAmount() const { return edit().extendAmount(); }
    double  extendMin() const { return edit::kExtendRange.min; }
    double  extendMax() const { return edit::kExtendRange.max; }
    double  extendStep() const { return edit::kExtendRange.step; }
    QString extendText() const;
    QString extendLimit() const;
    QRectF  extended() const;
    double  sourceShape() const;
    QStringList fills() const;
    int     fill() const;
    bool    fillIsColour() const { return edit().fill() == MaskFill::Colour; }
    QString fillColour() const;
    QColor  fillShown() const { return QColor::fromRgb(edit().fillColour()); }
    QString recolour() const;
    QColor  recolourShown() const { return QColor::fromRgb(edit().recolour()); }
    bool    noiseStays() const { return edit().noiseStays(); }
    int     softEdge() const;
    bool    softAuto() const { return edit().softEdge() < 0; }
    int     softMost() const { return inpaint::kMaxFeather; }

    QString tool() const;
    bool    redraws() const { return edit().active(); }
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
    void maskChanged();

private:
    // All of it changed, the mask too.
    void tell();
    // The canvas of the source with its sides, for the model selected.
    outpaint::Plan plan() const;

    Session&        session_;
    ShownImage&     shown_;
    Raise           raise_;
    create::Toolbox tools_;
};

}  // namespace window
