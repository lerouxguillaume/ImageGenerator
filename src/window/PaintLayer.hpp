#pragma once
// The painted area over the image of Create, and the hand that paints it: it
// lies exactly on the image as it is drawn, draws the mask of the image the
// runs start from, and makes strokes of the mouse's moves (the left button
// paints, or erases when the brush does; the right one erases). The mask is
// edit::Session's, reached through ImageTools; nothing of it is held here but
// its picture.
#include <QColor>
#include <QImage>
#include <QPointF>
#include <QPointer>
#include <QQuickItem>
#include <QtQml/qqmlregistration.h>

namespace window {

class ImageTools;

class PaintLayer : public QQuickItem {
    Q_OBJECT
    QML_ELEMENT

    Q_PROPERTY(window::ImageTools* tools READ tools WRITE setTools NOTIFY toolsChanged REQUIRED)
    // The mouse paints here. False: it passes through.
    Q_PROPERTY(bool painting READ painting WRITE setPainting NOTIFY paintingChanged)
    // The colour of the painted area.
    Q_PROPERTY(QColor color READ color WRITE setColor NOTIFY colorChanged)
    // The brush under the mouse: where, its radius as drawn, and whether it is
    // on the image.
    Q_PROPERTY(QPointF brush READ brush NOTIFY brushChanged)
    Q_PROPERTY(qreal brushRadius READ brushRadius NOTIFY brushChanged)
    Q_PROPERTY(bool brushThere READ brushThere NOTIFY brushChanged)
    // A button is held down on it. The first stroke on a result changes what
    // the row above the image offers: the image must not move under the mouse.
    Q_PROPERTY(bool stroking READ stroking NOTIFY strokingChanged)

public:
    explicit PaintLayer(QQuickItem* parent = nullptr);

    ImageTools* tools() const { return tools_; }
    void        setTools(ImageTools* tools);
    bool        painting() const { return painting_; }
    void        setPainting(bool painting);
    QColor      color() const { return color_; }
    void        setColor(const QColor& color);
    QPointF     brush() const { return brush_; }
    qreal       brushRadius() const;
    bool        brushThere() const { return painting_ && there_; }
    bool        stroking() const { return held_ != Qt::NoButton; }

    // The press being given out closes a menu or a card that was open: it
    // paints nothing, wherever it falls.
    Q_INVOKABLE void passPress();

signals:
    void toolsChanged();
    void paintingChanged();
    void colorChanged();
    void brushChanged();
    void strokingChanged();

protected:
    void mousePressEvent(QMouseEvent* event) override;
    void mouseMoveEvent(QMouseEvent* event) override;
    void mouseReleaseEvent(QMouseEvent* event) override;
    void mouseUngrabEvent() override;
    void hoverEnterEvent(QHoverEvent* event) override;
    void hoverMoveEvent(QHoverEvent* event) override;
    void hoverLeaveEvent(QHoverEvent* event) override;
    void geometryChange(const QRectF& now, const QRectF& before) override;
    QSGNode* updatePaintNode(QSGNode* old, UpdatePaintNodeData* data) override;

private:
    // The mask changed: its picture is made again.
    void readMask();
    void strokeTo(QPointF at);
    void end();
    void moveBrush(QPointF at, bool there);

    QPointer<ImageTools> tools_;
    bool                 painting_ = false;
    QColor               color_;
    QImage               picture_;          // null when nothing is painted
    bool                 onSource_ = false; // the image it lies on is the source
    bool                 fresh_    = false; // the texture is not of this picture yet
    QPointF              brush_;
    bool                 there_    = false;
    bool                 passed_   = false;   // this press (passPress)
    Qt::MouseButton      held_     = Qt::NoButton;   // the stroke's
    QPointF              last_;
};

}  // namespace window
