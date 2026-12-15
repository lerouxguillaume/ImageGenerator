#include "PaintLayer.hpp"

#include "ImageTools.hpp"

#include <QCursor>
#include <QHoverEvent>
#include <QMouseEvent>
#include <QQuickWindow>
#include <QSGImageNode>
#include <QSGTexture>

#include <cstddef>

namespace window {

PaintLayer::PaintLayer(QQuickItem* parent) : QQuickItem(parent) { setFlag(ItemHasContents); }

void PaintLayer::setTools(ImageTools* tools) {
    if (tools == tools_) return;
    if (tools_) tools_->disconnect(this);
    tools_ = tools;
    if (tools_) {
        connect(tools_, &ImageTools::maskChanged, this, &PaintLayer::readMask);
        // The brush's size.
        connect(tools_, &ImageTools::changed, this, &PaintLayer::brushChanged);
    }
    emit toolsChanged();
    readMask();
}

void PaintLayer::setPainting(bool painting) {
    if (painting == painting_) return;
    painting_ = painting;
    if (!painting) end();
    setAcceptedMouseButtons(painting ? Qt::LeftButton | Qt::RightButton : Qt::NoButton);
    setAcceptHoverEvents(painting);
    if (painting) setCursor(Qt::CrossCursor);
    else unsetCursor();
    emit paintingChanged();
    emit brushChanged();
}

void PaintLayer::setColor(const QColor& color) {
    if (color == color_) return;
    color_ = color;
    emit colorChanged();
    readMask();
}

qreal PaintLayer::brushRadius() const {
    if (!tools_ || !tools_->edit().mask().hasCanvas()) return 0;
    const auto& mask = tools_->edit().mask();
    return static_cast<qreal>(tools_->edit().brushRadius()) * width() / mask.width();
}

void PaintLayer::readMask() {
    picture_ = QImage();
    fresh_   = true;
    if (tools_ && !tools_->edit().mask().empty()) {
        const inpaint::MaskCanvas& mask = tools_->edit().mask();
        picture_ = QImage(mask.width(), mask.height(), QImage::Format_ARGB32_Premultiplied);
        const QRgb  painted = qPremultiply(color_.rgba());
        std::size_t i       = 0;
        for (int y = 0; y < mask.height(); ++y) {
            auto* line = reinterpret_cast<QRgb*>(picture_.scanLine(y));
            for (int x = 0; x < mask.width(); ++x, ++i) line[x] = mask.grey()[i] ? painted : 0;
        }
    }
    update();
}

// On the render thread, the window's thread being held meanwhile.
QSGNode* PaintLayer::updatePaintNode(QSGNode* old, UpdatePaintNodeData*) {
    auto* node = static_cast<QSGImageNode*>(old);
    if (picture_.isNull() || width() <= 0 || height() <= 0) {
        delete node;
        fresh_ = !picture_.isNull();
        return nullptr;
    }
    if (!node) {
        node = window()->createImageNode();
        node->setOwnsTexture(true);
        node->setFiltering(QSGTexture::Linear);
        fresh_ = true;
    }
    if (fresh_) {
        node->setTexture(window()->createTextureFromImage(picture_, QQuickWindow::TextureHasAlphaChannel));
        fresh_ = false;
    }
    node->setRect(boundingRect());
    return node;
}

void PaintLayer::geometryChange(const QRectF& now, const QRectF& before) {
    QQuickItem::geometryChange(now, before);
    emit brushChanged();
    update();
}

void PaintLayer::moveBrush(QPointF at, bool there) {
    brush_ = at;
    there_ = there;
    emit brushChanged();
}

void PaintLayer::strokeTo(QPointF at) {
    if (!tools_ || width() <= 0 || height() <= 0) return;
    const auto onMask = [this](QPointF p) {
        const inpaint::MaskCanvas& mask = tools_->edit().mask();
        return QPointF(p.x() / width() * mask.width(), p.y() / height() * mask.height());
    };
    tools_->stroke(onMask(last_), onMask(at), held_ == Qt::RightButton);
    last_ = at;
}

void PaintLayer::end() {
    if (held_ == Qt::NoButton) return;
    held_ = Qt::NoButton;
    setKeepMouseGrab(false);
}

void PaintLayer::passPress() {
    passed_ = true;
    // Until that press is given out: it may fall on another item.
    QMetaObject::invokeMethod(this, [this] { passed_ = false; }, Qt::QueuedConnection);
}

void PaintLayer::mousePressEvent(QMouseEvent* event) {
    if (passed_) return;
    // One button at a time makes a stroke: another one pressed meanwhile is
    // nothing.
    if (!tools_ || held_ != Qt::NoButton) return;
    // A text that had the keyboard leaves it: Ctrl+Z is the stroke's now.
    forceActiveFocus(Qt::MouseFocusReason);
    setKeepMouseGrab(true);
    held_ = event->button();
    last_ = event->position();
    tools_->beginStroke();
    strokeTo(last_);
    moveBrush(event->position(), true);
}

void PaintLayer::mouseMoveEvent(QMouseEvent* event) {
    if (held_ == Qt::NoButton) return;
    strokeTo(event->position());
    moveBrush(event->position(), contains(event->position()));
}

void PaintLayer::mouseReleaseEvent(QMouseEvent* event) {
    if (event->button() == held_) end();
}

void PaintLayer::mouseUngrabEvent() { end(); }

void PaintLayer::hoverEnterEvent(QHoverEvent* event) { moveBrush(event->position(), true); }
void PaintLayer::hoverMoveEvent(QHoverEvent* event) { moveBrush(event->position(), true); }
void PaintLayer::hoverLeaveEvent(QHoverEvent*) { moveBrush(brush_, false); }

}  // namespace window
