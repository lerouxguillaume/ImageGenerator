#include "FormingImage.hpp"

#include <QQuickWindow>
#include <QSGImageNode>
#include <QSGTexture>

namespace window {

FormingImage::FormingImage(QQuickItem* parent) : QQuickItem(parent) { setFlag(ItemHasContents); }

void FormingImage::setFrame(const QImage& frame) {
    if (frame.cacheKey() == frame_.cacheKey()) return;
    frame_ = frame;
    fresh_ = true;
    emit frameChanged();
    update();
}

// On the render thread, the window's thread being held meanwhile.
QSGNode* FormingImage::updatePaintNode(QSGNode* old, UpdatePaintNodeData*) {
    auto* node = static_cast<QSGImageNode*>(old);
    if (frame_.isNull() || width() <= 0 || height() <= 0) {
        delete node;
        fresh_ = !frame_.isNull();
        return nullptr;
    }
    if (!node) {
        node = window()->createImageNode();
        node->setOwnsTexture(true);
        node->setFiltering(QSGTexture::Linear);
        // Thin lines drawn smaller (a guide's) break into dots without.
        node->setMipmapFiltering(QSGTexture::Linear);
        fresh_ = true;
    }
    if (fresh_) {
        node->setTexture(window()->createTextureFromImage(frame_, QQuickWindow::TextureHasMipmaps));
        fresh_ = false;
    }
    const QSizeF size = QSizeF(frame_.size()).scaled(this->size(), Qt::KeepAspectRatio);
    node->setRect(QRectF(QPointF((width() - size.width()) / 2, (height() - size.height()) / 2), size));
    return node;
}

}  // namespace window
