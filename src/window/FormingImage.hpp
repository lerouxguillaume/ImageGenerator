#pragma once
// A small picture drawn as large as its place takes it, whole and smoothed:
// the image a run is heading for, a frame per step (preview::Frame, an eighth
// of the image's size), or the guide's preview. It places the picture as an Image with
// PreserveAspectFit does, so the finished image takes over where it was.
#include <QImage>
#include <QQuickItem>
#include <QtQml/qqmlregistration.h>

namespace window {

class FormingImage : public QQuickItem {
    Q_OBJECT
    QML_ELEMENT

    Q_PROPERTY(QImage frame READ frame WRITE setFrame NOTIFY frameChanged)

public:
    explicit FormingImage(QQuickItem* parent = nullptr);

    QImage frame() const { return frame_; }
    void   setFrame(const QImage& frame);

signals:
    void frameChanged();

protected:
    QSGNode* updatePaintNode(QSGNode* old, UpdatePaintNodeData* data) override;

private:
    QImage frame_;
    bool   fresh_ = false;   // the texture is not of this frame yet
};

}  // namespace window
