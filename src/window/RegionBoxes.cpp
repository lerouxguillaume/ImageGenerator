#include "RegionBoxes.hpp"

#include "../managers/Logger.hpp"

namespace window {

using Hold = region::Boxes::Hold;

void RegionBoxes::press(qreal x, qreal y, qreal nearX, qreal nearY) {
    boxes_.press(static_cast<float>(x), static_cast<float>(y), static_cast<float>(nearX), static_cast<float>(nearY));
    emit changed();
}

void RegionBoxes::dragTo(qreal x, qreal y) {
    if (boxes_.dragTo(static_cast<float>(x), static_cast<float>(y))) emit changed();
}

void RegionBoxes::release() {
    if (boxes_.release()) emit drawn();
}

int RegionBoxes::cursorAt(qreal x, qreal y, qreal nearX, qreal nearY) const {
    switch (boxes_.holdAt(static_cast<float>(x), static_cast<float>(y), static_cast<float>(nearX),
                          static_cast<float>(nearY))) {
        case Hold::Inside:      return Qt::SizeAllCursor;
        case Hold::Left:
        case Hold::Right:       return Qt::SizeHorCursor;
        case Hold::Top:
        case Hold::Bottom:      return Qt::SizeVerCursor;
        case Hold::TopLeft:
        case Hold::BottomRight: return Qt::SizeFDiagCursor;
        case Hold::TopRight:
        case Hold::BottomLeft:  return Qt::SizeBDiagCursor;
        case Hold::Nothing:     break;
    }
    return boxes_.full() ? Qt::ArrowCursor : Qt::CrossCursor;
}

QString RegionBoxes::layoutNameAt(int index) const {
    return index >= 0 && static_cast<std::size_t>(index) < region::kLayouts.size()
               ? QString::fromLatin1(region::layoutId(region::kLayouts[static_cast<std::size_t>(index)]))
               : QString();
}

bool RegionBoxes::setLayout(const QString& name) {
    const std::optional<region::Layout> layout = region::layoutFromId(name.toStdString());
    if (!layout) return false;
    boxes_.setLayout(*layout);
    Logger::info(std::string("Regions: the layout ") + region::layoutLabel(*layout));
    emit changed();
    return true;
}

bool RegionBoxes::select(const QString& number) {
    if (!boxes_.select(number.toInt() - 1)) return false;
    emit changed();
    return true;
}

void RegionBoxes::removeSelected() {
    if (boxes_.remove(boxes_.selected())) emit changed();
}

void RegionBoxes::clear() {
    boxes_.clear();
    emit changed();
}

void RegionBoxes::put(const std::vector<region::Region>& boxes) {
    boxes_.put(boxes);
    emit changed();
}

void RegionBoxes::setText(const QString& text) {
    if (text == this->text() || !boxes_.setText(boxes_.selected(), text.toStdString())) return;
    emit changed();
}

void RegionBoxes::setGuided(bool guided) {
    if (guided == guided_) return;
    guided_ = guided;
    emit changed();
}

QList<QRectF> RegionBoxes::rects() const {
    QList<QRectF> out;
    for (const region::Region& box : boxes_.all())
        out.push_back(QRectF(QPointF(static_cast<qreal>(box.x0), static_cast<qreal>(box.y0)),
                             QPointF(static_cast<qreal>(box.x1), static_cast<qreal>(box.y1))));
    return out;
}

QStringList RegionBoxes::texts() const {
    QStringList out;
    for (const region::Region& box : boxes_.all()) out.push_back(QString::fromStdString(box.text));
    return out;
}

QString RegionBoxes::text() const {
    return selected() >= 0 ? QString::fromStdString(boxes_.all()[static_cast<std::size_t>(selected())].text)
                           : QString();
}

QStringList RegionBoxes::layouts() const {
    QStringList out;
    for (const region::Layout layout : region::kLayouts) out.push_back(QString::fromLatin1(region::layoutLabel(layout)));
    return out;
}

}  // namespace window
