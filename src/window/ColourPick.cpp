#include "ColourPick.hpp"

#include "../inpaint/InpaintMask.hpp"

#include <QVariantMap>

namespace window {

QString ColourPick::hex() const { return QString::fromStdString(inpaint::hexOfColour(pick_.rgb())); }

QVariantList ColourPick::ready() const {
    QVariantList list;
    for (const colour::Ready& one : colour::kReady)
        list.append(QVariantMap{
            {QStringLiteral("name"), QString::fromUtf8(one.name.data(), static_cast<qsizetype>(one.name.size()))},
            {QStringLiteral("hex"), QString::fromStdString(inpaint::hexOfColour(one.rgb))},
            {QStringLiteral("shown"), QColor::fromRgb(one.rgb)}});
    return list;
}

void ColourPick::setHex(const QString& hex) {
    const auto rgb = inpaint::colourFromHex(hex.trimmed().toStdString());
    if (rgb && pick_.set(*rgb)) emit changed();
}

void ColourPick::dragSquare(double strength, double light) {
    if (pick_.dragSquare(strength, light)) emit changed();
}

void ColourPick::dragHue(double hue) {
    if (pick_.dragHue(hue)) emit changed();
}

}  // namespace window
