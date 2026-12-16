#pragma once
// The colour picker's handles, for the pages: a thin adapter over
// colour::Pick, which has the rules. A ColourPicker of the pages makes one for
// itself; the colour it gives goes to who holds it, and comes back by `hex`.
#include "../colour/ColourPick.hpp"

#include <QColor>
#include <QObject>
#include <QString>
#include <QVariantList>
#include <QtQml/qqmlregistration.h>

namespace window {

class ColourPick : public QObject {
    Q_OBJECT
    QML_ELEMENT

    // Six hex digits; what is not a colour changes nothing.
    Q_PROPERTY(QString hex READ hex WRITE setHex NOTIFY changed)
    Q_PROPERTY(QColor shown READ shown NOTIFY changed)
    Q_PROPERTY(QColor pure READ pure NOTIFY changed)
    // Where the handles are, 0 to 1 (light: from the foot).
    Q_PROPERTY(double hue READ hue NOTIFY changed)
    Q_PROPERTY(double strength READ strength NOTIFY changed)
    Q_PROPERTY(double light READ light NOTIFY changed)
    // The ready colours: {name, hex, shown}.
    Q_PROPERTY(QVariantList ready READ ready CONSTANT)

public:
    using QObject::QObject;

    QString      hex() const;
    QColor       shown() const { return QColor::fromRgb(pick_.rgb()); }
    QColor       pure() const { return QColor::fromRgb(pick_.pure()); }
    double       hue() const { return pick_.hue(); }
    double       strength() const { return pick_.strength(); }
    double       light() const { return pick_.light(); }
    QVariantList ready() const;

    void setHex(const QString& hex);

    Q_INVOKABLE void dragSquare(double strength, double light);
    Q_INVOKABLE void dragHue(double hue);
    // The bar's colour at a place of it, 0 to 1.
    Q_INVOKABLE QColor hueAt(double place) const {
        return QColor::fromRgb(colour::Pick::rgbOf(place, 1.0, 1.0));
    }

signals:
    void changed();

private:
    colour::Pick pick_;
};

}  // namespace window
