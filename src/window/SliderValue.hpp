#pragma once
// A slider's value, for the pages: a thin adapter over slider::Value, which
// has the rules (a drag goes to a step, a typed value may not, what is not a
// number changes nothing). A Slider of the pages makes one for itself.
#include "../slider/SliderValue.hpp"

#include <QObject>
#include <QString>
#include <QtQml/qqmlregistration.h>

namespace window {

class SliderValue : public QObject {
    Q_OBJECT
    QML_ELEMENT

    Q_PROPERTY(double min READ min WRITE setMin NOTIFY changed)
    Q_PROPERTY(double max READ max WRITE setMax NOTIFY changed)
    Q_PROPERTY(double step READ step WRITE setStep NOTIFY changed)
    // How far under min a typed value may go.
    Q_PROPERTY(double below READ below WRITE setBelow NOTIFY changed)
    // Only whole numbers.
    Q_PROPERTY(bool whole READ whole WRITE setWhole NOTIFY changed)
    Q_PROPERTY(double value READ value WRITE setValue NOTIFY changed)
    // The value as the field shows it, and where the handle is (0 to 1).
    Q_PROPERTY(QString text READ text NOTIFY changed)
    Q_PROPERTY(double position READ position NOTIFY changed)

public:
    using QObject::QObject;

    double  min() const { return value_.range().min; }
    double  max() const { return value_.range().max; }
    double  step() const { return value_.range().step; }
    double  below() const { return value_.range().below; }
    bool    whole() const { return value_.range().whole; }
    double  value() const { return value_.value(); }
    QString text() const { return QString::fromStdString(value_.text()); }
    double  position() const { return value_.position(); }

    void setMin(double min);
    void setMax(double max);
    void setStep(double step);
    void setWhole(bool whole);
    void setBelow(double below);
    void setValue(double value);

    // The handle dragged to a place of the track, 0 to 1.
    Q_INVOKABLE void drag(double position);
    // What the field gives. False when it is not a number: the field puts
    // `text` back.
    Q_INVOKABLE bool type(const QString& typed);

signals:
    void changed();

private:
    void setRange(slider::Range range);

    // The range as it was asked for, each end as it came: a page sets min,
    // max and step one after the other, and the value is taken into a range
    // only once it is whole (see setRange).
    slider::Range asked_;
    double        askedValue_ = 0.0;
    slider::Value value_{slider::Range{}, 0.0};
};

}  // namespace window
