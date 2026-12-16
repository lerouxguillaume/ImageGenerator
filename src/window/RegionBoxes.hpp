#pragma once
// The boxes of the Regions tool, for the pages. A thin adapter over
// region::Boxes, which has the rules: the page gives it the mouse's places as
// shares of the image, and draws what it says.
#include "../region/RegionBoxes.hpp"

#include <QList>
#include <QObject>
#include <QRectF>
#include <QString>
#include <QStringList>
#include <QtQml/qqmlregistration.h>

namespace window {

class RegionBoxes : public QObject {
    Q_OBJECT
    QML_ELEMENT
    QML_UNCREATABLE("made by the window")

    Q_PROPERTY(int count READ count NOTIFY changed)
    // Each box, as shares of the image, and its text.
    Q_PROPERTY(QList<QRectF> rects READ rects NOTIFY changed)
    Q_PROPERTY(QStringList texts READ texts NOTIFY changed)
    // The one being worked on, -1 for none; its text, as typed.
    Q_PROPERTY(int selected READ selected NOTIFY changed)
    Q_PROPERTY(QString text READ text WRITE setText NOTIFY changed)
    Q_PROPERTY(bool full READ full NOTIFY changed)
    Q_PROPERTY(QStringList layouts READ layouts CONSTANT)
    // "Regions: 2"; and what they make of the time, "" for nothing.
    // Why no run can be asked for; "" when one can.
    Q_PROPERTY(QString whyNotRun READ whyNotRun NOTIFY changed)
    Q_PROPERTY(QString chipText READ chipText NOTIFY changed)
    Q_PROPERTY(QString costText READ costText NOTIFY changed)

public:
    explicit RegionBoxes(QObject* parent = nullptr) : QObject(parent) {}

    // The mouse on the image: places and reaches as shares of it.
    Q_INVOKABLE void press(qreal x, qreal y, qreal nearX, qreal nearY);
    Q_INVOKABLE void dragTo(qreal x, qreal y);
    Q_INVOKABLE void release();
    // The pointer there, a Qt::CursorShape.
    Q_INVOKABLE int  cursorAt(qreal x, qreal y, qreal nearX, qreal nearY) const;
    Q_INVOKABLE QString layoutNameAt(int index) const;

    // As the commands are asked; false: refused, and nothing changed.
    bool setLayout(const QString& name);
    bool select(const QString& number);   // "1" for the first
    void removeSelected();
    void clear();
    void put(const std::vector<region::Region>& boxes);
    void setText(const QString& text);
    // Whether the runs have the negative prompt's own pass (the cost).
    void setGuided(bool guided);

    const region::Boxes& boxes() const { return boxes_; }
    QString whyNotRun() const { return QString::fromStdString(boxes_.whyNotRun()); }

    int           count() const { return static_cast<int>(boxes_.all().size()); }
    QList<QRectF> rects() const;
    QStringList   texts() const;
    int           selected() const { return boxes_.selected(); }
    QString       text() const;
    bool          full() const { return boxes_.full(); }
    QStringList   layouts() const;
    QString       chipText() const { return QStringLiteral("Regions: %1").arg(count()); }
    QString       costText() const { return QString::fromStdString(boxes_.costNote(guided_)); }

signals:
    void changed();
    // A new box was drawn: its text is to be written.
    void drawn();

private:
    region::Boxes boxes_;
    bool          guided_ = true;
};

}  // namespace window
