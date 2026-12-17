#pragma once
// The graphics card's memory, for the top bar's meter: how full the card is,
// the level that gives the bar its colour, and the tip with the figures. A
// thin adapter over gpu::GpuMemoryMonitor (the reading, on its own thread)
// and gpu::GpuMemory (the rules). The monitor tells of a reading that
// changed, handed over to the window's thread as a queued call: no timer
// asks it.
#include "FrameObject.hpp"
#include "../gpu/GpuMemoryMonitor.hpp"

#include <QObject>
#include <QString>
#include <QtQml/qqmlregistration.h>

#include <atomic>

namespace window {

class GpuMeter : public QObject {
    Q_OBJECT
    // The share of the card in use, 0 to 1; 0 when no card is detected.
    Q_PROPERTY(double used READ used NOTIFY changed)
    Q_PROPERTY(Level level READ level NOTIFY changed)
    Q_PROPERTY(QString tip READ tip NOTIFY changed)

public:
    // gpu::Level, for the pages. Unknown: no card is detected.
    enum Level { Unknown, Normal, Tight, Full };
    Q_ENUM(Level)

    explicit GpuMeter(QObject* parent = nullptr);

    double  used() const { return used_; }
    Level   level() const { return level_; }
    QString tip() const { return tip_; }
    // The card's whole memory in MiB; 0: none is detected.
    long long cardMb() const { return monitor_.latest().totalMb; }
    gpu::GpuMemory reading() const { return monitor_.latest(); }

signals:
    void changed();

private:
    // On the window's thread: reads the monitor's last reading, and says so
    // when what the meter shows is no longer the same.
    void sync();

    double            used_  = 0.0;
    Level             level_ = Unknown;
    QString           tip_;
    std::atomic<bool> syncAsked_{false};
    // Last: its thread calls into this object, and is gone first.
    gpu::GpuMemoryMonitor monitor_;
};

// The meter as the pages name it: GpuMeter, the window's one
// (FrameObject.hpp).
struct GpuMeterForPages {
    Q_GADGET
    QML_FOREIGN(window::GpuMeter)
    QML_NAMED_ELEMENT(GpuMeter)
    QML_SINGLETON

public:
    static constexpr const char* kName = "window.gpuMeter";
    static GpuMeter* create(QQmlEngine* engine, QJSEngine*) { return frameObject<GpuMeter>(engine, kName); }
};

}  // namespace window
