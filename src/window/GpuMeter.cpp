#include "GpuMeter.hpp"

#include <QMetaObject>

namespace window {
namespace {

GpuMeter::Level levelFor(gpu::Level level) {
    switch (level) {
        case gpu::Level::Normal:  return GpuMeter::Normal;
        case gpu::Level::Tight:   return GpuMeter::Tight;
        case gpu::Level::Full:    return GpuMeter::Full;
        case gpu::Level::Unknown: break;
    }
    return GpuMeter::Unknown;
}

}  // namespace

GpuMeter::GpuMeter(QObject* parent)
    : QObject(parent),
      // Called on the monitor's thread, about once a second while the card's
      // figures move: one queued call at a time brings the window's thread
      // to read.
      monitor_([this] {
          if (!syncAsked_.exchange(true)) QMetaObject::invokeMethod(this, &GpuMeter::sync, Qt::QueuedConnection);
      }) {
    sync();
}

void GpuMeter::sync() {
    syncAsked_ = false;
    const gpu::GpuMemory reading = monitor_.latest();
    const double  used  = static_cast<double>(gpu::usedFraction(reading));
    const Level   level = levelFor(gpu::levelOf(reading));
    const QString tip   = QString::fromStdString(gpu::meterTip(reading));
    if (used == used_ && level == level_ && tip == tip_) return;
    used_  = used;
    level_ = level;
    tip_   = tip;
    emit changed();
}

}  // namespace window
