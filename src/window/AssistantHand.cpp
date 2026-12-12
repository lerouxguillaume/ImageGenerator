#include "AssistantHand.hpp"

#include "../managers/Logger.hpp"

#include <QTimer>

namespace window {

void AssistantHand::press(const QString& name) {
    if (!control_.isEmpty()) {
        Logger::warn("Assistant: " + name.toStdString() + " not pressed, " + control_.toStdString()
                     + " is being pressed");
        return;
    }
    Logger::info("Assistant: presses " + name.toStdString());
    control_ = name;
    emit controlChanged();
    QTimer::singleShot(kPressMs, this, [this, name] {
        taken_ = false;
        emit fire(name);
        if (!taken_)
            Logger::warn("Assistant: nothing answered the press of " + name.toStdString()
                         + " (no such control on screen, or it is not offered now)");
        control_.clear();
        emit controlChanged();
    });
}

void AssistantHand::took(const QString& name) {
    if (name == control_) taken_ = true;
}

}  // namespace window
