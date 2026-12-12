#include "AssistantHand.hpp"

#include "../managers/Logger.hpp"

#include <QTimer>

namespace window {

void AssistantHand::press(const QString& name) {
    if (!control_.isEmpty()) {
        Logger::warn("Assistant: " + name.toStdString() + " not pressed, " + control_.toStdString()
                     + " is being used");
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
        release();
    });
}

void AssistantHand::type(const QString& name, const QString& text) {
    if (!control_.isEmpty()) {
        Logger::warn("Assistant: nothing typed into " + name.toStdString() + ", " + control_.toStdString()
                     + " is being used");
        return;
    }
    Logger::info("Assistant: types into " + name.toStdString() + ": " + text.toStdString());
    control_    = name;
    typing_     = text;
    typedChars_ = 0;
    emit controlChanged();
    // The field emptied first: the answer to it says whether there is one.
    taken_ = false;
    emit typed(name, QString());
    if (!taken_) {
        Logger::warn("Assistant: nothing answered the typing into " + name.toStdString()
                     + " (no such field on screen)");
        release();
        return;
    }
    typeNext();
}

void AssistantHand::typeNext() {
    if (typedChars_ >= typing_.size()) {
        release();
        return;
    }
    QTimer::singleShot(kTypeMs, this, [this] {
        ++typedChars_;
        emit typed(control_, typing_.left(typedChars_));
        typeNext();
    });
}

void AssistantHand::release() {
    control_.clear();
    typing_.clear();
    typedChars_ = 0;
    emit controlChanged();
}

void AssistantHand::took(const QString& name) {
    if (name == control_) taken_ = true;
}

}  // namespace window
