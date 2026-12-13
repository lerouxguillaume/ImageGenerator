#include "AssistantHand.hpp"

#include "../managers/Logger.hpp"

#include <QTimer>

#include <utility>

namespace window {

bool AssistantHand::press(const QString& name, Then then) {
    if (!control_.isEmpty()) {
        Logger::warn("Assistant: " + name.toStdString() + " not pressed, " + control_.toStdString()
                     + " is being used");
        return false;
    }
    Logger::info("Assistant: presses " + name.toStdString());
    control_ = name;
    then_    = std::move(then);
    emit controlChanged();
    QTimer::singleShot(kPressMs, this, [this, name] {
        taken_ = false;
        emit fire(name);
        if (!taken_)
            Logger::warn("Assistant: nothing answered the press of " + name.toStdString()
                         + " (no such control on screen, or it is not offered now)");
        release(taken_);
    });
    return true;
}

bool AssistantHand::type(const QString& name, const QString& text, Then then) {
    if (!control_.isEmpty()) {
        Logger::warn("Assistant: nothing typed into " + name.toStdString() + ", " + control_.toStdString()
                     + " is being used");
        return false;
    }
    Logger::info("Assistant: types into " + name.toStdString() + ": " + text.toStdString());
    control_    = name;
    then_       = std::move(then);
    typing_     = text;
    typedChars_ = 0;
    emit controlChanged();
    // The field emptied first: the answer to it says whether there is one.
    taken_ = false;
    emit typed(name, QString());
    if (!taken_) {
        Logger::warn("Assistant: nothing answered the typing into " + name.toStdString()
                     + " (no such field on screen)");
        release(false);
        return true;
    }
    typeNext();
    return true;
}

void AssistantHand::typeNext() {
    if (typedChars_ >= typing_.size()) {
        release(true);
        return;
    }
    QTimer::singleShot(kTypeMs, this, [this] {
        ++typedChars_;
        emit typed(control_, typing_.left(typedChars_));
        typeNext();
    });
}

void AssistantHand::release(bool answered) {
    const Then then = std::move(then_);
    then_ = {};
    control_.clear();
    typing_.clear();
    typedChars_ = 0;
    emit controlChanged();
    if (then) then(answered);
}

void AssistantHand::took(const QString& name) {
    if (name == control_) taken_ = true;
}

}  // namespace window
