#include "Shell.hpp"

#include "../managers/Logger.hpp"

#include <QMetaEnum>

#include <string>

namespace window {

void Shell::show(Screen screen) {
    if (screen == screen_) return;
    screen_ = screen;
    Logger::info(std::string("Window: screen ") + QMetaEnum::fromType<Screen>().valueToKey(screen));
    emit screenChanged();
}

void Shell::setAssistantOpen(bool open) {
    if (open == assistantOpen_) return;
    assistantOpen_ = open;
    Logger::info(std::string("Window: assistant panel ") + (open ? "opened" : "hidden"));
    emit assistantOpenChanged();
}

}  // namespace window
