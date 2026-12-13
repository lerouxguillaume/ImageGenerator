#pragma once
// The frame's own state, for the pages: which screen is shown, and whether
// the assistant's panel is open (the assistant is no screen: its panel lies
// beside whichever is shown). The icon bar reads it and asks it; a command
// that goes to a screen will ask it too (roadmap_ui.md, step 3). The window
// starts on Create with the assistant closed; nothing is remembered from the
// time before.
#include "FrameObject.hpp"

#include <QObject>
#include <QtQml/qqmlregistration.h>

namespace window {

class Shell : public QObject {
    Q_OBJECT
    Q_PROPERTY(Screen screen READ screen WRITE show NOTIFY screenChanged)
    Q_PROPERTY(bool assistantOpen READ assistantOpen WRITE setAssistantOpen NOTIFY assistantOpenChanged)

public:
    enum Screen { Create, Train, Library, Models, Settings };
    Q_ENUM(Screen)

    using QObject::QObject;

    Screen screen() const { return screen_; }
    void   show(Screen screen);
    bool   assistantOpen() const { return assistantOpen_; }
    void   setAssistantOpen(bool open);

signals:
    void screenChanged();
    void assistantOpenChanged();

private:
    Screen screen_        = Create;
    bool   assistantOpen_ = false;
};

// As the pages name it: Shell, the window's one (FrameObject.hpp).
struct ShellForPages {
    Q_GADGET
    QML_FOREIGN(window::Shell)
    QML_NAMED_ELEMENT(Shell)
    QML_SINGLETON

public:
    static constexpr const char* kName = "window.shell";
    static Shell* create(QQmlEngine* engine, QJSEngine*) { return frameObject<Shell>(engine, kName); }
};

}  // namespace window
