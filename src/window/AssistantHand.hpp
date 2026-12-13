#pragma once
// The assistant's hand: how something that is not the mouse or the keyboard
// uses a control of the window, in sight. No pointer is drawn: a button named
// is shown pressed, lit and tagged "Assistant" for a moment; a field named is
// tagged while its text fills, a character at a time (roadmap_ui.md, "The
// assistant"). The hand shows and acts on nothing: what a press runs is its
// command, by the window's Commands once the press is over (`then`). A
// control that has no command (a sample of the components' page, the row of
// an open menu) fires its own click at that moment.
#include "FrameObject.hpp"

#include <QObject>
#include <QString>
#include <QtQml/qqmlregistration.h>

#include <functional>

namespace window {

class AssistantHand : public QObject {
    Q_OBJECT
    // The name of the control being pressed or typed into, "" when none.
    Q_PROPERTY(QString control READ control NOTIFY controlChanged)

public:
    using QObject::QObject;

    // How long a control is shown pressed before it fires.
    static constexpr int kPressMs = 700;

    // Between two characters typed into a field.
    static constexpr int kTypeMs = 25;

    // Called once the press or the typing is over. `answered`: a control of
    // that name was on screen and offered.
    using Then = std::function<void(bool answered)>;

    // Presses the control of that name ("create.generate"). One thing at a
    // time: a press or a typing asked meanwhile is refused and logged, the
    // answer is false and `then` is never called.
    bool press(const QString& name, Then then = {});

    // Types `text` into the field of that name ("create.prompt"), in place of
    // what it holds. Under the same rule.
    bool type(const QString& name, const QString& text, Then then = {});

    QString control() const { return control_; }

    // A control answers a fire() or a typed() that is its own, before it
    // acts: a press or a typing that nothing answers (no such control on
    // screen, or one not offered) is logged.
    Q_INVOKABLE void took(const QString& name);

signals:
    void controlChanged();
    // The end of a press: the control of that name answers (took), and
    // clicks when it has no command.
    void fire(const QString& name);
    // What the field of that name holds now, as the typing goes.
    void typed(const QString& name, const QString& text);

private:
    void typeNext();
    // The hand is free again, then `then` is told: what it runs may use the
    // hand at once.
    void release(bool answered);

    QString control_;
    bool    taken_ = false;
    Then    then_;
    QString typing_;         // the text being typed
    int     typedChars_ = 0; // how much of it the field holds
};

// The hand as the pages name it: Hand, the window's one (FrameObject.hpp).
struct HandForPages {
    Q_GADGET
    QML_FOREIGN(window::AssistantHand)
    QML_NAMED_ELEMENT(Hand)
    QML_SINGLETON

public:
    static constexpr const char* kName = "window.hand";
    static AssistantHand* create(QQmlEngine* engine, QJSEngine*) { return frameObject<AssistantHand>(engine, kName); }
};

}  // namespace window
