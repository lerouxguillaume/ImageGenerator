#pragma once
// The assistant's hand: how something that is not the mouse presses a control
// of the window, in sight. No pointer is drawn: the control named is shown
// pressed, lit and tagged "Assistant" for a moment, then fires, and what
// fires is the control's own click (roadmap_ui.md, "The assistant"). Until
// the command layer exists (step 3) the control fires itself; then the
// command will run the action and name the control to light.
#include <QObject>
#include <QString>

namespace window {

class AssistantHand : public QObject {
    Q_OBJECT
    // The name of the control being pressed, "" when none.
    Q_PROPERTY(QString control READ control NOTIFY controlChanged)

public:
    using QObject::QObject;

    // How long a control is shown pressed before it fires.
    static constexpr int kPressMs = 700;

    // Presses the control of that name ("create.generate"). One press at a
    // time: a second one asked meanwhile is refused and logged.
    void press(const QString& name);

    QString control() const { return control_; }

    // A control answers a fire() that is its own, before it acts: a press
    // that nothing answers (no such control on screen, or one not offered)
    // is logged.
    Q_INVOKABLE void took(const QString& name);

signals:
    void controlChanged();
    // The moment the pressed control acts.
    void fire(const QString& name);

private:
    QString control_;
    bool    taken_ = false;
};

}  // namespace window
