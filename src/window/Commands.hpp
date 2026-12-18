#pragma once
// The one door to the window's actions (docs/ui.md, "Patterns"): a button, the
// assistant and the harness all ask here, by the id of a command of the table
// (command/CommandTable.hpp), and a page can run an action no other way. The
// table says what a command is and command::planOf what a run is made of;
// this object keeps what each command does, given by the window as it makes
// its objects (WindowMain.cpp), so that it knows none of them. A run is one
// line of the log, with who asked.
#include "FrameObject.hpp"
#include "../command/CommandTable.hpp"

#include <QObject>
#include <QString>
#include <QVariantList>
#include <QVariantMap>
#include <QtQml/qqmlregistration.h>

#include <functional>
#include <map>
#include <string>
#include <string_view>

namespace window {

class Commands : public QObject {
    Q_OBJECT
    // The commands not offered now, each with why: id -> text. One that is
    // not in it is offered.
    Q_PROPERTY(QVariantMap why READ why NOTIFY changed)
    // The shortcuts of the table, for the page that makes the keys; each a
    // map: id, keys (a list: Qt's names of the sequences that run it),
    // everywhere (they act on any screen and while a text is written too),
    // inText (on their screen, while a text is written too) and screen (the
    // one they act on otherwise, as Shell numbers them).
    Q_PROPERTY(QVariantList shortcuts READ shortcuts CONSTANT)

public:
    // How the action of a command went.
    enum class Ran {
        Done,
        Started,   // a job: its end is told later (ended)
        Failed,    // nothing was done; who failed has said why (a notice)
    };

    // What a command does. `whyNot`: why it is not offered now, "" when it
    // is; none: always offered. A command whose text is typed (Takes::Typed)
    // is given none: the typing into its field is the action.
    struct Does {
        std::function<Ran(const QString& value)> run;
        std::function<QString()>                 whyNot;
    };

    // What the door needs of the frame, as functions: the hand's press and
    // its typing (AssistantHand's), and the screen shown.
    using Then = std::function<void(bool answered)>;
    struct Frame {
        std::function<bool(const QString& name, Then then)>                      press;
        std::function<bool(const QString& name, const QString& text, Then then)> type;
        std::function<bool(command::Screen)>                                     shows;
        std::function<void(command::Screen)>                                     show;
        // The search is open: the keys of the other commands are not for
        // what lies under it.
        std::function<bool()>                                                    searching;
    };

    explicit Commands(Frame frame, QObject* parent = nullptr);

    void give(std::string_view id, Does does);

    // Says in the log each command of the table that was given nothing: a
    // button of it would do nothing. False when there is one.
    bool complete() const;

    // The user's own press of a control.
    Q_INVOKABLE void run(const QString& id, const QString& value = QString());

    // The keys of a command were pressed.
    Q_INVOKABLE void key(const QString& id);

    // A command's shortcut as its button shows it ("Ctrl K"), "" without one.
    Q_INVOKABLE QString keysOf(const QString& id) const;

    // Why a command is not offered now, "" when it is.
    QString whyNot(std::string_view id) const;

    // A run asked by `origin`. False: refused, and the log says why.
    bool ask(const QString& id, const QString& value, command::Origin origin);

    // The harness's press and typing (--debug-press, --debug-type): a
    // command is asked as the assistant would; a control that has none (a
    // sample of the components' page) is used by the hand alone.
    void pressByName(const QString& name);
    void typeByName(const QString& name, const QString& text);

    // The job a command started is over.
    void jobEnded(std::string_view id, bool done);

    // What a command is offered on has changed: `why` is read again.
    void refresh();

    QVariantMap  why() const { return why_; }
    QVariantList shortcuts() const;

signals:
    void changed();
    // A command is over: done, or not (refused, failed, a job that failed or
    // was cancelled).
    void ended(const QString& id, bool done);

private:
    void    act(const command::Spec& spec, const QString& value, command::Origin origin);
    void    over(const command::Spec& spec, bool done);

    Frame                                    frame_;
    std::map<std::string, Does, std::less<>> does_;
    QVariantMap                              why_;
};

// As the pages name it: Commands, the window's one (FrameObject.hpp).
struct CommandsForPages {
    Q_GADGET
    QML_FOREIGN(window::Commands)
    QML_NAMED_ELEMENT(Commands)
    QML_SINGLETON

public:
    static constexpr const char* kName = "window.commands";
    static Commands* create(QQmlEngine* engine, QJSEngine*) { return frameObject<Commands>(engine, kName); }
};

}  // namespace window
