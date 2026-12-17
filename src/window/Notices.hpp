#pragma once
// The frame's notices, for the pages: a thin adapter over notice::List, which
// has the rules (an error stays, something done leaves, no card twice, what
// was said is kept in a record). The only things added here are the timer
// that makes the done ones leave and the time of day of a kept one.
#include "FrameObject.hpp"
#include "../notice/NoticeList.hpp"

#include <QObject>
#include <QString>
#include <QTimer>
#include <QVariantList>
#include <QtQml/qqmlregistration.h>

#include <string>

namespace window {

class Notices : public QObject {
    Q_OBJECT
    // Oldest first; each a map: id, error (bool), title, text, and what it
    // offers: command, action (the word on its button), both "" for nothing.
    Q_PROPERTY(QVariantList shown READ shown NOTIFY changed)
    // The record, for the Activity panel, latest first; each a map: id, error
    // (bool), title, note (its text, then the time of day it was said), and
    // what it offers: command, action, as in `shown`.
    Q_PROPERTY(QVariantList kept READ kept NOTIFY keptChanged)

public:
    explicit Notices(QObject* parent = nullptr);

    // From the window's thread. Who raises a notice has logged what happened:
    // nothing is logged here.
    // Returns the notice's id.
    int post(notice::Kind kind, const std::string& title, const std::string& text, const notice::Action& action = {});

    QVariantList shown() const;
    QVariantList kept() const;
    // The errors of the record nobody has looked at, and the look itself.
    int  unseenErrors() const { return list_.unseenErrors(); }
    void markSeen();

    // The card of that id leaves (the command notice.close).
    void close(int id);

    // The mouse is over the notices: none leaves until it has gone
    // (notice::List::hold). Not an action of the user: the stack tells it.
    Q_INVOKABLE void hold(bool held);

signals:
    void changed();
    // The record or what is seen of it: not said by a card that leaves.
    void keptChanged();

private:
    void leaveWhenDue();
    void armTimer();

    notice::List list_;
    QTimer       timer_;
};

// The notices as the pages name them: Notices, the window's ones
// (FrameObject.hpp).
struct NoticesForPages {
    Q_GADGET
    QML_FOREIGN(window::Notices)
    QML_NAMED_ELEMENT(Notices)
    QML_SINGLETON

public:
    static constexpr const char* kName = "window.notices";
    static Notices* create(QQmlEngine* engine, QJSEngine*) { return frameObject<Notices>(engine, kName); }
};

}  // namespace window
