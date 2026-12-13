#pragma once
// The frame's notices, for the pages: a thin adapter over notice::List, which
// has the rules (an error stays, something done leaves, no card twice). The
// only thing added here is the timer that makes the done ones leave.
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
    // Oldest first; each a map: id, error (bool), title, text.
    Q_PROPERTY(QVariantList shown READ shown NOTIFY changed)

public:
    explicit Notices(QObject* parent = nullptr);

    // From the window's thread. Who raises a notice has logged what happened:
    // nothing is logged here.
    void post(notice::Kind kind, const std::string& title, const std::string& text);

    QVariantList shown() const;

    Q_INVOKABLE void close(int id);

signals:
    void changed();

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
