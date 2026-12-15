#pragma once
// The model of Create, for the pages: the list, the one selected, its change.
// A thin adapter over models::Selection (the Session's), through which every
// change goes. The model chosen by hand is written in the settings, so that
// the next start comes back on it.
#include "../notice/NoticeList.hpp"

#include <QObject>
#include <QString>
#include <QStringList>
#include <QtQml/qqmlregistration.h>

#include <functional>
#include <string>

namespace window {

class Session;

class ModelChoice : public QObject {
    Q_OBJECT
    QML_ELEMENT
    QML_UNCREATABLE("made by the window")

    // The models of the list, newest first: their names, and their families.
    Q_PROPERTY(QStringList names READ names NOTIFY changed)
    Q_PROPERTY(QStringList families READ families NOTIFY changed)
    // The one selected: its row (-1 without one), its name, its family.
    Q_PROPERTY(int current READ current NOTIFY changed)
    Q_PROPERTY(QString name READ name NOTIFY changed)
    Q_PROPERTY(QString family READ family NOTIFY changed)

public:
    using Raise = std::function<void(notice::Kind, const std::string& title, const std::string& text)>;

    ModelChoice(Session& session, Raise raise, QObject* parent = nullptr);

    // The id of a row, which create.model takes; "" past the end.
    Q_INVOKABLE QString idAt(int row) const;

    // False: no model of that id in the list. The one already selected is
    // true, and changes nothing.
    bool select(const QString& id);

    // The list's file changed (an import, a model removed): read again, the
    // selected model kept while it is there.
    void readAgain();

    QStringList names() const;
    QStringList families() const;
    int         current() const;
    QString     name() const;
    QString     family() const;

signals:
    void changed();

private:
    Session& session_;
    Raise    raise_;
};

}  // namespace window
