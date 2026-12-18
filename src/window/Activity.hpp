#pragma once
// The Activity button of the top bar and its panel, for the pages: the jobs
// that run now (with the image engine while it starts), the count on the button (the running jobs and the errors
// nobody has looked at, red when there is such an error), and whether the
// panel is open. The record of what was said is the notices' own
// (notice::List); opening the panel is the look that marks it seen. A thin
// adapter: it reads the job queue and the notices, and decides nothing else.
// The panel is opened and closed by a command (frame.activity,
// activity.close).
#include "FrameObject.hpp"

#include <QObject>
#include <QVariantList>
#include <QtQml/qqmlregistration.h>

namespace window {

class EngineWatch;
class JobQueue;
class Notices;

class Activity : public QObject {
    Q_OBJECT
    // The jobs running now; each a map: title, note (what it is doing).
    Q_PROPERTY(QVariantList running READ running NOTIFY runningChanged)
    // The requests behind them, the next first; each a map: id, title, note.
    Q_PROPERTY(QVariantList waiting READ waiting NOTIFY runningChanged)
    Q_PROPERTY(int count READ count NOTIFY countChanged)
    Q_PROPERTY(bool alert READ alert NOTIFY countChanged)
    Q_PROPERTY(bool open READ open NOTIFY openChanged)

public:
    Activity(Notices& notices, JobQueue& jobs, EngineWatch& engine, QObject* parent = nullptr);

    QVariantList running() const { return running_; }
    QVariantList waiting() const { return waiting_; }
    int  count() const { return count_; }
    bool alert() const { return alert_; }
    bool open() const { return open_; }
    void setOpen(bool open);
    // A job of the frame that is not a request of the line (the Python
    // packages of Settings, an import): its title and what it is doing, shown
    // after the job that runs, and the command that cancels it ("" for none);
    // an empty title when it is over.
    void setTask(const QString& title, const QString& note, const QString& cancel = {});

signals:
    void runningChanged();
    void countChanged();
    void openChanged();

private:
    // After a change of the job or of the record: what the pages read is
    // computed again, and said when it is no longer the same.
    void refresh();

    Notices&     notices_;
    JobQueue&    jobs_;
    EngineWatch& engine_;
    QVariantList running_;
    QVariantList waiting_;
    QString      taskTitle_;
    QString      taskNote_;
    QString      taskCancel_;   // the command that cancels it; "" for none
    int          count_ = 0;
    bool         alert_ = false;
    bool         open_  = false;
};

// As the pages name it: Activity, the window's one (FrameObject.hpp).
struct ActivityForPages {
    Q_GADGET
    QML_FOREIGN(window::Activity)
    QML_NAMED_ELEMENT(Activity)
    QML_SINGLETON

public:
    static constexpr const char* kName = "window.activity";
    static Activity* create(QQmlEngine* engine, QJSEngine*) { return frameObject<Activity>(engine, kName); }
};

}  // namespace window
