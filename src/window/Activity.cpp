#include "Activity.hpp"

#include "EngineWatch.hpp"
#include "JobQueue.hpp"
#include "Notices.hpp"

#include <QVariantMap>

namespace window {

Activity::Activity(Notices& notices, JobQueue& jobs, EngineWatch& engine, QObject* parent)
    : QObject(parent), notices_(notices), jobs_(jobs), engine_(engine) {
    connect(&engine_, &EngineWatch::changed, this, &Activity::refresh);
    connect(&notices_, &Notices::keptChanged, this, &Activity::refresh);
    connect(&jobs_, &JobQueue::changed, this, &Activity::refresh);
    refresh();
}

void Activity::setOpen(bool open) {
    if (open == open_) return;
    open_ = open;
    emit openChanged();
    refresh();
}

void Activity::setTask(const QString& title, const QString& note, const QString& cancel) {
    if (title == taskTitle_ && note == taskNote_ && cancel == taskCancel_) return;
    taskTitle_  = title;
    taskNote_   = title.isEmpty() ? QString() : note;
    taskCancel_ = title.isEmpty() ? QString() : cancel;
    refresh();
}

void Activity::refresh() {
    // An error that comes while the panel is open is seen there. markSeen()
    // says so through keptChanged, which comes back here with nothing left
    // to mark.
    if (open_) notices_.markSeen();

    QVariantList running;
    if (jobs_.busy()) running.push_back(QVariantMap{{"title", jobs_.title()}, {"note", jobs_.stage()}});
    if (!engine_.title().isEmpty())
        running.push_back(QVariantMap{{"title", engine_.title()}, {"note", engine_.note()}, {"command", QString()}});
    if (!taskTitle_.isEmpty())
        running.push_back(QVariantMap{{"title", taskTitle_}, {"note", taskNote_}, {"command", taskCancel_}});
    QVariantList waiting;
    for (const jobs::Waiting& request : jobs_.line().entries())
        waiting.push_back(QVariantMap{{"id", request.id},
                                      {"title", QString::fromStdString(request.title)},
                                      {"note", QString::fromStdString(request.note)}});
    if (running != running_ || waiting != waiting_) {
        running_ = running;
        waiting_ = waiting;
        emit runningChanged();
    }

    const int  unseen = notices_.unseenErrors();
    const int  count  = static_cast<int>(running_.size() + waiting_.size()) + unseen;
    const bool alert  = unseen > 0;
    if (count != count_ || alert != alert_) {
        count_ = count;
        alert_ = alert;
        emit countChanged();
    }
}

}  // namespace window
