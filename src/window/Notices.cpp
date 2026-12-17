#include "Notices.hpp"

#include <QDateTime>
#include <QVariantMap>

#include <algorithm>
#include <chrono>

namespace window {

Notices::Notices(QObject* parent) : QObject(parent) {
    timer_.setSingleShot(true);
    connect(&timer_, &QTimer::timeout, this, &Notices::leaveWhenDue);
}

int Notices::post(notice::Kind kind, const std::string& title, const std::string& text, const notice::Action& action) {
    const int id = list_.post(kind, title, text, notice::List::Clock::now(), notice::List::Wall::now(), action);
    armTimer();
    emit changed();
    emit keptChanged();
    return id;
}

QVariantList Notices::kept() const {
    QVariantList out;
    const auto& kept = list_.kept();
    for (auto k = kept.rbegin(); k != kept.rend(); ++k) {
        const QString time = QDateTime::fromSecsSinceEpoch(notice::List::Wall::to_time_t(k->at)).toString("HH:mm");
        out.push_back(QVariantMap{{"id", k->id},
                                  {"error", k->kind == notice::Kind::Error},
                                  {"title", QString::fromStdString(k->title)},
                                  {"note", k->text.empty() ? time : QString::fromStdString(k->text) + " · " + time},
                                  {"command", QString::fromStdString(k->action.command)},
                                  {"action", QString::fromStdString(k->action.text)}});
    }
    return out;
}

void Notices::markSeen() {
    if (list_.markSeen()) emit keptChanged();
}

QVariantList Notices::shown() const {
    QVariantList out;
    for (const notice::Notice& n : list_.shown())
        out.push_back(QVariantMap{{"id", n.id},
                                  {"error", n.kind == notice::Kind::Error},
                                  {"title", QString::fromStdString(n.title)},
                                  {"text", QString::fromStdString(n.text)},
                                  {"command", QString::fromStdString(n.action.command)},
                                  {"action", QString::fromStdString(n.action.text)}});
    return out;
}

void Notices::close(int id) {
    if (!list_.close(id)) return;
    armTimer();
    emit changed();
}

void Notices::hold(bool held) {
    list_.hold(held, notice::List::Clock::now());
    armTimer();
}

void Notices::leaveWhenDue() {
    const bool left = list_.expire(notice::List::Clock::now());
    armTimer();
    if (left) emit changed();
}

void Notices::armTimer() {
    const auto next = list_.nextExpiry();
    if (!next) {
        timer_.stop();
        return;
    }
    const auto wait = std::chrono::duration_cast<std::chrono::milliseconds>(*next - notice::List::Clock::now());
    // A little after its time: a timer that rings a millisecond early would
    // find nothing to remove and have to be set again.
    timer_.start(static_cast<int>(std::max<std::chrono::milliseconds::rep>(wait.count(), 0)) + 20);
}

}  // namespace window
