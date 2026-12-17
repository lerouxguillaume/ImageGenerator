#include "Commands.hpp"

#include "../managers/Logger.hpp"

#include <utility>

namespace window {
namespace {

std::string said(const command::Spec& spec, command::Origin origin) {
    return "Command: " + std::string(spec.id) + " (" + std::string(command::nameOf(origin)) + ")";
}

}  // namespace

Commands::Commands(Frame frame, QObject* parent) : QObject(parent), frame_(std::move(frame)) {}

void Commands::give(std::string_view id, Does does) {
    if (!command::find(id)) {
        Logger::error("Command: " + std::string(id) + " is not in the table, nothing kept for it");
        return;
    }
    does_.insert_or_assign(std::string(id), std::move(does));
    refresh();
}

bool Commands::complete() const {
    bool complete = true;
    for (const command::Spec& spec : command::all()) {
        if (spec.takes == command::Takes::Typed) continue;
        const auto does = does_.find(spec.id);
        if (does != does_.end() && does->second.run) continue;
        Logger::error("Command: " + std::string(spec.id) + " has nothing behind it");
        complete = false;
    }
    return complete;
}

QString Commands::whyNot(std::string_view id) const {
    const auto does = does_.find(id);
    return does != does_.end() && does->second.whyNot ? does->second.whyNot() : QString();
}

void Commands::refresh() {
    QVariantMap why;
    for (const auto& [id, does] : does_) {
        if (!does.whyNot) continue;
        if (const QString text = does.whyNot(); !text.isEmpty()) why.insert(QString::fromStdString(id), text);
    }
    if (why == why_) return;
    why_ = std::move(why);
    emit changed();
}

void Commands::run(const QString& id, const QString& value) { ask(id, value, command::Origin::User); }

void Commands::key(const QString& id) {
    if (frame_.searching && frame_.searching() && id != QLatin1String("frame.search")) {
        Logger::info("Command: the keys of " + id.toStdString() + " left unanswered, the search is open");
        return;
    }
    ask(id, QString(), command::Origin::Shortcut);
}

QString Commands::keysOf(const QString& id) const {
    const command::Spec* spec = command::find(id.toStdString());
    return spec ? QString::fromStdString(command::shortcutLabel(spec->shortcut)) : QString();
}

QVariantList Commands::shortcuts() const {
    QVariantList out;
    for (const command::Spec& spec : command::all()) {
        if (spec.shortcut.empty()) continue;
        const QString keys = QString::fromUtf8(spec.shortcut.data(), static_cast<qsizetype>(spec.shortcut.size()));
        QStringList   all{keys};
        // The key of the number pad too, which Qt names apart.
        if (keys.endsWith(QLatin1String("Return"))) all.push_back(keys.chopped(6) + QLatin1String("Enter"));
        out.push_back(QVariantMap{{"id", QString::fromUtf8(spec.id.data(), static_cast<qsizetype>(spec.id.size()))},
                                  {"keys", all},
                                  {"everywhere", spec.everywhere},
                                  {"inText", spec.inText},
                                  // Shell's, which has no Any (WindowMain.cpp checks it).
                                  {"screen", static_cast<int>(spec.screen) - 1}});
    }
    return out;
}

bool Commands::ask(const QString& id, const QString& value, command::Origin origin) {
    const command::Spec* spec = command::find(id.toStdString());
    if (!spec) {
        Logger::error("Command: none is named " + id.toStdString() + " (asked by the "
                      + std::string(command::nameOf(origin)) + ")");
        return false;
    }
    const bool screenShown = spec->screen == command::Screen::Any || frame_.shows(spec->screen);
    // A value is there when one was given, an empty text too (it empties a field).
    const command::Plan plan =
        command::planOf(*spec, origin, whyNot(spec->id).toStdString(), screenShown, !value.isNull());
    if (!plan.runs()) {
        Logger::info(said(*spec, origin) + " refused: " + plan.refused);
        over(*spec, false);
        return false;
    }
    Logger::info(said(*spec, origin)
                 + (spec->takes == command::Takes::Value ? ": " + value.toStdString() : std::string()));
    if (plan.showScreen) frame_.show(spec->screen);
    if (plan.type) {
        // The typing is the command: the field gives its text as it fills.
        if (frame_.type(id, value, [this, spec](bool answered) { over(*spec, answered); })) return true;
    } else if (plan.light) {
        if (frame_.press(id, [this, spec, value, origin](bool) { act(*spec, value, origin); })) return true;
    } else {
        act(*spec, value, origin);
        return true;
    }
    // The hand was on another control, and has said so.
    over(*spec, false);
    return false;
}

void Commands::act(const command::Spec& spec, const QString& value, command::Origin origin) {
    const auto does = does_.find(spec.id);
    if (does == does_.end() || !does->second.run) {
        Logger::error(said(spec, origin) + " has nothing behind it");
        over(spec, false);
        return;
    }
    // Asked again: a press takes its time, and the command may no longer be
    // offered at its end.
    if (const QString why = whyNot(spec.id); !why.isEmpty()) {
        Logger::info(said(spec, origin) + " refused: " + why.toStdString());
        over(spec, false);
        return;
    }
    const Ran ran = does->second.run(value);
    if (ran != Ran::Started) over(spec, ran == Ran::Done);
}

void Commands::jobEnded(std::string_view id, bool done) {
    const command::Spec* spec = command::find(id);
    if (!spec) return;
    Logger::info("Command: the job of " + std::string(id) + (done ? " is done" : " ended without its result"));
    over(*spec, done);
}

void Commands::over(const command::Spec& spec, bool done) {
    emit ended(QString::fromUtf8(spec.id.data(), static_cast<qsizetype>(spec.id.size())), done);
}

void Commands::pressByName(const QString& name) {
    if (command::find(name.toStdString())) ask(name, QString(), command::Origin::Assistant);
    else frame_.press(name, {});
}

void Commands::typeByName(const QString& name, const QString& text) {
    // Never a null text: an empty one empties the field.
    const QString value = text.isNull() ? QStringLiteral("") : text;
    if (command::find(name.toStdString())) ask(name, value, command::Origin::Assistant);
    else frame_.type(name, value, {});
}

}  // namespace window
