#include "RunSettings.hpp"

#include "Session.hpp"

namespace window {

RunSettings::RunSettings(Session& session, QObject* parent) : QObject(parent), session_(session) { readModel(); }

void RunSettings::readModel() {
    choices_.setModel(session_.models.current(), session_.settings.get());
    emit changed();
}

bool RunSettings::setSize(const QString& name) {
    if (!choices_.setSize(name.toStdString())) return false;
    emit changed();
    return true;
}

void RunSettings::setSteps(double steps) {
    choices_.setSteps(steps);
    emit changed();
}

void RunSettings::setGuidance(double guidance) {
    choices_.setGuidance(guidance);
    emit changed();
}

void RunSettings::setTuneOpen(bool open) {
    if (open == tuneOpen_) return;
    tuneOpen_ = open;
    emit changed();
}

QStringList RunSettings::sizes() const {
    const models::Entry* model = session_.models.current();
    QStringList out;
    for (const imagesize::NamedSize& named : imagesize::named(model ? model->type : ModelType::SD15))
        out.push_back(QString::fromUtf8(named.name));
    return out;
}

QString RunSettings::sizeText() const {
    const imagesize::Size size = choices_.size();
    return QStringLiteral("%1 × %2").arg(size.w).arg(size.h);
}

QString RunSettings::tuneText() const {
    return QStringLiteral("%1 steps, guidance %2")
        .arg(choices_.steps())
        .arg(QString::fromStdString(slider::Value::textOf(guidance())));
}

}  // namespace window
