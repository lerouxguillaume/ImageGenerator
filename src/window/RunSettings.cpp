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

bool RunSettings::setSharpens(bool sharpens) {
    if (!choices_.setSharpens(sharpens)) return false;
    emit changed();
    return true;
}

bool RunSettings::setImages(const QString& count) {
    // What is not a number is 0, which is refused.
    if (!choices_.setImages(count.toInt())) return false;
    emit changed();
    return true;
}

void RunSettings::setSheet(bool sheet) {
    choices_.setSheet(sheet);
    emit changed();
}

void RunSettings::lockSeed(std::optional<std::int64_t> seed) {
    choices_.lockSeed(seed);
    emit changed();
}

void RunSettings::setSeed(const QString& typed) {
    choices_.setSeed(typed.toStdString());
    emit changed();
}

void RunSettings::setSource(std::optional<imagesize::Size> source, const outpaint::Sides& extend) {
    choices_.setSource(source, extend);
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
    return QStringLiteral("%1 steps, guidance %2%3%4")
        .arg(choices_.steps())
        .arg(QString::fromStdString(slider::Value::textOf(guidance())),
             seedLocked() ? QStringLiteral(", seed locked") : QString(),
             sharpens() ? QStringLiteral(", sharpened") : QString());
}

}  // namespace window
