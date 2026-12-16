#include "RunSettings.hpp"

#include "Session.hpp"

#include <cstddef>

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

void RunSettings::open(const create::Opened& image) {
    choices_.open(image);
    emit changed();
}

bool RunSettings::dropGiven(const QString& id) {
    if (!choices_.dropGiven(id.toStdString())) return false;
    emit changed();
    return true;
}

QString RunSettings::givenIdAt(int index) const {
    const auto items = choices_.given().items();
    return index >= 0 && static_cast<std::size_t>(index) < items.size()
               ? QString::fromStdString(items[static_cast<std::size_t>(index)].id)
               : QString();
}

QStringList RunSettings::given() const {
    QStringList out;
    for (const create::Given::Item& item : choices_.given().items()) out.push_back(QString::fromStdString(item.text));
    return out;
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
