#include "LoraChoice.hpp"

#include "Session.hpp"
#include "../family/ModelFamily.hpp"
#include "../managers/Logger.hpp"

#include <algorithm>
#include <optional>
#include <string>

namespace window {
namespace {

std::optional<std::size_t> rowOf(const std::vector<std::size_t>& rows, int row) {
    if (row < 0 || static_cast<std::size_t>(row) >= rows.size()) return std::nullopt;
    return rows[static_cast<std::size_t>(row)];
}

}  // namespace

LoraChoice::LoraChoice(Session& session, QObject* parent) : QObject(parent), session_(session) { readModel(); }

void LoraChoice::readModel() {
    const models::Entry* model = session_.models.current();
    picks_.setFamily(model ? lora_catalog::familyOf(model->type) : lora_catalog::Family::Unknown);
    sort();
}

void LoraChoice::refill(const lora_catalog::Catalog& catalog) {
    picks_.refill(catalog);
    sort();
}

void LoraChoice::sort() {
    used_.clear();
    offered_.clear();
    const models::Entry* model = session_.models.current();
    if (!model || model->capabilities.loraCompatible)
        for (std::size_t i = 0; i < picks_.size(); ++i)
            if (picks_.shown(i)) (picks_.ticked(i) ? used_ : offered_).push_back(i);
    emit listChanged();
    emit strengthsChanged();
}

QString LoraChoice::usedFile(int row) const {
    const auto at = rowOf(used_, row);
    return at ? QString::fromStdString(picks_.file(*at)) : QString();
}

QString LoraChoice::offeredFile(int row) const {
    const auto at = rowOf(offered_, row);
    return at ? QString::fromStdString(picks_.file(*at)) : QString();
}

QStringList LoraChoice::words(int row) const {
    QStringList out;
    if (const auto at = rowOf(used_, row))
        for (const lora_catalog::Word& word : picks_.words(*at).words) out.push_back(QString::fromStdString(word.text));
    return out;
}

QString LoraChoice::wordsNote(int row) const {
    const auto at = rowOf(used_, row);
    if (!at || picks_.words(*at).empty()) return {};
    const lora_catalog::Words& words = picks_.words(*at);
    if (!words.exact) return QStringLiteral("Most used training tags");
    return words.words.size() == 1 ? QStringLiteral("Trigger word") : QStringLiteral("Trigger words");
}

void LoraChoice::setStrength(int row, double strength) {
    const auto at = rowOf(used_, row);
    if (!at) return;
    picks_.setStrengthText(*at, lora_catalog::Picks::textOf(static_cast<float>(strength)));
    emit strengthsChanged();
}

bool LoraChoice::toggle(const QString& file, bool ticked) {
    const int at = lora_catalog::findByName(picks_.files(), file.toStdString());
    const std::vector<std::size_t>& from = ticked ? used_ : offered_;
    if (at < 0 || std::find(from.begin(), from.end(), static_cast<std::size_t>(at)) == from.end()) {
        Logger::warn("Window: no LoRA " + file.toStdString() + (ticked ? " in use" : " to add for this model"));
        return false;
    }
    picks_.toggle(static_cast<std::size_t>(at));
    sort();
    return true;
}

bool LoraChoice::add(const QString& file) { return toggle(file, false); }
bool LoraChoice::drop(const QString& file) { return toggle(file, true); }

void LoraChoice::put(const std::vector<lora_catalog::Picks::Pick>& picks) {
    picks_.replaceShown(picks);
    sort();
}

bool LoraChoice::setStrengthAsked(const QString& asked) {
    const auto read = lora_catalog::strengthAsked(asked.toStdString());
    if (!read) {
        Logger::warn("Window: a LoRA's strength is asked as FILE=0.8, not " + asked.toStdString());
        return false;
    }
    for (std::size_t row = 0; row < used_.size(); ++row) {
        if (lora_catalog::findByName({picks_.path(used_[row])}, read->file) < 0) continue;
        setStrength(static_cast<int>(row), read->strength);
        return true;
    }
    Logger::warn("Window: no LoRA " + read->file + " in use");
    return false;
}

QStringList LoraChoice::used() const {
    QStringList out;
    for (const std::size_t at : used_) out.push_back(QString::fromStdString(picks_.name(at)));
    return out;
}

QList<double> LoraChoice::strengths() const {
    QList<double> out;
    // Rounded as it is written: the float alone is 0.800000012 for a page.
    for (const std::size_t at : used_)
        out.push_back(QString::fromStdString(lora_catalog::Picks::textOf(picks_.strength(at))).toDouble());
    return out;
}

QStringList LoraChoice::offered() const {
    QStringList out;
    for (const std::size_t at : offered_) out.push_back(QString::fromStdString(picks_.name(at)));
    return out;
}

QStringList LoraChoice::offeredNotes() const {
    QStringList out;
    for (const std::size_t at : offered_)
        out.push_back(picks_.family(at) == lora_catalog::Family::Unknown ? QStringLiteral("Family not known") : QString());
    return out;
}

QString LoraChoice::whyNot() const {
    const models::Entry* model = session_.models.current();
    if (!model) return QStringLiteral("No model yet.");
    if (!model->capabilities.loraCompatible) return QStringLiteral("This model takes no LoRA.");
    if (!offered_.empty()) return {};
    if (!used_.empty()) return QStringLiteral("They are all in use.");
    return QStringLiteral("No LoRA for %1 in the folder.").arg(QString::fromUtf8(modelfamily::of(model->type).name));
}

}  // namespace window
