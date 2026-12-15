#include "UpscaleChoice.hpp"

#include "Session.hpp"

#include <algorithm>
#include <cstddef>
#include <iterator>

namespace window {

UpscaleChoice::UpscaleChoice(Session& session, QObject* parent) : QObject(parent), session_(session) {}

void UpscaleChoice::refill(const std::vector<upscale::UpscalerInfo>& list) {
    list_ = list;
    emit changed();
}

const upscale::UpscalerInfo* UpscaleChoice::upscaler() const {
    return upscale::select(list_, session_.settings.get().upscalerId);
}

int UpscaleChoice::factor() const {
    const upscale::UpscalerInfo* chosen = upscaler();
    return chosen ? factor_.of(*chosen) : 1;
}

bool UpscaleChoice::choose(const std::string& id) {
    if (std::none_of(list_.begin(), list_.end(), [&id](const upscale::UpscalerInfo& u) { return u.id == id; }))
        return false;
    session_.settings.change([&id](AppConfig& config) { config.upscalerId = id; });
    emit changed();
    return true;
}

bool UpscaleChoice::setFactor(int factor) {
    const upscale::UpscalerInfo* chosen = upscaler();
    if (!chosen || !factor_.set(factor, *chosen)) return false;
    emit changed();
    return true;
}

QString UpscaleChoice::whyNot() const { return list_.empty() ? QStringLiteral("No upscaler is installed.") : QString(); }

QStringList UpscaleChoice::names() const {
    QStringList out;
    for (const upscale::UpscalerInfo& u : list_) out.push_back(QString::fromStdString(u.name));
    return out;
}

QStringList UpscaleChoice::notes() const {
    QStringList out;
    for (const upscale::UpscalerInfo& u : list_) out.push_back(QString::fromStdString(u.description));
    return out;
}

int UpscaleChoice::current() const {
    const upscale::UpscalerInfo* chosen = upscaler();
    return chosen ? static_cast<int>(chosen - list_.data()) : -1;
}

QStringList UpscaleChoice::factors() const {
    QStringList out;
    if (const upscale::UpscalerInfo* chosen = upscaler())
        for (const int factor : upscale::Factor::offered(*chosen)) out.push_back(QStringLiteral("×%1").arg(factor));
    return out;
}

int UpscaleChoice::factorAt() const {
    const upscale::UpscalerInfo* chosen = upscaler();
    if (!chosen) return -1;
    const std::vector<int> can = upscale::Factor::offered(*chosen);
    return static_cast<int>(std::distance(can.begin(), std::find(can.begin(), can.end(), factor_.of(*chosen))));
}

QString UpscaleChoice::said() const {
    const upscale::UpscalerInfo* chosen = upscaler();
    return chosen ? QStringLiteral("Upscale ×%1 · ").arg(factor()) + QString::fromStdString(chosen->name)
                  : QStringLiteral("Upscale");
}

QString UpscaleChoice::idAt(int row) const {
    return row >= 0 && static_cast<std::size_t>(row) < list_.size()
               ? QString::fromStdString(list_[static_cast<std::size_t>(row)].id)
               : QString();
}

QString UpscaleChoice::factorValueAt(int at) const {
    const upscale::UpscalerInfo* chosen = upscaler();
    if (!chosen) return {};
    const std::vector<int> can = upscale::Factor::offered(*chosen);
    return at >= 0 && static_cast<std::size_t>(at) < can.size() ? QString::number(can[static_cast<std::size_t>(at)])
                                                                : QString();
}

}  // namespace window
