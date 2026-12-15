#include "ModelChoice.hpp"

#include "Session.hpp"
#include "../family/ModelFamily.hpp"
#include "../import/ImportedModelRegistry.hpp"
#include "../import/ModelStore.hpp"
#include "../managers/Logger.hpp"

#include <cstddef>
#include <utility>

namespace window {
namespace {

QString familyName(const models::Entry& model) { return QString::fromUtf8(modelfamily::of(model.type).name); }

}  // namespace

ModelChoice::ModelChoice(Session& session, Raise raise, QObject* parent)
    : QObject(parent), session_(session), raise_(std::move(raise)) {}

QString ModelChoice::idAt(int row) const {
    const auto& list = session_.models.list();
    if (row < 0 || static_cast<std::size_t>(row) >= list.size()) return {};
    return QString::fromStdString(list[static_cast<std::size_t>(row)].id);
}

bool ModelChoice::select(const QString& id) {
    const std::string wanted = id.toStdString();
    if (!session_.models.find(wanted)) {
        Logger::warn("Window: no model of the list has the id " + wanted);
        return false;
    }
    if (!session_.models.select(wanted, models::By::Hand).changed) return true;
    session_.settings.change([&wanted](AppConfig& config) { config.lastModelId = wanted; });
    if (const std::string& problem = session_.settings.saveError(); !problem.empty())
        raise_(notice::Kind::Error, "The settings were not saved", problem);
    emit changed();
    return true;
}

void ModelChoice::readAgain() {
    session_.models.refill(ImportedModelRegistry(model_store::registryPath()), session_.settings.get().lastModelId);
    const models::Entry* model = session_.models.current();
    Logger::info("Window: the model list read again, " + std::to_string(session_.models.list().size())
                 + " models, selected: " + (model ? model->id : std::string("none")));
    emit changed();
}

QStringList ModelChoice::names() const {
    QStringList out;
    for (const models::Entry& model : session_.models.list()) out.push_back(QString::fromStdString(model.displayName));
    return out;
}

QStringList ModelChoice::families() const {
    QStringList out;
    for (const models::Entry& model : session_.models.list()) out.push_back(familyName(model));
    return out;
}

int ModelChoice::current() const { return session_.models.index(); }

QString ModelChoice::name() const {
    const models::Entry* model = session_.models.current();
    return model ? QString::fromStdString(model->displayName) : QString();
}

QString ModelChoice::family() const {
    const models::Entry* model = session_.models.current();
    return model ? familyName(*model) : QString();
}

}  // namespace window
