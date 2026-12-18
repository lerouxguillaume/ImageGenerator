#include "ModelsPage.hpp"

#include "DiskWatch.hpp"
#include "LoraChoice.hpp"
#include "ModelChoice.hpp"
#include "Session.hpp"
#include "SettingsPage.hpp"
#include "UpscaleChoice.hpp"
#include "../config/SettingsFolders.hpp"
#include "../import/ModelStore.hpp"
#include "../managers/Logger.hpp"
#include "../platform/ExecutablePath.hpp"

#include <QVariantMap>

#include <iterator>

namespace window {

namespace {

constexpr std::size_t kTabCount = std::size(models_page::kTabIds);

QVariantList cardsOf(const std::vector<models_page::Card>& cards) {
    QVariantList list;
    for (const models_page::Card& c : cards)
        list.push_back(QVariantMap{{"id", QString::fromStdString(c.id)},
                                   {"name", QString::fromStdString(c.name)},
                                   {"kind", QString::fromStdString(c.kind)},
                                   {"about", QString::fromStdString(c.about)},
                                   {"whyNot", QString::fromStdString(c.whyNot)},
                                   {"inUse", c.inUse},
                                   {"faint", c.faint},
                                   {"forget", c.forget}});
    return list;
}

QVariantMap partOf(const QString& title, const QString& folder, const std::string& where, const QString& empty,
                   const std::vector<models_page::Card>& cards) {
    return QVariantMap{{"title", title},
                       {"folder", folder},
                       {"where", QString::fromStdString(where)},
                       {"empty", empty},
                       {"cards", cardsOf(cards)}};
}

}  // namespace

ModelsPage::ModelsPage(Session& session, DiskWatch& disk, ModelChoice& model, LoraChoice& loras,
                       UpscaleChoice& upscale, Raise raise, ShowCreate showCreate, QObject* parent)
    : QObject(parent), session_(session), disk_(disk), model_(model), loras_(loras), upscale_(upscale),
      raise_(std::move(raise)), showCreate_(std::move(showCreate)) {
    connect(&model_, &ModelChoice::changed, this, &ModelsPage::stale);
    connect(&loras_, &LoraChoice::listChanged, this, &ModelsPage::stale);
    connect(&upscale_, &UpscaleChoice::changed, this, &ModelsPage::stale);
    connect(&disk_, &DiskWatch::lorasChanged, this, &ModelsPage::stale);
    connect(&disk_, &DiskWatch::controlNetsChanged, this, &ModelsPage::stale);
    connect(&disk_, &DiskWatch::detectorsChanged, this, &ModelsPage::stale);
    connect(&disk_, &DiskWatch::upscalersChanged, this, &ModelsPage::stale);
    // The model list's file: read again here too, for the dates, what the
    // models allow, those whose folder is missing and those of before the
    // engine, which the selection does not keep.
    connect(&disk_, &DiskWatch::modelsChanged, this, [this] {
        readModels();
        stale();
    });
}

void ModelsPage::setShown(bool shown) {
    shown_ = shown;
    if (!shown_) return;
    readModels();
    stale_ = true;
    make();
}

void ModelsPage::readModels() {
    const ImportedModelRegistry registry(model_store::registryPath());
    newestFirst_ = registry.listNewestFirst();
    missing_     = registry.missing();
    outdated_    = registry.outdated();
}

void ModelsPage::stale() {
    stale_ = true;
    if (shown_) make();
}

void ModelsPage::make() {
    if (!stale_) return;
    stale_ = false;
    const models::Entry* current = session_.models.current();
    std::vector<std::string> used;
    for (int row = 0; row < static_cast<int>(loras_.used().size()); ++row) used.push_back(loras_.usedFile(row).toStdString());
    checkpoints_ = models_page::checkpoints(newestFirst_, missing_, current ? current->id : std::string(), outdated_);
    loraCards_   = models_page::loras(disk_.loras(), current, used);
    skipped_     = models_page::skippedLoras(disk_.loras());
    guides_      = models_page::guides(disk_.controlNets());
    detectors_   = models_page::detectors(disk_.detectors());
    upscalers_   = models_page::upscalers(disk_.upscalers(), session_.settings.get().upscalerId);
    emit changed();
}

QStringList ModelsPage::tabs() const {
    const std::size_t counts[] = {checkpoints_.size(), loraCards_.size(), guides_.size(), upscalers_.size()};
    QStringList names;
    for (std::size_t i = 0; i < kTabCount; ++i)
        names.push_back(QStringLiteral("%1 %2").arg(QString::fromUtf8(models_page::kTabNames[i].data(),
                                                                       static_cast<qsizetype>(models_page::kTabNames[i].size())))
                            .arg(counts[i]));
    return names;
}

QStringList ModelsPage::tabIds() {
    QStringList ids;
    for (const std::string_view id : models_page::kTabIds)
        ids.push_back(QString::fromUtf8(id.data(), static_cast<qsizetype>(id.size())));
    return ids;
}

QString ModelsPage::useText() const {
    switch (tab_) {
        case models_page::Tab::Checkpoints:
        case models_page::Tab::Loras:     return QStringLiteral("Use in Create");
        case models_page::Tab::Upscalers: return QStringLiteral("Use this one");
        case models_page::Tab::Guides:    break;
    }
    return {};
}

QVariantList ModelsPage::parts() const {
    const AppConfig& config = session_.settings.get();
    const auto where = [&config](settings::Folder folder) {
        return platform::appPath(settings::valueOf(config, folder));
    };
    QVariantList parts;
    switch (tab_) {
        case models_page::Tab::Checkpoints:
            parts.push_back(partOf({}, QStringLiteral("checkpoints"), model_store::modelsDir().string(),
                                   QStringLiteral("No model yet: an import adds one."), checkpoints_));
            break;
        case models_page::Tab::Loras:
            parts.push_back(partOf({}, QStringLiteral("loras"), where(settings::Folder::Loras),
                                   QStringLiteral("No LoRA in the folder."), loraCards_));
            if (!skipped_.empty())
                parts.push_back(partOf(QStringLiteral("Files of the folder left out"), {}, {}, {}, skipped_));
            break;
        case models_page::Tab::Guides:
            parts.push_back(partOf({}, QStringLiteral("guides"), where(settings::Folder::Guides),
                                   QStringLiteral("No guide in the folder."), guides_));
            parts.push_back(partOf(QStringLiteral("Detectors"), QStringLiteral("detectors"),
                                   where(settings::Folder::Detectors),
                                   QStringLiteral("No detector in the folder: a guide then reads an image as it is."),
                                   detectors_));
            break;
        case models_page::Tab::Upscalers:
            parts.push_back(partOf({}, QStringLiteral("upscalers"), where(settings::Folder::Upscalers),
                                   QStringLiteral("No upscaler in the folder."), upscalers_));
            break;
    }
    return parts;
}

bool ModelsPage::showTab(const QString& id) {
    for (std::size_t i = 0; i < kTabCount; ++i) {
        if (id.toStdString() != models_page::kTabIds[i]) continue;
        tab_ = static_cast<models_page::Tab>(i);
        emit changed();
        return true;
    }
    Logger::warn("Window: no tab " + id.toStdString() + " on the Models page");
    return false;
}

const models_page::Card* ModelsPage::cardOf(models_page::Tab tab, const std::string& id) const {
    const std::vector<models_page::Card>* cards = nullptr;
    switch (tab) {
        case models_page::Tab::Checkpoints: cards = &checkpoints_; break;
        case models_page::Tab::Loras:       cards = &loraCards_; break;
        case models_page::Tab::Guides:      cards = &guides_; break;
        case models_page::Tab::Upscalers:   cards = &upscalers_; break;
    }
    for (const models_page::Card& card : *cards)
        if (card.id == id) return &card;
    return nullptr;
}

bool ModelsPage::use(const QString& id) {
    const models_page::Card* card = cardOf(tab_, id.toStdString());
    if (!card) {
        Logger::warn("Window: no card " + id.toStdString() + " on this tab of the Models page");
        return false;
    }
    if (!card->whyNot.empty()) {
        Logger::warn("Window: " + card->name + " not used: " + card->whyNot);
        return false;
    }
    switch (tab_) {
        case models_page::Tab::Checkpoints:
            if (!model_.select(id)) return false;
            showCreate_();
            return true;
        case models_page::Tab::Loras:     return loras_.add(id);
        case models_page::Tab::Upscalers: return upscale_.choose(id.toStdString());
        case models_page::Tab::Guides:    break;   // a guide is chosen in Create, with its image
    }
    return false;
}

bool ModelsPage::forget(const QString& id) {
    ImportedModelRegistry registry(model_store::registryPath());
    if (!registry.forget(id.toStdString())) {
        Logger::warn("Window: no missing model " + id.toStdString() + " to forget");
        return false;
    }
    readModels();
    stale();
    emit modelsWritten();
    return true;
}

bool ModelsPage::open(const QString& folder) {
    std::string where;
    if (folder == QLatin1String("checkpoints")) {
        where = model_store::modelsDir().string();
    } else if (const std::optional<settings::Folder> f = settings::folderOf(folder.toStdString())) {
        where = platform::appPath(settings::valueOf(session_.settings.get(), *f));
    } else {
        Logger::warn("Window: no folder " + folder.toStdString() + " on the Models page");
        return false;
    }
    return SettingsPage::openFolder(where, raise_);
}

}  // namespace window
