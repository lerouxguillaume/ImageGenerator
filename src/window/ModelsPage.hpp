#pragma once
// The Models page: a tab per kind (checkpoints, LoRAs, guides, upscalers),
// a card for each thing of it, what can be done with it from there. A thin
// adapter: the cards and why one cannot be used are models_page's
// (src/models/ModelsPage), the lists the window's (the model list's file,
// window::DiskWatch), and a use goes through the object that owns the choice
// (ModelChoice, LoraChoice, UpscaleChoice), as Create's controls do.
#include "../models/ModelsPage.hpp"
#include "../notice/NoticeList.hpp"

#include <QObject>
#include <QString>
#include <QStringList>
#include <QVariantList>
#include <QtQml/qqmlregistration.h>

#include <functional>
#include <string>
#include <vector>

namespace window {

class Session;
class DiskWatch;
class ModelChoice;
class LoraChoice;
class UpscaleChoice;

class ModelsPage : public QObject {
    Q_OBJECT
    QML_ELEMENT
    QML_UNCREATABLE("made by the window")

    // The tab shown (models_page::Tab), and the tabs' names with their counts.
    Q_PROPERTY(int tab READ tab NOTIFY changed)
    Q_PROPERTY(QStringList tabs READ tabs NOTIFY changed)
    // Their ids, which models.tab takes.
    Q_PROPERTY(QStringList tabIds READ tabIds CONSTANT)
    // The text of a card's button on the tab shown; "" when its cards have
    // none (a guide is chosen in Create, with its image).
    Q_PROPERTY(QString useText READ useText NOTIFY changed)
    // The parts of the tab shown, each a map: title ("" for the first), the
    // folder they are read from (where), its key for models.open (folder),
    // what is said when there is none (empty), and cards: maps of
    // models_page::Card (id, name, kind, about, whyNot, inUse, faint, forget).
    Q_PROPERTY(QVariantList parts READ parts NOTIFY changed)

public:
    using Raise = std::function<void(notice::Kind, const std::string& title, const std::string& text)>;
    using ShowCreate = std::function<void()>;

    ModelsPage(Session& session, DiskWatch& disk, ModelChoice& model, LoraChoice& loras, UpscaleChoice& upscale,
               Raise raise, ShowCreate showCreate, QObject* parent = nullptr);

    // The page is shown: the model list's file is read again (a model's
    // folder that came back, or went).
    void setShown(bool shown);

    // The commands. models.tab: a tab's id (models_page::kTabIds). models.use:
    // a card's id on the tab shown: the model selected and Create shown, the
    // LoRA ticked, the upscaler in use. models.forget: a missing model taken
    // out of the list's file. models.open: a part's folder.
    bool showTab(const QString& id);
    bool use(const QString& id);
    bool forget(const QString& id);
    bool open(const QString& folder);

    int          tab() const { return static_cast<int>(tab_); }
    QStringList  tabs() const;
    static QStringList tabIds();
    QString      useText() const;
    QVariantList parts() const;

signals:
    void changed();
    // The list's file changed (a model forgotten): its owner reads it again.
    void modelsWritten();

private:
    // The model list's file read again.
    void readModels();
    // A list or a choice changed: the cards are made again when the page is
    // shown, now if it is.
    void stale();
    void make();
    const models_page::Card* cardOf(models_page::Tab tab, const std::string& id) const;

    Session&       session_;
    DiskWatch&     disk_;
    ModelChoice&   model_;
    LoraChoice&    loras_;
    UpscaleChoice& upscale_;
    Raise          raise_;
    ShowCreate     showCreate_;

    models_page::Tab tab_   = models_page::Tab::Checkpoints;
    bool             shown_ = false;
    bool             stale_ = true;
    std::vector<ImportedModel> newestFirst_;
    std::vector<MissingModel>  missing_;
    std::vector<MissingModel>  outdated_;
    std::vector<models_page::Card> checkpoints_, loraCards_, skipped_, guides_, detectors_, upscalers_;
};

}  // namespace window
