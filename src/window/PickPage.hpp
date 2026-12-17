#pragma once
// The Pick the best step of the Train screen: a training's files side by side,
// each the same prompt and seed (its sheet), to choose the one the LoRA list
// has. A thin adapter: which training, why a thing cannot be done and the
// words are train::PickStep's (src/train/PickStep); the files, where the
// images go and the settings of an image are EpochSheet's; the sheet is a job
// of the waiting line (JobQueue::epochSheet), so a training refuses it and it
// refuses a training as every job does.
//
// "Use this one" puts the file in the LoRA list with the image model given
// back first (a model kept loaded with that LoRA would go on with the old
// file's weights); its notice's Undo puts back the file the list had, when it
// was one of the training's. A LoRA there that is none of them is asked about
// in place first (the page), and has no Undo.

#include "../notice/NoticeList.hpp"
#include "../train/PickStep.hpp"

#include <QObject>
#include <QString>
#include <QStringList>
#include <QTimer>
#include <QVariantList>
#include <QtQml/qqmlregistration.h>

#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace sd { class Pipeline; }

namespace window {

class DatasetImages;
class JobQueue;
class Session;
class TrainPage;

class PickPage : public QObject {
    Q_OBJECT
    QML_ELEMENT
    QML_UNCREATABLE("made by the window")

    // The trainings with files (the menu), and the one shown: its name, its
    // facts ("2026-12-10 14:32, 8 images, ..."); "" when none has files.
    Q_PROPERTY(QStringList runNames READ runNames NOTIFY changed)
    Q_PROPERTY(int runIndex READ runIndex NOTIFY changed)
    Q_PROPERTY(QString name READ name NOTIFY changed)
    Q_PROPERTY(QString facts READ facts NOTIFY changed)
    // The sheet's prompt and seed, as typed; what the images will be made
    // with (Create's settings, or the model's own); what those shown were made
    // with ("" when none is there).
    Q_PROPERTY(QString prompt READ prompt NOTIFY changed)
    Q_PROPERTY(QString seed READ seed NOTIFY changed)
    Q_PROPERTY(QString willLine READ willLine NOTIFY changed)
    Q_PROPERTY(QString madeLine READ madeLine NOTIFY changed)
    // The images, in the order the files were written; each a map: label
    // ("3 of 10"), source (a file URL, "" when it has no image), inUse (the
    // LoRA list has its file).
    Q_PROPERTY(QVariantList cells READ cells NOTIFY changed)
    Q_PROPERTY(int count READ count NOTIFY changed)
    Q_PROPERTY(int picked READ picked NOTIFY changed)
    // Which file the LoRA list has, in words; asked once more before Use
    // ("" when nothing is).
    Q_PROPERTY(QString keptLine READ keptLine NOTIFY changed)
    Q_PROPERTY(QString useAsk READ useAsk NOTIFY changed)
    // Its sheet: being made (running), waiting in the line; how far (its
    // line, its share, under 0: not counted); what its end said.
    Q_PROPERTY(bool making READ making NOTIFY sheetChanged)
    Q_PROPERTY(bool sheetWaits READ sheetWaits NOTIFY sheetChanged)
    Q_PROPERTY(QString sheetLine READ sheetLine NOTIFY sheetChanged)
    Q_PROPERTY(double sheetShare READ sheetShare NOTIFY sheetChanged)
    Q_PROPERTY(QString endLine READ endLine NOTIFY changed)
    // "Then make the sheet of its files", on the Train step (in the settings).
    Q_PROPERTY(bool sheetAfter READ sheetAfter NOTIFY changed)
    // A training has files: the step is offered.
    Q_PROPERTY(bool offered READ offered NOTIFY changed)

public:
    using Raise = std::function<void(notice::Kind, const std::string& title, const std::string& text,
                                     const notice::Action& action)>;
    // What Create holds that the sheet's images take, for that model.
    using Basis = std::function<train::SheetBasis(const std::string& modelId)>;
    // Create on that model, with that LoRA ticked and that word in its prompt.
    using TryIt = std::function<void(const std::string& modelId, const std::string& loraFile,
                                     const std::string& trigger)>;
    // A LoRA was written: the LoRA list is read again now.
    using LorasChanged = std::function<void()>;

    PickPage(Session& session, sd::Pipeline& pipeline, DatasetImages& dataset, TrainPage& training, JobQueue& jobs,
             Raise raise, Basis basis, TryIt tryIt, LorasChanged lorasChanged, QObject* parent = nullptr);

    // The step is shown (or no longer): the trainings and the files read again.
    void setShown(bool shown);
    // Create's settings changed: what the images will be made with.
    void basisChanged();

    // train.pickrun: that training; the step is shown.
    bool choose(const QString& name);
    // The fields (train.sheetprompt, train.sheetseed: the page's commits).
    Q_INVOKABLE void setPrompt(const QString& text);
    Q_INVOKABLE void setSeed(const QString& text);
    // train.makesheet, train.stopsheet.
    bool    make();
    bool    stopSheet();
    QString whyNotMake() const;
    QString whyNotStop() const;
    // train.pickimage (its place), train.use, train.undouse, train.tryit.
    bool    pick(const QString& index);
    bool    use();
    bool    undoUse();
    bool    tryIt();
    QString whyNotUse() const;
    QString whyNotUndo() const;
    QString whyNotTry() const;
    // train.sheetafter ("on", "off").
    bool setSheetAfter(const QString& on);
    // A training ended done: its sheet, when the tick asks for it.
    void trained(const QString& name);

    QStringList  runNames() const;
    int          runIndex() const { return static_cast<int>(runNames().indexOf(name())); }
    int          count() const { return static_cast<int>(epochs_.size()); }
    // The menu's row; a cell's image and label ("" past the end).
    Q_INVOKABLE QString runAt(int row) const;
    Q_INVOKABLE QString sourceAt(int index) const;
    Q_INVOKABLE QString labelAt(int index) const;
    QString      name() const { return QString::fromStdString(name_); }
    QString      facts() const { return facts_; }
    QString      prompt() const { return prompt_; }
    QString      seed() const { return seed_; }
    QString      willLine() const { return willLine_; }
    QString      madeLine() const { return madeLine_; }
    QVariantList cells() const;
    int          picked() const { return picked_; }
    QString      keptLine() const;
    QString      useAsk() const;
    bool         making() const;
    bool         sheetWaits() const;
    QString      sheetLine() const;
    double       sheetShare() const;
    QString      endLine() const { return endLine_; }
    bool         sheetAfter() const;
    bool         offered() const { return !runNames().isEmpty(); }

signals:
    void changed();
    void sheetChanged();

private:
    struct Undo {
        std::string     name;
        train::EpochFile before;
    };

    std::filesystem::path loraDir() const;
    // The trainings and the one shown read again; `fields`: the prompt and
    // seed proposed again when it is another training.
    void refresh();
    // The images of the sheet as they are on disk: in place, or being made.
    void readCells();
    void readBasis();
    bool modelThere() const;
    bool sheetGoing() const;
    void sheetEnded(bool done);
    bool giveBackCard();

    Session&       session_;
    sd::Pipeline&  pipeline_;
    DatasetImages& dataset_;
    TrainPage&     training_;
    JobQueue&      jobs_;
    Raise          raise_;
    Basis          basis_;
    TryIt          tryIt_;
    LorasChanged   lorasChanged_;
    bool           shown_ = false;

    std::string                   asked_;   // the training asked for
    std::string                   name_;    // the one shown; "" for none
    QString                       facts_;
    std::string                   modelId_;
    std::string                   trigger_;
    std::vector<train::EpochFile> epochs_;
    std::vector<QString>          sources_;   // of each cell
    std::size_t                   kept_  = train::kNoEpoch;
    bool                          there_ = false;
    int                           picked_ = -1;

    std::string promptFor_;   // the training the fields were proposed for
    QString     prompt_;
    QString     proposed_;
    QString     seed_;
    QString     willLine_;
    QString     madeLine_;

    // The sheet asked for: its training, how many images; a stop asked.
    std::string           sheetName_;
    std::size_t           sheetCount_ = 0;
    bool                  stopAsked_  = false;
    train::SheetRequest   sheetRequest_;
    QString               endLine_;
    std::string           endName_;   // the training endLine_ is of
    QTimer                look_;      // while it is made: its images as they come
    std::optional<Undo>   undo_;
};

}  // namespace window
