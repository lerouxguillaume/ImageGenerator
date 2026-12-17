#pragma once
// The Train step of the Train screen: the fields of a training on the open
// dataset, its checks, its run, and the earlier trainings of the dataset. A
// thin adapter: the fields, why Start is not offered, the rows of the checks
// and the words of a run are train::TrainStep's (src/train/TrainStep); the
// checks themselves are train::gatherCheckInput and checkTraining, on a
// thread of their own (they start the environment's Python once and read the
// card); the run is LoraTrainer's; what a removal removes is TrainHistory's.
//
// The card is the training's: before the checks and the start the image model
// is given back; while a job runs or waits on the card nothing is given back,
// the checks read the card as it is, Start is refused, and the checks run
// again once the line is empty. While a training runs, every job of the card
// is refused (JobQueue::setCardHolder). The run goes on while another screen
// is shown: Activity has it with Stop, a notice tells its end. Closing the
// window stops it.
#include "../notice/NoticeList.hpp"
#include "../train/LoraTrainer.hpp"
#include "../train/TrainHistory.hpp"
#include "../train/TrainSetup.hpp"
#include "../train/TrainStep.hpp"

#include <QElapsedTimer>
#include <QObject>
#include <QString>
#include <QStringList>
#include <QTimer>
#include <QUrl>
#include <QVariantList>
#include <QtQml/qqmlregistration.h>

#include <functional>
#include <map>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace sd { class Pipeline; }

namespace window {

class DatasetImages;
class JobQueue;
class Session;

class TrainPage : public QObject {
    Q_OBJECT
    QML_ELEMENT
    QML_UNCREATABLE("made by the window")

    // The fields of the open dataset, as typed; It learns: 0 a character, 1
    // an outfit or an object.
    Q_PROPERTY(QString name READ name NOTIFY formChanged)
    Q_PROPERTY(QString trigger READ trigger NOTIFY formChanged)
    Q_PROPERTY(QString length READ length NOTIFY formChanged)
    Q_PROPERTY(int learns READ learns NOTIFY formChanged)
    Q_PROPERTY(QString lengthWhy READ lengthWhy NOTIFY formChanged)
    // The models a LoRA can be trained on, their row of the one shown (-1:
    // none), its original file ("From ...", or what to do), and whether it is
    // known.
    Q_PROPERTY(QStringList models READ models NOTIFY formChanged)
    Q_PROPERTY(int model READ model NOTIFY formChanged)
    Q_PROPERTY(QString modelName READ modelName NOTIFY formChanged)
    Q_PROPERTY(QString checkpoint READ checkpoint NOTIFY formChanged)
    Q_PROPERTY(bool checkpointKnown READ checkpointKnown NOTIFY formChanged)
    // The checks: running; their rows, each a map: mark ("blocker",
    // "warning", "fine"), line, detail; under the length: "each image is seen
    // ...", "" before an answer; the card's line while a job holds it.
    Q_PROPERTY(bool checking READ checking NOTIFY checksChanged)
    Q_PROPERTY(QVariantList checks READ checks NOTIFY checksChanged)
    Q_PROPERTY(QString lengthNote READ lengthNote NOTIFY checksChanged)
    Q_PROPERTY(QString cardLine READ cardLine NOTIFY checksChanged)
    // A training under a name that is taken: what it replaces, asked once
    // more before the start; "" when the name is free.
    Q_PROPERTY(QString replaces READ replaces NOTIFY checksChanged)
    // A run: going on, its name, its line ("Step 460 of 2,300 · ..."), its
    // share (under 0: not counted yet), the files written, Stop asked.
    Q_PROPERTY(bool running READ running NOTIFY runChanged)
    Q_PROPERTY(QString runName READ runName NOTIFY runChanged)
    Q_PROPERTY(QString runLine READ runLine NOTIFY runChanged)
    Q_PROPERTY(double runShare READ runShare NOTIFY runChanged)
    Q_PROPERTY(QString runFiles READ runFiles NOTIFY runChanged)
    Q_PROPERTY(bool stopping READ stopping NOTIFY runChanged)
    // The earlier trainings, the dataset's then those nothing says the
    // dataset of; each a map: name, facts, state, canFiles, deleteAsk,
    // filesAsk, other (of no known dataset), canPick (it has files).
    Q_PROPERTY(QVariantList runs READ runs NOTIFY runsChanged)
    // The chooser of the model's original file is to open, and where.
    Q_PROPERTY(bool choosing READ choosing NOTIFY choosingChanged)
    Q_PROPERTY(QUrl chooserStart READ chooserStart NOTIFY choosingChanged)

public:
    using Raise = std::function<void(notice::Kind, const std::string& title, const std::string& text)>;
    // A job of the frame (Activity::setTask): title, line, the command that
    // stops it; an empty title when it is over.
    using Task = std::function<void(const QString& title, const QString& note, const QString& cancel)>;
    // Why the Python packages are in use by another ("An import is running."),
    // "" when they are not.
    using OtherTask = std::function<QString()>;
    // A LoRA was written or removed: the LoRA list is read again now.
    using LorasChanged = std::function<void()>;

    TrainPage(Session& session, sd::Pipeline& pipeline, DatasetImages& dataset, JobQueue& jobs, Raise raise,
              Task task, OtherTask otherTask, LorasChanged lorasChanged, QObject* parent = nullptr);
    // A run going on is stopped (the log says so); the checks' thread joined.
    ~TrainPage() override;

    // The step is shown (or no longer): the models, the card, the checks, the
    // earlier trainings.
    void setShown(bool shown);

    // The fields (the pages' Field commits, train.name, .trigger, .length);
    // train.learns ("character", "outfit"), train.model (an id).
    Q_INVOKABLE void setName(const QString& text);
    Q_INVOKABLE void setTrigger(const QString& text);
    Q_INVOKABLE void setLength(const QString& text);
    bool setLearns(const QString& kind);
    bool setModel(const QString& id);
    Q_INVOKABLE QString modelIdAt(int row) const;
    // train.checkpoint: the chooser; its answer, or an empty URL.
    bool chooseCheckpoint();
    Q_INVOKABLE void chosenCheckpoint(const QUrl& file);
    // train.check, train.start, train.stop.
    void checkAgain();
    bool start();
    bool stop();
    QString whyNotStart() const;
    QString whyNotStop() const;
    QString whyNotFields() const;
    // train.removefiles, train.delete: an earlier training, by its name.
    bool remove(const QString& name, train::RunRemoval what);
    QString whyNotRemove() const;

    // What a job of the card is told while a training runs; "" otherwise.
    std::string cardHolder() const;
    // The earlier trainings as listed (the dataset's first), read again now:
    // a file was put in the LoRA list, a sheet was made.
    const std::vector<train::RunEntry>& runList() const { return runs_; }
    void refreshRuns();

    QString      name() const { return QString::fromStdString(form().name); }
    QString      trigger() const { return QString::fromStdString(form().trigger); }
    QString      length() const { return QString::fromStdString(form().length); }
    int          learns() const { return form().preset == train::Preset::Character ? 0 : 1; }
    QString      lengthWhy() const { return QString::fromStdString(train::lengthRefusal(form().length)); }
    QStringList  models() const;
    int          model() const;
    QString      modelName() const;
    QString      checkpoint() const;
    bool         checkpointKnown() const { return !checkpointFile().empty(); }
    bool         checking() const { return checking_; }
    QVariantList checks() const;
    QString      lengthNote() const;
    QString      cardLine() const;
    QString      replaces() const;
    bool         running() const { return trainer_.isRunning(); }
    QString      runName() const { return QString::fromStdString(runName_); }
    QString      runLine() const { return runLine_; }
    double       runShare() const { return runShare_; }
    QString      runFiles() const { return runFiles_; }
    bool         stopping() const { return stopping_; }
    QVariantList runs() const;
    bool         choosing() const { return choosing_; }
    QUrl         chooserStart() const;

signals:
    void formChanged();
    void checksChanged();
    void runChanged();
    void runsChanged();
    void choosingChanged();
    // A training ended done: its name.
    void trained(const QString& name);

private:
    struct Checked {
        train::SetupRequest setup;
        train::CheckInput   input;
        train::CheckReport  report;
    };

    // The fields of the open dataset, made when first asked for.
    const train::Form& form() const;
    train::Form&       formNow();
    // The trainable models of the list: id and name.
    std::vector<std::pair<std::string, std::string>> trainable() const;
    std::string modelId() const;
    // The model's original file: the one chosen, else the import's record.
    std::string checkpointFile() const;
    std::filesystem::path loraDir() const;

    // The image model given back; false while a job runs or waits.
    bool giveBackCard();
    bool jobOnCard() const;
    // The checks again, once the typing has paused.
    void soon();
    void requestChecks();
    void launch();
    void took(int asked, std::optional<Checked> checked, const std::string& error);
    void sync();
    void ended();

    Session&         session_;
    sd::Pipeline&    pipeline_;
    DatasetImages&   dataset_;
    JobQueue&        jobs_;
    Raise            raise_;
    Task             task_;
    OtherTask        otherTask_;
    LorasChanged     lorasChanged_;
    bool             shown_ = false;
    mutable std::map<std::string, train::Form> forms_;   // by the dataset's folder
    std::vector<train::RunEntry> runs_;
    std::size_t      runsOfDataset_ = 0;

    int                    asked_    = 0;
    bool                   checking_ = false;
    bool                   cardHeld_ = false;
    std::optional<Checked> checked_;
    std::string            checkError_;
    QTimer                 typed_;   // the pause after a change
    bool                   workerBusy_ = false;
    std::thread            worker_;

    bool          choosing_ = false;
    std::string   runName_;
    std::string   runFolder_;
    int           runPlanned_ = 0;
    QString       runLine_;
    double        runShare_ = -1.0;
    QString       runFiles_;
    bool          stopping_ = false;
    QElapsedTimer runClock_;
    QElapsedTimer stepClock_;
    QTimer        timer_;   // while a run goes on
    // Last: its thread is cancelled and joined before the rest goes.
    LoraTrainer   trainer_;
};

}  // namespace window
