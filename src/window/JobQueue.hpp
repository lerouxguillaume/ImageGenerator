#pragma once
// The one job the window runs at a time, for the pages: what the job is
// doing, the image it made, how it ended. Generate and Cancel are asked
// through the window's commands (create.generate, create.cancel), not by a
// page. A thin adapter over
// jobs::Runner and GenerationService; the job itself is jobbuilder::build()'s.
// The worker tells it of a change through JobStatus's listener, handed over to
// the window's thread as a queued call: no timer reads the worker's values.
#include "../job/GenerationService.hpp"
#include "../job/JobRunner.hpp"
#include "../notice/NoticeList.hpp"

#include <QObject>
#include <QString>
#include <QtQml/qqmlregistration.h>

#include <atomic>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

struct LoraEntry;
struct Prompt;
namespace create { struct Run; }

namespace window {

class Session;

class JobQueue : public QObject {
    Q_OBJECT
    QML_ELEMENT
    QML_UNCREATABLE("made by the window")

    // Why no generation can be asked for, said under Generate; "" when one can.
    Q_PROPERTY(QString whyNot READ whyNot NOTIFY changed)
    // A job is running; Cancel was asked and it is winding down.
    Q_PROPERTY(bool busy READ busy NOTIFY changed)
    Q_PROPERTY(bool stopping READ stopping NOTIFY changed)
    // What the job is doing, in words, and how far: 0 to 1, or -1 when the
    // stage has no steps to count.
    Q_PROPERTY(QString stage READ stage NOTIFY changed)
    Q_PROPERTY(double progress READ progress NOTIFY changed)

public:
    // What a job has to say once it is over goes to the frame's notices
    // through this: a failure or a job that had nothing to do as an error, a
    // remark of a job done (an image saved without its data) as done.
    using Raise = std::function<void(notice::Kind, const std::string& title, const std::string& text)>;

    // What Create holds when Generate is called, each asked then: the prompt
    // as typed; the size, the steps and the guidance; the LoRAs in use.
    struct Create {
        std::function<Prompt()>                 prompt;
        std::function<create::Run()>            run;
        std::function<std::vector<LoraEntry>()> loras;
    };

    // `show`: is
    // given the file of a job done, for Create to show. `seed`: the seed of
    // every run (the command's --debug-seed); none: a fresh one each.
    JobQueue(Session& session, Create create, Raise raise, std::function<void(const std::string&)> show,
             std::optional<std::int64_t> seed, QObject* parent = nullptr);

    // False: no job was started (one runs, no model, an output folder that
    // cannot be used, which a notice says).
    bool generate();
    void cancel();

    QString whyNot() const;
    bool    busy() const { return runner_.busy(); }
    bool    stopping() const { return runner_.stopAsked(); }
    // What the running job is, in a word, for the Activity panel.
    QString title() const { return QStringLiteral("Generating"); }
    QString stage() const;
    double  progress() const;

signals:
    void changed();
    // The job is over. `done`: its image was made.
    void ended(bool done);

private:
    // On the window's thread, after the worker told of a change: the job's
    // end is collected here.
    void sync();

    Session&                    session_;
    Create                      create_;
    Raise                       raise_;
    std::function<void(const std::string&)> show_;
    std::optional<std::int64_t> seed_;
    GenerationService           service_;
    std::string                 outputPath_;   // of the job posted last
    int                         steps_ = 0;    // its denoising steps
    // A queued sync() is on its way: the worker asks for one at a time.
    std::atomic<bool>           syncAsked_{false};
    // Last: its worker is stopped and joined before anything above goes.
    jobs::Runner                runner_;
};

}  // namespace window
