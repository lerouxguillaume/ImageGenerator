#pragma once
// The one job the window runs at a time, for the pages: Generate and Cancel,
// what the job is doing, the image it made, how it ended. A thin adapter over
// jobs::Runner and GenerationService; the job itself is jobbuilder::build()'s.
// The worker tells it of a change through JobStatus's listener, handed over to
// the window's thread as a queued call: no timer reads the worker's values.
#include "../job/GenerationService.hpp"
#include "../job/JobRunner.hpp"

#include <QObject>
#include <QString>
#include <QUrl>
#include <QtQml/qqmlregistration.h>

#include <atomic>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>

struct Prompt;

namespace window {

class Session;

class JobQueue : public QObject {
    Q_OBJECT
    QML_ELEMENT
    QML_UNCREATABLE("made by the window")

    // The selected model's name, "" without one.
    Q_PROPERTY(QString modelName READ modelName CONSTANT)
    // Whether Generate is offered, and why not when it is not.
    Q_PROPERTY(bool canGenerate READ canGenerate NOTIFY changed)
    Q_PROPERTY(QString whyNot READ whyNot NOTIFY changed)
    // A job is running; Cancel was asked and it is winding down.
    Q_PROPERTY(bool busy READ busy NOTIFY changed)
    Q_PROPERTY(bool stopping READ stopping NOTIFY changed)
    // What the job is doing, in words, and how far: 0 to 1, or -1 when the
    // stage has no steps to count.
    Q_PROPERTY(QString stage READ stage NOTIFY changed)
    Q_PROPERTY(double progress READ progress NOTIFY changed)
    // The image to show: the last one a job wrote. Empty before the first.
    Q_PROPERTY(QUrl image READ image NOTIFY changed)
    // What the last job has to say, "" when nothing: a failure, a job that
    // had nothing to do, a note of a job done (JobOutcome::shown). A value,
    // for the frame's notice to show.
    Q_PROPERTY(QString noticeTitle READ noticeTitle NOTIFY changed)
    Q_PROPERTY(QString noticeText READ noticeText NOTIFY changed)

public:
    // `prompt`: gives the prompt as typed when Generate is called. `seed`: the
    // seed of every run (the command's --debug-seed); none: a fresh one each.
    JobQueue(Session& session, std::function<Prompt()> prompt, std::optional<std::int64_t> seed,
             QObject* parent = nullptr);

    Q_INVOKABLE void generate();
    Q_INVOKABLE void cancel();

    QString modelName() const;
    bool    canGenerate() const { return !busy() && whyNot().isEmpty(); }
    QString whyNot() const;
    bool    busy() const { return runner_.busy(); }
    bool    stopping() const { return runner_.stopAsked(); }
    QString stage() const;
    double  progress() const;
    QUrl    image() const { return image_; }
    QString noticeTitle() const { return noticeTitle_; }
    QString noticeText() const { return noticeText_; }

signals:
    void changed();

private:
    // On the window's thread, after the worker told of a change: the job's
    // end is collected here.
    void sync();

    Session&                    session_;
    std::function<Prompt()>     prompt_;
    std::optional<std::int64_t> seed_;
    GenerationService           service_;
    std::string                 outputPath_;   // of the job posted last
    int                         steps_ = 0;    // its denoising steps
    QUrl                        image_;
    QString                     noticeTitle_;
    QString                     noticeText_;
    // A queued sync() is on its way: the worker asks for one at a time.
    std::atomic<bool>           syncAsked_{false};
    // Last: its worker is stopped and joined before anything above goes.
    jobs::Runner                runner_;
};

}  // namespace window
