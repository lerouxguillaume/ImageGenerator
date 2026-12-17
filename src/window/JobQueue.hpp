#pragma once
// The one job the window runs at a time, for the pages: what the job is
// doing, the image it made, how it ended, and the requests that wait behind it
// (jobs::WaitingLine), each started when the one before is over. Generate and Cancel are asked
// through the window's commands (create.generate, create.cancel), not by a
// page. A thin adapter over
// jobs::Runner and GenerationService; the job itself is jobbuilder::build()'s.
// The worker tells it of a change through JobStatus's listener, handed over to
// the window's thread as a queued call: no timer reads the worker's values.
#include "../gallery/OutputGallery.hpp"
#include "../region/RegionPlan.hpp"
#include "../job/GenerationService.hpp"
#include "../create/RunChoices.hpp"
#include "../job/JobRunner.hpp"
#include "../job/RunProgress.hpp"
#include "../job/WaitingLine.hpp"
#include "../job/DetailJobBuilder.hpp"
#include "../job/SharpenJobBuilder.hpp"
#include "../notice/NoticeList.hpp"

#include <QImage>
#include <QObject>
#include <QString>
#include <QtQml/qqmlregistration.h>

#include <atomic>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

struct LoraEntry;
struct Prompt;
namespace jobbuilder { struct Request; }
namespace edit { class Session; }
namespace controlnet { class CardState; }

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
    // How long the run has left, all its images counted ("8 s"); "" when
    // there is not enough to go by.
    Q_PROPERTY(QString timeLeft READ timeLeft NOTIFY changed)
    // The image the run is heading for, small, a frame per step; `forming`:
    // there is one of the run that goes on. The last frame is kept after the
    // run, for a page that still reads the finished file.
    Q_PROPERTY(QImage frame READ frame NOTIFY changed)
    Q_PROPERTY(bool forming READ forming NOTIFY changed)
    // The run that ended last had frames: the one kept is of its image.
    Q_PROPERTY(bool formed READ formed NOTIFY changed)
    // How many requests wait behind the job.
    Q_PROPERTY(int waiting READ waiting NOTIFY changed)

public:
    // What a job has to say once it is over goes to the frame's notices
    // through this: a failure or a job that had nothing to do as an error, a
    // remark of a job done (an image saved without its data) as done.
    using Raise = std::function<void(notice::Kind, const std::string& title, const std::string& text)>;

    // What Create holds when Generate is called, each asked then: the prompt
    // as typed; the size, the steps and the guidance; the LoRAs in use; the
    // card's memory (MiB, 0 = not known), which the size of a sharpen goes by;
    // the image to redraw; the guide; and the regions.
    struct Create {
        std::function<Prompt()>                 prompt;
        std::function<create::Run()>            run;
        std::function<std::vector<LoraEntry>()> loras;
        std::function<long long()>              cardMb;
        std::function<const edit::Session&()>   edit;
        std::function<const controlnet::CardState&()> guide;
        std::function<std::vector<region::Region>()>  regions;
    };

    // Told of a run: it started (`asked`: at a press, and not from the line;
    // `source`: the image it is made from, "" for none or one that is gone);
    // an image of it (or its sheet) is written;
    // it is over, with the file it leaves to see (create::shownAfter), "" for
    // none.
    struct Made {
        std::function<void(bool asked, const std::string& source)> started;
        std::function<void(const std::string&)> wrote;
        std::function<void(const std::string&)> over;
    };

    // `seed`: the seed of every Generate when none is locked (the command's
    // --debug-seed); none: a fresh one each.
    JobQueue(Session& session, Create create, Raise raise, Made made,
             std::optional<std::int64_t> seed, QObject* parent = nullptr);

    // What Create holds now, run at once or put behind what runs. `command`:
    // who is told of its end (ended). False: nothing was asked (no model, an
    // output folder that cannot be used, which a notice says).
    bool generate(std::string_view command);
    // One more image with the settings of that one and another seed
    // (vary::requestFromRecord). `loras`: the files of the LoRA folder. False
    // as generate(), or when that image cannot be varied, which a notice says.
    bool vary(std::string_view command, const std::string& image, const std::vector<std::string>& loras);
    // An image enlarged into a new file; the faces of one redrawn into a new
    // file (detail::requestFromRecord), with what is installed. False as
    // vary().
    bool upscale(std::string_view command, const std::string& image, const upscale::UpscalerInfo& upscaler,
                 int factor);
    bool fixFaces(std::string_view command, const std::string& image, const detail::Installed& installed);
    // One sharpened into a new, larger file (sharpen::requestFromRecord).
    bool sharpen(std::string_view command, const std::string& image, const sharpen::Installed& installed);
    // The painted area of the image to redraw given its new colour, into a new
    // file (jobbuilder::recolourOf).
    bool recolour(std::string_view command);
    // Images side by side in a new file, which sheetMade tells of. It leaves
    // Create as it is: it is neither watched nor in the strip there.
    bool sheet(std::string_view command, const std::vector<std::string>& images);
    // The sheet of a training's files (train::EpochSheetJob), behind what
    // runs. `note`: what Activity says of it. Neither Create nor the Library
    // are told of it; its command is (ended). False: the card is another's.
    bool epochSheet(std::string_view command, train::EpochSheetJob job, std::string note);
    // Who else holds the graphics card (a LoRA training): its words, "" when
    // nobody does. While it holds it every job is refused with them, here and
    // in each job command's whyNot (cardHeld()).
    void    setCardHolder(std::function<std::string()> holder) { holder_ = std::move(holder); }
    QString cardHeld() const;
    // The job that runs; the next of the line starts.
    void cancel();
    // A request that waits, by its number. False: it is not in the line.
    bool removeWaiting(int id);
    void clearWaiting();
    const jobs::WaitingLine& line() const { return line_; }

    QString whyNot() const;
    bool    busy() const { return runner_.busy(); }
    bool    stopping() const { return runner_.stopAsked(); }
    // What the running job is, in a word, for the Activity panel.
    QString title() const { return QString::fromStdString(doing_); }
    // The command whose job runs; "" when none does.
    std::string command() const { return busy() ? command_ : std::string(); }
    QString stage() const;
    // The image of the job that runs being made, from 1; 0 before the first.
    int imageNow() const { return progress_.image(); }
    double  progress() const;
    QString timeLeft() const;
    QImage  frame() const { return frame_; }
    bool    forming() const { return busy() && frameIsOfRun_; }
    bool    formed() const { return formed_; }
    int     waiting() const { return static_cast<int>(line_.entries().size()); }

signals:
    void changed();
    // The job that command asked for is over. `done`: its image was made.
    void ended(const QString& command, bool done);
    void sheetMade(const QString& file);
    // A request was removed from the line: its command has no job any more.
    void dropped(const QString& command);

private:
    // On the window's thread, after the worker told of a change: the job's
    // end is collected here.
    void sync();
    // Where a run made now writes; "" when the output folder cannot be used,
    // which a notice says under that title.
    std::string newOutput(const std::string& failedTitle,
                          std::string (*nameAt)(std::int64_t) = gallery::outputFileName);
    bool        ask(std::string_view command, const jobbuilder::Request& request, const create::Run& run);
    void        addOfImage(std::string_view command, jobs::AnyJob job);
    // Behind what runs, or at once.
    void        add(jobs::Waiting request);
    // The first of the line, when nothing runs. `asked`: at its press.
    void        startNext(bool asked);
    void        drop(const jobs::Waiting& request);
    // Tells of the images written since the last time, up to that one.
    void tellWritten(int upTo);

    Session&                    session_;
    std::function<std::string()> holder_;
    Create                      create_;
    Raise                       raise_;
    Made                        made_;
    std::optional<std::int64_t> seed_;
    GenerationService           service_;
    std::string                 outputPath_;   // of the job posted last
    create::Run                 run_;          // and what was asked of it
    std::string                 command_;      // by which command
    std::string                 doing_;        // jobs::doingOf, failedTitleOf
    std::string                 failedTitle_;
    bool                        generates_ = true;   // it is a generation
    bool                        aside_ = false;      // Create is not told of it (a sheet)
    bool                        epochSheet_ = false; // the sheet of a training's files
    bool                        forms_ = true;       // its frames are of the image it makes
    int                         told_ = 0;     // its images already told of
    jobs::WaitingLine           line_;
    jobs::RunProgress           progress_;
    QImage                      frame_;
    bool                        frameIsOfRun_ = false;
    bool                        formed_ = false;
    unsigned                    frameSeen_ = 0;   // the slot's serial of frame_
    // A queued sync() is on its way: the worker asks for one at a time.
    std::atomic<bool>           syncAsked_{false};
    // Last: its worker is stopped and joined before anything above goes.
    jobs::Runner                runner_;
};

}  // namespace window
