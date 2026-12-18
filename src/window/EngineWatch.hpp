#pragma once
// The image engine as the window sees it: started when the window opens and
// not by the first Generate, its line among what runs while it starts, and
// one notice, with "Try again", when it is not started again. A thin adapter:
// the words are engine::statusOf's, the engine is the pipeline's.
#include "../engine/EngineStatus.hpp"
#include "../notice/NoticeList.hpp"

#include <QObject>
#include <QString>

#include <atomic>
#include <functional>
#include <string>
#include <thread>

namespace sd { class Pipeline; }

namespace window {

class EngineWatch : public QObject {
    Q_OBJECT

public:
    using Raise = std::function<void(notice::Kind, const std::string& title, const std::string& text,
                                     const notice::Action& action)>;

    EngineWatch(sd::Pipeline& pipeline, Raise raise, QObject* parent = nullptr);
    // Gives up a start in hand; the engine itself is the pipeline's and ends
    // with it.
    ~EngineWatch() override;

    // Starts the engine on a thread of this object, unless it runs or a start
    // is in hand. Nothing is said here: its state tells.
    void start();
    // The command engine.retry: an engine that is not started again may be,
    // and is started.
    void retry();

    // The line among what runs now (Activity); an empty title for none.
    QString title() const { return QString::fromStdString(status_.title); }
    QString note() const { return QString::fromStdString(status_.note); }

signals:
    void changed();

private:
    // On the window's thread, for each state the engine told.
    void told(engine::State state, const std::string& why);

    sd::Pipeline&     pipeline_;
    Raise             raise_;
    engine::Status    status_;
    std::atomic<bool> starting_{false};
    // Last member: stopped and joined before the rest goes.
    std::jthread      thread_;
};

}  // namespace window
