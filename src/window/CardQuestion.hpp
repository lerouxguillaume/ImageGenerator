#pragma once
// The question before a run when other programs already hold much of the
// graphics card: what it says, for the card of Create that shows it. A thin
// adapter over gpu::busyCard, which has the rule and the words; the answers
// are commands (create.runanyway, create.dontrun).
#include <QObject>
#include <QString>
#include <QtQml/qqmlregistration.h>

#include <functional>

namespace sd { class Pipeline; }

namespace window {

class CardQuestion : public QObject {
    Q_OBJECT
    QML_ELEMENT
    QML_UNCREATABLE("made by the window")

    Q_PROPERTY(bool open READ open NOTIFY changed)
    Q_PROPERTY(QString title READ title NOTIFY changed)
    Q_PROPERTY(QString text READ text NOTIFY changed)

public:
    // `pretend`: the card is taken as in use, whatever it holds
    // (--debug-busy-card: a CPU build has no other way to see the question).
    CardQuestion(sd::Pipeline& pipeline, bool pretend, QObject* parent = nullptr);

    // Before a run. True: the question is now shown, and the run waits for
    // its answer. Not asked once the app holds its model: the reading cannot
    // tell its own share from the others'.
    // `then`: that run, for the answer "Run anyway".
    bool ask(std::function<bool()> then);
    // Closes the question and gives its run, which is none when nothing was
    // asked.
    std::function<bool()> close();

    bool    open() const { return !title_.isEmpty(); }
    QString title() const { return title_; }
    QString text() const { return text_; }

signals:
    void changed();

private:
    sd::Pipeline& pipeline_;
    bool          pretend_;
    QString       title_;
    QString       text_;
    std::function<bool()> then_;
};

}  // namespace window
