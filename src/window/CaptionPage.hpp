#pragma once
// The Captions step of Train: one image of the open dataset shown large, its
// caption to write, the count of its tokens, the prompt its file records to
// start from. A thin adapter: which image, what is typed and whether leaving
// writes are train::Captioning's; the file is written by train::writeCaption.
// The caption is written on every way out of the image but Escape: the buttons
// and keys around it, a step of the header, another screen, another dataset,
// the app closed. One that cannot be written keeps the image shown and says so.
#include "../notice/NoticeList.hpp"
#include "../train/Captioning.hpp"

#include <QObject>
#include <QString>
#include <QUrl>
#include <QtQml/qqmlregistration.h>

#include <functional>
#include <string>

namespace window {

class DatasetImages;
class Session;

class CaptionPage : public QObject {
    Q_OBJECT
    QML_ELEMENT
    QML_UNCREATABLE("made by the window")

    // An image is shown: its file's name, "3 of 23", the file itself.
    Q_PROPERTY(bool open READ isOpen NOTIFY changed)
    Q_PROPERTY(QString name READ name NOTIFY changed)
    Q_PROPERTY(QString position READ position NOTIFY changed)
    Q_PROPERTY(QUrl image READ image NOTIFY changed)
    // Under the field: "12 of 75 tokens", and whether it is past them; "" when
    // the tokenizer cannot be read.
    Q_PROPERTY(QString tokensText READ tokensText NOTIFY typedChanged)
    Q_PROPERTY(bool tokensOver READ tokensOver NOTIFY typedChanged)
    // The file records a prompt to start from.
    Q_PROPERTY(bool offersPrompt READ offersPrompt NOTIFY changed)
    // The buttons around it.
    Q_PROPERTY(bool hasPrevious READ hasPrevious NOTIFY changed)
    Q_PROPERTY(bool hasNext READ hasNext NOTIFY changed)
    Q_PROPERTY(bool hasNextWithout READ hasNextWithout NOTIFY changed)

public:
    using Raise = std::function<void(notice::Kind, const std::string& title, const std::string& text)>;

    CaptionPage(Session& session, DatasetImages& dataset, Raise raise, QObject* parent = nullptr);

    // train.caption: the image of that name; train.step captions: the first
    // without a caption. The caption shown before is written first.
    bool show(const QString& name);
    bool showFirst();
    // Writes the caption when it changed and closes the image. False: it
    // could not be written, and the image stays.
    bool leave();
    // Writes it when it changed, the image staying (the app closes).
    bool write();
    bool previous();
    bool next();
    bool nextWithout();
    bool fromPrompt();
    QString whyNotMove() const;

    // The field's text as it is typed.
    Q_INVOKABLE void type(const QString& text);
    // Escape in the field: the caption of the file back in it. False when
    // nothing was typed over it: Escape leaves the image.
    Q_INVOKABLE bool escape();

    bool    isOpen() const { return captioning_.isOpen(); }
    QString name() const { return QString::fromStdString(captioning_.name()); }
    QString position() const;
    QUrl    image() const;
    QString tokensText() const { return tokensText_; }
    bool    tokensOver() const { return tokensOver_; }
    bool    offersPrompt() const { return !prompt_.empty(); }
    bool    hasPrevious() const;
    bool    hasNext() const;
    bool    hasNextWithout() const;

signals:
    void changed();
    void typedChanged();
    // A text the window puts in the field: the image's caption, the one
    // put back by Escape (the field's undo starts again).
    void written(const QString& text);
    // The prompt to start from, put in the field so that an undo takes it back.
    void promptGiven(const QString& text);

private:
    // Shows image `index`, the one before written first.
    bool go(std::size_t index);
    void opened();
    void count();
    // The folder was read again.
    void follow();

    Session&          session_;
    DatasetImages&    dataset_;
    Raise             raise_;
    train::Captioning captioning_;
    std::string       prompt_;   // the one the file records, as a caption; "" none
    QString           tokensText_;
    bool              tokensOver_ = false;
};

}  // namespace window
