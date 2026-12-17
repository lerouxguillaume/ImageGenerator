#pragma once
// The prompt being written on Create, in one text or in blocks. What a run
// takes is a Prompt (the DSL), made from the fields by prompt_blocks::Form,
// which has the rules of the two forms. The fields' texts are kept here as
// they are typed, for the form alone (a switch moves them, a word is added
// to one): the page hands each over at each edit, and is told when one is
// written from here.
#include "../prompt/PromptBlocks.hpp"

#include <QObject>
#include <QString>
#include <QStringList>
#include <QtQml/qqmlregistration.h>

namespace window {

class Session;

class PromptDraft : public QObject {
    Q_OBJECT
    QML_ELEMENT
    QML_UNCREATABLE("made by the window")

    // In blocks; their names, as shown and as their commands end
    // ("create.character").
    Q_PROPERTY(bool blocks READ blocks NOTIFY formChanged)
    Q_PROPERTY(QStringList labels READ labels CONSTANT)
    Q_PROPERTY(QStringList names READ names CONSTANT)
    Q_PROPERTY(bool negativeOpen READ negativeOpen NOTIFY formChanged)
    // How long the prompt is for the model, "" when it says nothing or cannot
    // be counted; and whether its end is not read.
    Q_PROPERTY(QString count READ count NOTIFY edited)
    Q_PROPERTY(bool tooLong READ tooLong NOTIFY edited)
    // Moves at each edit: what a page asks holds() again on.
    Q_PROPERTY(int edits READ edits NOTIFY edited)

public:
    // The fields: the one text, each block from FirstBlock on, the negative.
    enum Field { OneText = 0, FirstBlock = 1, Negative = 100 };
    Q_ENUM(Field)

    // In the form the settings say it was left in.
    explicit PromptDraft(Session& session, QObject* parent = nullptr);

    // A field's text as it stands now.
    Q_INVOKABLE void edit(int field, const QString& text);
    // Whether the prompt has that word; `edits` is only there to be read.
    Q_INVOKABLE bool holds(const QString& word, int edits) const;

    // The form, kept in the settings.
    void setBlocks(bool blocks);
    void setNegativeOpen(bool open);
    // An image opened: its prompt with its blocks, or two texts. The form is
    // the image's, kept in the settings as one chosen.
    void load(const Prompt& prompt) { loaded(form_.load(prompt)); }
    void loadText(const std::string& positive, const std::string& negative) {
        loaded(form_.loadClassic(positive, negative));
    }
    // At the end of the text, or of the first block. False: it is there.
    bool addWord(const QString& word);
    // Another model is selected: its count is another (its boosters).
    void readModel();

    Prompt prompt() const { return form_.prompt(fields_); }
    // The negative as typed (what the sheet of a training's files takes).
    const std::string& negative() const { return fields_.negative; }
    bool   saysNothing() const { return saysNothing_; }

    bool        blocks() const { return form_.blocks(); }
    QStringList labels() const;
    QStringList names() const;
    bool        negativeOpen() const { return negativeOpen_; }
    QString     count() const { return count_; }
    bool        tooLong() const { return tooLong_; }
    int         edits() const { return edits_; }

signals:
    void formChanged();
    void edited();
    // It says something where it said nothing, or the other way: what a run
    // is offered on.
    void saysNothingChanged();
    // A field's text was changed from here: the page writes it.
    void written(int field, const QString& text);

private:
    // After a change of the fields or the model.
    void read();
    void loaded(const prompt_blocks::Fields& fields);
    // Takes the fields, and has the page write them.
    void put(const prompt_blocks::Fields& fields);

    Session&              session_;
    prompt_blocks::Form   form_;
    prompt_blocks::Fields fields_;
    bool                  negativeOpen_ = false;
    bool                  saysNothing_  = true;
    QString               count_;
    bool                  tooLong_ = false;
    int                   edits_   = 0;
};

}  // namespace window
