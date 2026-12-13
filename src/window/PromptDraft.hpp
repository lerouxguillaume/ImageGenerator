#pragma once
// The prompt being written on Create. It holds a Prompt (the DSL), never the
// raw text: the page's fields are the edge, and hand their text over at each
// edit. One of the window's objects that QML reads (roadmap_ui.md, "How the
// Qt code is built"): over a headless module, and it includes no other
// object's header.
#include "../prompt/Prompt.hpp"

#include <QObject>
#include <QString>
#include <QtQml/qqmlregistration.h>

namespace window {

class PromptDraft : public QObject {
    Q_OBJECT
    QML_ELEMENT
    QML_UNCREATABLE("made by the window")

public:
    using QObject::QObject;

    // The two fields as they stand now.
    Q_INVOKABLE void edit(const QString& positive, const QString& negative);

    const Prompt& prompt() const { return prompt_; }

signals:
    // It says something where it said nothing, or the other way: what a run
    // is offered on.
    void saysNothingChanged();

private:
    Prompt prompt_;
};

}  // namespace window
