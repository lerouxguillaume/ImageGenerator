#pragma once
// The size, the steps and the guidance of Create, for the pages: a thin
// adapter over create::RunChoices, which has the rules. The fold of Fine-tune
// is here too: a command opens it, and so does the assistant before it types
// into one of its fields.
#include "../create/RunChoices.hpp"

#include <QObject>
#include <QString>
#include <QStringList>
#include <QtQml/qqmlregistration.h>

namespace window {

class Session;

class RunSettings : public QObject {
    Q_OBJECT
    QML_ELEMENT
    QML_UNCREATABLE("made by the window")

    // The sizes by name ("Portrait"), the one chosen, and its figures.
    Q_PROPERTY(QStringList sizes READ sizes NOTIFY changed)
    Q_PROPERTY(int size READ size NOTIFY changed)
    Q_PROPERTY(QString sizeText READ sizeText NOTIFY changed)

    Q_PROPERTY(double steps READ steps WRITE setSteps NOTIFY changed)
    Q_PROPERTY(double stepsMin READ stepsMin NOTIFY changed)
    Q_PROPERTY(double stepsMax READ stepsMax NOTIFY changed)
    Q_PROPERTY(double stepsStep READ stepsStep NOTIFY changed)
    Q_PROPERTY(double guidance READ guidance WRITE setGuidance NOTIFY changed)
    Q_PROPERTY(double guidanceMin READ guidanceMin NOTIFY changed)
    Q_PROPERTY(double guidanceMax READ guidanceMax NOTIFY changed)
    Q_PROPERTY(double guidanceStep READ guidanceStep NOTIFY changed)
    // Fine-tune is open; and its values in a few words, for when it is not.
    Q_PROPERTY(bool tuneOpen READ tuneOpen NOTIFY changed)
    Q_PROPERTY(QString tuneText READ tuneText NOTIFY changed)

public:
    explicit RunSettings(Session& session, QObject* parent = nullptr);

    create::Run run() const { return choices_.run(); }
    // Another model is selected in the session.
    void readModel();

    // By its name. False: not one of the sizes, or the model has only one.
    bool    setSize(const QString& name);
    QString sizeFixed() const { return QString::fromStdString(choices_.sizeFixed()); }
    void    setSteps(double steps);
    void    setGuidance(double guidance);
    void    setTuneOpen(bool open);

    QStringList sizes() const;
    int         size() const { return choices_.sizeIndex(); }
    QString     sizeText() const;
    double      steps() const { return choices_.steps(); }
    double      stepsMin() const { return choices_.stepsRange().min; }
    double      stepsMax() const { return choices_.stepsRange().max; }
    double      stepsStep() const { return choices_.stepsRange().step; }
    double      guidance() const { return static_cast<double>(choices_.guidance()); }
    double      guidanceMin() const { return choices_.guidanceRange().min; }
    double      guidanceMax() const { return choices_.guidanceRange().max; }
    double      guidanceStep() const { return choices_.guidanceRange().step; }
    bool        tuneOpen() const { return tuneOpen_; }
    QString     tuneText() const;

signals:
    void changed();

private:
    Session&           session_;
    create::RunChoices choices_;
    bool               tuneOpen_ = false;
};

}  // namespace window
