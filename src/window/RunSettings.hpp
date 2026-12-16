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

#include <cstdint>
#include <optional>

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
    // The width of what a run makes over its height.
    Q_PROPERTY(double shape READ shape NOTIFY changed)

    Q_PROPERTY(double steps READ steps WRITE setSteps NOTIFY changed)
    Q_PROPERTY(double stepsMin READ stepsMin NOTIFY changed)
    Q_PROPERTY(double stepsMax READ stepsMax NOTIFY changed)
    Q_PROPERTY(double stepsStep READ stepsStep NOTIFY changed)
    Q_PROPERTY(double guidance READ guidance WRITE setGuidance NOTIFY changed)
    Q_PROPERTY(double guidanceMin READ guidanceMin NOTIFY changed)
    Q_PROPERTY(double guidanceMax READ guidanceMax NOTIFY changed)
    Q_PROPERTY(double guidanceStep READ guidanceStep NOTIFY changed)
    // Each image of a run is sharpened as it is made.
    Q_PROPERTY(bool sharpens READ sharpens NOTIFY changed)
    // How many images a run makes, the most it can, how many counts are chosen
    // with a click (the others are typed), and the tick of their
    // sheet, which counts from two images on.
    Q_PROPERTY(int images READ images NOTIFY changed)
    Q_PROPERTY(int imagesMost READ imagesMost CONSTANT)
    Q_PROPERTY(int imagesListed READ imagesListed CONSTANT)
    Q_PROPERTY(bool sheet READ sheet NOTIFY changed)
    // Every run has the same seed; and which, "" for a new one each time.
    Q_PROPERTY(bool seedLocked READ seedLocked NOTIFY changed)
    Q_PROPERTY(QString seed READ seed NOTIFY changed)
    // What the opened image gives that has no control here, in words, each with
    // its cross.
    Q_PROPERTY(QStringList given READ given NOTIFY changed)
    // Fine-tune is open; and its values in a few words, for when it is not.
    Q_PROPERTY(bool tuneOpen READ tuneOpen NOTIFY changed)
    Q_PROPERTY(QString tuneText READ tuneText NOTIFY changed)

public:
    explicit RunSettings(Session& session, QObject* parent = nullptr);

    create::Run run() const { return choices_.run(); }
    double      shape() const {
        const imagesize::Size size = run().size;
        return size.h > 0 ? static_cast<double>(size.w) / size.h : 1.0;
    }
    // Another model is selected in the session.
    void readModel();

    // By its name. False: not one of the sizes, or the model has only one.
    bool    setSize(const QString& name);
    QString sharpenFixed() const { return QString::fromStdString(choices_.sharpenFixed()); }
    QString sizeFixed() const { return QString::fromStdString(choices_.sizeFixed()); }
    void    setSteps(double steps);
    void    setGuidance(double guidance);
    void    setTuneOpen(bool open);
    // False: the model has one size.
    bool    setSharpens(bool sharpens);
    // As typed ("3"). False: not a count it can make.
    bool    setImages(const QString& count);
    void    setSheet(bool sheet);
    QString imagesFixed() const { return QString::fromStdString(choices_.imagesFixed()); }
    // The size of the image to redraw and the sides it is extended by; none:
    // the runs start from nothing.
    void    setSource(std::optional<imagesize::Size> source, const outpaint::Sides& extend);
    void    open(const create::Opened& image);
    // As create.dropgiven is asked. False: the image gives no such thing.
    bool    dropGiven(const QString& id);
    Q_INVOKABLE QString givenIdAt(int index) const;
    // The seed of an image for every run; none: a new one for each.
    void    lockSeed(std::optional<std::int64_t> seed);
    // As typed; empty: a new one for each. What is no seed changes nothing,
    // and the field shows what is kept.
    Q_INVOKABLE void setSeed(const QString& typed);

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
    bool        sharpens() const { return choices_.sharpens(); }
    int         images() const { return choices_.images(); }
    int         imagesMost() const { return create::kMaxImages; }
    int         imagesListed() const { return create::kImagesListed; }
    bool        sheet() const { return choices_.sheetTicked(); }
    bool        seedLocked() const { return choices_.seedLocked(); }
    QString     seed() const { return QString::fromStdString(choices_.seedText()); }
    QStringList given() const;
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
