#pragma once
// The LoRAs of Create, for the pages: those in use with their strengths, and
// those that can be added. A thin adapter over lora_catalog::Picks, which has
// the rules. A LoRA is named by its file name, as in a record or a training.
#include "../lora/LoraPicks.hpp"

#include <QList>
#include <QObject>
#include <QString>
#include <QStringList>
#include <QtQml/qqmlregistration.h>

#include <cstddef>
#include <vector>

namespace window {

class Session;

class LoraChoice : public QObject {
    Q_OBJECT
    QML_ELEMENT
    QML_UNCREATABLE("made by the window")

    // Those in use, by name, and beside it their strengths: a strength that
    // moves does not make the list again (a slider is being dragged on it).
    Q_PROPERTY(QStringList used READ used NOTIFY listChanged)
    Q_PROPERTY(QList<double> strengths READ strengths NOTIFY strengthsChanged)
    // Those of the model's family that are not in use.
    Q_PROPERTY(QStringList offered READ offered NOTIFY listChanged)
    Q_PROPERTY(QStringList offeredNotes READ offeredNotes NOTIFY listChanged)
    // Why none can be added; "" when one can.
    Q_PROPERTY(QString whyNot READ whyNot NOTIFY listChanged)
    Q_PROPERTY(double strengthMin READ strengthMin CONSTANT)
    Q_PROPERTY(double strengthMax READ strengthMax CONSTANT)
    Q_PROPERTY(double strengthStep READ strengthStep CONSTANT)
    Q_PROPERTY(double strengthBelow READ strengthBelow CONSTANT)

public:
    explicit LoraChoice(Session& session, QObject* parent = nullptr);

    // Another model is selected in the session.
    void readModel();
    // The folder was read again.
    void refill(const lora_catalog::Catalog& catalog);

    std::vector<LoraEntry> forRun() const { return picks_.forRun(); }
    // Every file of the folder, of any family.
    std::vector<std::string> files() const { return picks_.files(); }

    // The file name of a row of `used` or of `offered`, which the commands take.
    Q_INVOKABLE QString usedFile(int row) const;
    Q_INVOKABLE QString offeredFile(int row) const;
    // The words a LoRA in use is called with, and what they are.
    Q_INVOKABLE QStringList words(int row) const;
    Q_INVOKABLE QString     wordsNote(int row) const;
    // The user's own slider.
    Q_INVOKABLE void setStrength(int row, double strength);

    // False: no such LoRA for this model, or it is in use already (add), or
    // is not (drop, setStrengthAsked).
    bool add(const QString& file);
    bool drop(const QString& file);
    // An image opened: its LoRAs in place of those in use, by their row in
    // files().
    void put(const std::vector<lora_catalog::Picks::Pick>& picks);
    // "FILE=0.8".
    bool setStrengthAsked(const QString& asked);

    QStringList   used() const;
    QList<double> strengths() const;
    QStringList   offered() const;
    QStringList   offeredNotes() const;
    QString       whyNot() const;
    static double strengthMin() { return lora_catalog::kStrengths.min; }
    static double strengthMax() { return lora_catalog::kStrengths.max; }
    static double strengthStep() { return lora_catalog::kStrengths.step; }
    static double strengthBelow() { return lora_catalog::kStrengths.below; }

signals:
    void listChanged();
    void strengthsChanged();

private:
    // Reads the two lists' rows from the picks, then tells the pages.
    void sort();
    bool toggle(const QString& file, bool ticked);

    Session&                 session_;
    lora_catalog::Picks      picks_;
    std::vector<std::size_t> used_;      // rows of the picks
    std::vector<std::size_t> offered_;
};

}  // namespace window
