#pragma once
// The upscaler of Create and how many times it enlarges, for the pages: a
// thin adapter over upscale::select and upscale::Factor. The upscaler chosen
// is kept in the settings (upscalerId), the factor until the app closes.
#include "../upscale/UpscaleFactor.hpp"

#include <QObject>
#include <QString>
#include <QStringList>
#include <QtQml/qqmlregistration.h>

#include <string>
#include <vector>

namespace window {

class Session;

class UpscaleChoice : public QObject {
    Q_OBJECT
    QML_ELEMENT
    QML_UNCREATABLE("made by the window")

    // Those of the folder: names, what each is good at, which one is in use.
    Q_PROPERTY(QStringList names READ names NOTIFY changed)
    Q_PROPERTY(QStringList notes READ notes NOTIFY changed)
    Q_PROPERTY(int current READ current NOTIFY changed)
    // "×2", "×4": those it offers, and the one in use.
    Q_PROPERTY(QStringList factors READ factors NOTIFY changed)
    Q_PROPERTY(int factorAt READ factorAt NOTIFY changed)
    // "Upscale ×2 · Real-ESRGAN x4plus".
    Q_PROPERTY(QString said READ said NOTIFY changed)

public:
    explicit UpscaleChoice(Session& session, QObject* parent = nullptr);

    // The folder was read again.
    void refill(const std::vector<upscale::UpscalerInfo>& list);

    // False: that one is not there, or is not offered.
    bool choose(const std::string& id);
    bool setFactor(int factor);

    // Why nothing can be enlarged; "" when it can.
    QString whyNot() const;
    // The one in use, null when there is none; and its factor.
    const upscale::UpscalerInfo* upscaler() const;
    int                          factor() const;

    QStringList names() const;
    QStringList notes() const;
    int         current() const;
    QStringList factors() const;
    int         factorAt() const;
    QString     said() const;

    // What create.upscaler and create.upscalefactor are asked with.
    Q_INVOKABLE QString idAt(int row) const;
    Q_INVOKABLE QString factorValueAt(int at) const;

signals:
    void changed();

private:
    Session&                           session_;
    std::vector<upscale::UpscalerInfo> list_;
    upscale::Factor                    factor_;
};

}  // namespace window
