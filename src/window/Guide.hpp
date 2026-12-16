#pragma once
// The guide of Create, for the pages: a picture read as a pose, edges or depth
// that the runs follow. A thin adapter over controlnet::CardState, which has
// the rules; it asks for the preview (GuidePreview) while Guide is in hand,
// and keeps the guide in the settings.
#include "GuidePreview.hpp"
#include "../detect/DetectorCatalog.hpp"
#include "../gallery/ImageMetadata.hpp"
#include "../notice/NoticeList.hpp"
#include "../size/ImageSize.hpp"

#include <QImage>
#include <QList>
#include <QObject>
#include <QString>
#include <QStringList>
#include <QTimer>
#include <QUrl>
#include <QtQml/qqmlregistration.h>

#include <functional>
#include <string>
#include <vector>

namespace window {

class Session;

class Guide : public QObject {
    Q_OBJECT
    QML_ELEMENT
    QML_UNCREATABLE("made by the window")

    // A run follows it; and what it is called then ("Guide: Pose").
    Q_PROPERTY(bool active READ active NOTIFY changed)
    Q_PROPERTY(QString chipText READ chipText NOTIFY changed)
    Q_PROPERTY(bool hasPicture READ hasPicture NOTIFY changed)
    Q_PROPERTY(QUrl picture READ picture NOTIFY changed)
    Q_PROPERTY(QString pictureName READ pictureName NOTIFY changed)
    // The folder a file chooser opens on.
    Q_PROPERTY(QUrl folder READ folder NOTIFY changed)
    // What is read in it, which are installed for the model, the one in use.
    Q_PROPERTY(QStringList kinds READ kinds NOTIFY changed)
    Q_PROPERTY(QList<bool> kindsThere READ kindsThere NOTIFY changed)
    Q_PROPERTY(int kind READ kind NOTIFY changed)
    // The ControlNets of that kind, the ways to read the picture, the
    // detectors of that way: each with the one in use.
    Q_PROPERTY(QStringList nets READ nets NOTIFY changed)
    Q_PROPERTY(int net READ net NOTIFY changed)
    Q_PROPERTY(QStringList ways READ ways NOTIFY changed)
    Q_PROPERTY(int way READ way NOTIFY changed)
    Q_PROPERTY(QString wayText READ wayText NOTIFY changed)
    Q_PROPERTY(QStringList detectors READ detectors NOTIFY changed)
    Q_PROPERTY(int detector READ detector NOTIFY changed)
    Q_PROPERTY(double strength READ strength WRITE setStrength NOTIFY changed)
    Q_PROPERTY(double strengthMin READ strengthMin CONSTANT)
    Q_PROPERTY(double strengthMax READ strengthMax CONSTANT)
    Q_PROPERTY(double strengthStep READ strengthStep CONSTANT)
    // How many edges are read; it counts for a photo's edges only.
    Q_PROPERTY(bool readsEdges READ readsEdges NOTIFY changed)
    Q_PROPERTY(double detail READ detail WRITE setDetail NOTIFY changed)
    Q_PROPERTY(double detailMin READ detailMin CONSTANT)
    Q_PROPERTY(double detailMax READ detailMax CONSTANT)
    Q_PROPERTY(double detailStep READ detailStep CONSTANT)
    // A strong guide with few steps gives a flat image: what to try; "" else.
    // Why no run can be asked for; "" when one can.
    Q_PROPERTY(QString whyNotRun READ whyNotRun NOTIFY changed)
    Q_PROPERTY(QString advice READ advice NOTIFY changed)
    // The picture as the model will read it, null when there is none; and in
    // words, what is being done or why there is none.
    Q_PROPERTY(QImage preview READ preview NOTIFY changed)
    Q_PROPERTY(QString previewText READ previewText NOTIFY changed)

public:
    using Raise = std::function<void(notice::Kind, const std::string& title, const std::string& text)>;

    Guide(Session& session, Raise raise, QObject* parent = nullptr);
    ~Guide() override;

    // Another model is selected: its family's ControlNets, or a guide on hold,
    // which a notice says.
    void readModel();
    // The folders were read again.
    void refill(const std::vector<controlnet::Entry>& nets);
    void refillDetectors(const std::vector<detect::DetectorInfo>& detectors);
    // What the preview goes by beside the guide: whether Guide is in hand, the
    // run's size and steps, and that a job runs.
    void setInHand(bool inHand);
    void setRun(imagesize::Size size, int steps);
    void setBusy(bool busy);

    // As the commands are asked; false: refused, and nothing changed.
    bool setPicture(const QString& file);
    void remove();
    // An image opened: the guide it was made with, its picture being `picture`.
    // `otherDetector`: its own is not installed, the first one reads it.
    void put(const gallery::GenerationRecord::Control& control, const std::string& picture, bool otherDetector);
    bool setKind(const QString& name);
    bool setNet(const QString& id);
    bool setWay(const QString& name);
    bool setDetector(const QString& id);
    void setStrength(double strength);
    void setDetail(double detail);
    Q_INVOKABLE QString kindNameAt(int index) const;
    Q_INVOKABLE QString netIdAt(int index) const;
    Q_INVOKABLE QString wayNameAt(int index) const;
    Q_INVOKABLE QString detectorIdAt(int index) const;

    const controlnet::CardState& card() const { return card_; }
    bool    installed() const { return !card_.nets().empty(); }
    // Why Guide cannot be taken, and why a run cannot be asked for; "" when it can.
    QString whyNot() const;
    QString whyNotRun() const { return QString::fromStdString(card_.whyNotRun(inHand_)); }

    bool        active() const { return card_.active(); }
    QString     chipText() const;
    bool        hasPicture() const { return !card_.image().empty(); }
    QUrl        picture() const;
    QString     pictureName() const;
    QUrl        folder() const;
    QStringList kinds() const;
    QList<bool> kindsThere() const;
    int         kind() const;
    QStringList nets() const;
    int         net() const;
    QStringList ways() const;
    int         way() const;
    QString     wayText() const;
    QStringList detectors() const;
    int         detector() const { return static_cast<int>(card_.detectorIndex()); }
    double      strength() const { return static_cast<double>(card_.strength()); }
    double      strengthMin() const { return controlnet::kStrengthRange.min; }
    double      strengthMax() const { return controlnet::kStrengthRange.max; }
    double      strengthStep() const { return controlnet::kStrengthRange.step; }
    bool        readsEdges() const { return card_.method() == controlnet::ImageMethod::Canny; }
    double      detail() const { return static_cast<double>(card_.edgeDetail()); }
    double      detailMin() const { return controlnet::kDetailRange.min; }
    double      detailMax() const { return controlnet::kDetailRange.max; }
    double      detailStep() const { return controlnet::kDetailRange.step; }
    QString     advice() const { return QString::fromStdString(controlnet::fewStepsNote(steps_, card_.strength())); }
    QImage      preview() const {
        return card_.picture() == controlnet::CardState::Picture::None ? QImage() : preview_;
    }
    QString     previewText() const;

signals:
    void changed();

private:
    // Something of it changed: the preview asked again when it goes by it, the
    // settings written a little later (a drag of a slider is many changes).
    void touched();
    void askPreview();
    void take(const GuidePreview::Result& made);
    void save();

    Session&              session_;
    Raise                 raise_;
    controlnet::CardState card_;
    bool                  inHand_ = false;
    bool                  busy_   = false;
    imagesize::Size       size_;
    int                   steps_  = 0;
    QImage                preview_;
    QTimer                saving_;
    GuidePreview          maker_;   // last: its thread ends before what it tells is gone
};

}  // namespace window
