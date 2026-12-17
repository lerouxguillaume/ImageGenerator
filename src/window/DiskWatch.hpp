#pragma once
// The lists read from folders, kept in step with the disk while the window is
// open: a thin adapter over catalogs::Watcher, which has the rules (when each
// list is read again). Asked by a timer: nothing tells of a change in a
// folder that may be on a network. No page sees it: who shows a list is told.
// The reads are on the window's thread (roadmap_ui.md: a worker at step 7).
#include "../catalogs/CatalogWatcher.hpp"

#include <QObject>
#include <QTimer>

#include <vector>

namespace window {

class Session;

class DiskWatch : public QObject {
    Q_OBJECT

public:
    explicit DiskWatch(Session& session, QObject* parent = nullptr);

    // The first read, once who shows a list is connected. The model list is
    // the Session's, read before: it is not said to have changed.
    void start();
    // A folder of the settings is another one: every list is read again now,
    // not at the next tick.
    void lookNow();

    const lora_catalog::Catalog&              loras() const { return watcher_.loras(); }
    const std::vector<upscale::UpscalerInfo>& upscalers() const { return watcher_.upscalers(); }
    const std::vector<controlnet::Entry>&     controlNets() const { return watcher_.controlNets(); }
    const std::vector<detect::DetectorInfo>&  detectors() const { return watcher_.detectors().detectors; }

signals:
    void modelsChanged();   // the list's file: to be read again by its owner
    void lorasChanged();
    void upscalersChanged();
    void controlNetsChanged();
    void detectorsChanged();

private:
    catalogs::Changed look();
    void              tell(const catalogs::Changed& changed);

    Session&          session_;
    catalogs::Watcher watcher_;
    QTimer            timer_;
};

}  // namespace window
