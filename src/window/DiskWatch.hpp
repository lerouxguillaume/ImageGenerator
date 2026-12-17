#pragma once
// The lists read from folders, kept in step with the disk while the window is
// open: a thin adapter over catalogs::Watcher, which has the rules (when each
// list is read again). Asked by a timer: nothing tells of a change in a
// folder that may be on a network. No page sees it: who shows a list is told.
// The first read is on the window's thread, before the window is shown: what
// needs a list from the first frame has it (an image opened in Create, its
// upscaler and its guide installed). Every look after it is on a thread of its
// own (a LoRA list on a share took 150 to 280 ms, QA pass 43's logs): the
// Watcher is that thread's alone from then on, and what it read again comes
// back as copies, which the getters give.
#include "../catalogs/CatalogWatcher.hpp"

#include <QObject>
#include <QThreadPool>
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

    const lora_catalog::Catalog&              loras() const { return loras_; }
    const std::vector<upscale::UpscalerInfo>& upscalers() const { return upscalers_; }
    const std::vector<controlnet::Entry>&     controlNets() const { return controlNets_; }
    const std::vector<detect::DetectorInfo>&  detectors() const { return detectors_; }

signals:
    void modelsChanged();   // the list's file: to be read again by its owner
    void lorasChanged();
    void upscalersChanged();
    void controlNetsChanged();
    void detectorsChanged();

private:
    // What a look read again: which lists, and those lists.
    struct Read {
        catalogs::Changed                  changed;
        lora_catalog::Catalog              loras;
        std::vector<upscale::UpscalerInfo> upscalers;
        std::vector<controlnet::Entry>     controlNets;
        std::vector<detect::DetectorInfo>  detectors;
    };
    // The folders of the settings, as they are now, for a look.
    catalogs::Folders folders() const;
    // A look on the Watcher (`all`: every list read again), its logs; on the
    // window's thread for the first, on reader_'s after it.
    static Read lookAt(catalogs::Watcher& watcher, const catalogs::Folders& folders, bool all);
    // The next look on reader_; none while one is running (a tick then is
    // skipped, a lookNow waits for its end).
    void lookAway(bool all);
    void take(Read read);

    Session&                           session_;
    catalogs::Watcher                  watcher_;   // reader_'s after start()
    lora_catalog::Catalog              loras_;
    std::vector<upscale::UpscalerInfo> upscalers_;
    std::vector<controlnet::Entry>     controlNets_;
    std::vector<detect::DetectorInfo>  detectors_;
    QTimer                             timer_;
    bool                               looking_ = false;
    bool                               allNext_ = false;   // a lookNow came during a look
    QThreadPool                        reader_;   // last: its end waits for a look that goes on
};

}  // namespace window
