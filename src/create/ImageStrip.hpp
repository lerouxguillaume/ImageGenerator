#pragma once
// The images made since the app was opened, as Create's strip shows them, and
// which image Create shows. Headless: the window only draws it
// (window::ShownImage); no file is read or removed here.
//
//  - The newest is first. An image joins when it is written, during its run.
//  - The view follows a run from its start: its image forming, then the file
//    it leaves. Who picks another image meanwhile is left on it, until they
//    come back to the run (watch()). A run that starts by itself after
//    another (the waiting line) takes the view only from the one before.
//  - A run made from an image (an upscale, faces fixed) shows that image while
//    it goes on.
//  - An image dropped on the window is shown without joining.
#include <cstddef>
#include <string>
#include <vector>

namespace create {

class ImageStrip {
public:
    const std::vector<std::string>& files() const { return files_; }
    // The image shown, "" for none; it can be one that is not in the strip.
    const std::string& shown() const { return shown_; }
    // Where it is in the strip, -1 when it is not.
    int  shownIndex() const;
    // A run goes on; and the view is on it.
    bool running() const { return running_; }
    bool watching() const { return running_ && watching_; }
    const std::string& source() const { return source_; }

    // `source`: the image the run is made from, "" for none.
    void runStarted(const std::string& source = {});
    // The same, for one that nobody pressed for just now: the view goes on to
    // it when it was on the run that ended last.
    void nextStarted(const std::string& source = {});
    // False: it is there already.
    bool wrote(const std::string& file);
    // `left`: the file the run leaves to see, "" for none. Shown when the
    // view is still on the run.
    void runEnded(const std::string& left);
    // False: no run goes on.
    bool watch();

    // One of the strip. False: it is not.
    bool pick(const std::string& file);
    // Any image.
    void showOther(const std::string& file);

    // The file is gone (deleted): when it was shown, the one after it in the
    // strip is, else the one before.
    void removed(const std::string& file) { removed(std::vector<std::string>{file}); }
    // Several deleted at once: one Undo brings them all back.
    void removed(const std::vector<std::string>& files);
    // It is back: at its place, and shown when it was as it went (one deleted
    // in the Library leaves the view of Create alone).
    void restored(const std::string& file);
    // The files removed and not restored, the last one last: what Undo can
    // bring back.
    std::vector<std::string> gone() const;
    // Those of the last deletion. They are brought back the last one first,
    // each at the place it had.
    std::vector<std::string> goneLast() const;
    // One of them cannot come back: Undo goes on to the others.
    void forget(const std::string& file);

private:
    void start(const std::string& source, bool watched);
    void remove(const std::string& file);

    struct Gone {
        std::string file;
        int         index = -1;   // -1: it was not in the strip
        bool        shown = false;
        int         group = 0;    // which deletion it went in
    };

    std::vector<std::string> files_;
    std::vector<Gone>        gone_;
    int                      group_ = 0;
    std::string              shown_;
    std::string              source_;   // of the run that goes on
    bool                     running_  = false;
    bool                     watching_ = false;
    bool                     followed_ = false;   // the run that ended last, to its end
};

}  // namespace create
