#include "Tools.hpp"

namespace create {

void Toolbox::start(const std::string& image, imagesize::Size size) {
    edit_.begin(image, size);
    if (tool_ == Tool::Paint) edit_.startPainting();
}

void Toolbox::take(Tool tool, const std::string& shown, imagesize::Size size) {
    if (tool_ == tool) return;
    if (!edit_.active() && shown.empty()) return;
    if (!edit_.active()) took_ = true;
    tool_ = tool;
    const bool worked = edit_.painted() || edit_.extend().any();
    if (!worked && !shown.empty()) start(shown, size);
    else if (tool == Tool::Paint) edit_.startPainting();
}

void Toolbox::leaveFor(Tool tool) {
    if ((tool_ == Tool::Paint || tool_ == Tool::Extend) && took_ && !edit_.painted() && !edit_.extend().any())
        edit_.leave();
    tool_ = tool;
}

void Toolbox::paint(const std::string& shown, imagesize::Size size) { take(Tool::Paint, shown, size); }

void Toolbox::extend(const std::string& shown, imagesize::Size size) { take(Tool::Extend, shown, size); }

void Toolbox::redraw(const std::string& shown, imagesize::Size size) {
    took_ = false;
    start(shown, size);
}

void Toolbox::stop() {
    edit_.leave();
    dropTool();
}

bool Toolbox::imageDeleted(const std::filesystem::path& deleted) {
    if (!edit_.imageDeleted(deleted)) return false;
    dropTool();
    return true;
}

bool Toolbox::modelCannotEdit() {
    if (!edit_.modelCannotEdit()) return false;
    dropTool();
    return true;
}

bool Toolbox::modelCannotExtend() {
    const bool had = tool_ == Tool::Extend || edit_.extend().any();
    edit_.clearExtend();
    if (tool_ == Tool::Extend) tool_ = Tool::None;
    return had;
}

bool Toolbox::lookAtImage() {
    if (tool_ != Tool::Guide) return false;
    tool_ = Tool::None;
    return true;
}

bool Toolbox::beginStroke(const std::string& shown, imagesize::Size size, bool erases) {
    if (!paintsOn(shown)) return false;
    if (shown != edit_.source()) {
        if (erases) return false;
        edit_.goOn(shown, size);
    }
    edit_.mask().beginStroke();
    return true;
}

std::string Toolbox::runName() const {
    if (!edit_.active()) return "Generate";
    if (tool_ == Tool::Extend || edit_.extend().any()) return "Extend";
    return tool_ == Tool::Paint || edit_.painted() ? "Redraw painted area" : "Redraw";
}

std::string Toolbox::whyNotRun(ModelType family) const {
    const outpaint::Sides& sides = edit_.extend();
    if (sides.any()) {
        const imagesize::Size source = edit_.sourceSize();
        return outpaint::plan(source.w, source.h, sides, family).added.any()
                   ? "" : "The image is already as large as this model takes.";
    }
    if (tool_ == Tool::Extend) return "Choose a side to extend first.";
    return tool_ == Tool::Paint && !edit_.painted() ? "Paint the area to redraw first." : "";
}

}  // namespace create
