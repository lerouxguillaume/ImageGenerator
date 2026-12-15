#include "Tools.hpp"

namespace create {

void Toolbox::start(const std::string& image, imagesize::Size size) {
    edit_.begin(image, size);
    if (tool_ == Tool::Paint) edit_.startPainting();
}

void Toolbox::paint(const std::string& shown, imagesize::Size size) {
    if (tool_ == Tool::Paint) return;
    if (!edit_.active() && shown.empty()) return;
    tool_ = Tool::Paint;
    if (edit_.painted() || shown.empty()) edit_.startPainting();
    else start(shown, size);
}

void Toolbox::redraw(const std::string& shown, imagesize::Size size) { start(shown, size); }

void Toolbox::stop() {
    edit_.leave();
    tool_ = Tool::Select;
}

bool Toolbox::imageDeleted(const std::filesystem::path& deleted) {
    if (!edit_.imageDeleted(deleted)) return false;
    tool_ = Tool::Select;
    return true;
}

bool Toolbox::modelCannotEdit() {
    if (!edit_.modelCannotEdit()) return false;
    tool_ = Tool::Select;
    return true;
}

std::string Toolbox::runName() const {
    if (!edit_.active()) return "Generate";
    return tool_ == Tool::Paint || edit_.painted() ? "Redraw painted area" : "Redraw";
}

std::string Toolbox::whyNotRun() const {
    return tool_ == Tool::Paint && !edit_.painted() ? "Paint the area to redraw first." : "";
}

}  // namespace create
