#include "ImageStrip.hpp"

#include <algorithm>
#include <iterator>

namespace create {
namespace {

int indexOf(const std::vector<std::string>& files, const std::string& file) {
    const auto at = std::find(files.begin(), files.end(), file);
    return at == files.end() ? -1 : static_cast<int>(std::distance(files.begin(), at));
}

}  // namespace

int ImageStrip::shownIndex() const { return indexOf(files_, shown_); }

void ImageStrip::start(const std::string& source, bool watched) {
    running_  = true;
    watching_ = watched;
    source_   = source;
    if (watched && !source.empty()) shown_ = source;
}

void ImageStrip::runStarted(const std::string& source) { start(source, true); }

void ImageStrip::nextStarted(const std::string& source) { start(source, followed_); }

bool ImageStrip::wrote(const std::string& file) {
    if (file.empty() || indexOf(files_, file) >= 0) return false;
    files_.insert(files_.begin(), file);
    return true;
}

void ImageStrip::runEnded(const std::string& left) {
    followed_ = watching();
    if (followed_ && !left.empty()) shown_ = left;
    running_ = watching_ = false;
    source_.clear();
}

bool ImageStrip::watch() {
    watching_ = running_;
    if (watching_ && !source_.empty()) shown_ = source_;
    return running_;
}

bool ImageStrip::pick(const std::string& file) {
    if (indexOf(files_, file) < 0) return false;
    showOther(file);
    return true;
}

void ImageStrip::showOther(const std::string& file) {
    shown_    = file;
    watching_ = false;
}

void ImageStrip::removed(const std::vector<std::string>& files) {
    ++group_;
    for (const std::string& file : files) remove(file);
}

void ImageStrip::remove(const std::string& file) {
    const int index = indexOf(files_, file);
    gone_.push_back({file, index, file == shown_, group_});
    if (file == source_) source_.clear();
    if (index >= 0) files_.erase(files_.begin() + index);
    if (shown_ != file) return;
    if (files_.empty()) {
        shown_.clear();
        return;
    }
    // One that was not in the strip leaves the view to the newest.
    const auto next = std::min(static_cast<std::size_t>(std::max(index, 0)), files_.size() - 1);
    shown_ = files_[next];
}

void ImageStrip::restored(const std::string& file) {
    bool       show = true;
    const auto was  = std::find_if(gone_.rbegin(), gone_.rend(), [&](const Gone& g) { return g.file == file; });
    if (was != gone_.rend()) {
        if (was->index >= 0 && indexOf(files_, file) < 0)
            files_.insert(files_.begin() + std::min(was->index, static_cast<int>(files_.size())), file);
        show = was->shown;
        gone_.erase(std::next(was).base());
    }
    if (show) showOther(file);
}

std::vector<std::string> ImageStrip::goneLast() const {
    std::vector<std::string> out;
    for (const Gone& g : gone_)
        if (g.group == gone_.back().group) out.push_back(g.file);
    return out;
}

void ImageStrip::forget(const std::string& file) {
    const auto was = std::find_if(gone_.rbegin(), gone_.rend(), [&](const Gone& g) { return g.file == file; });
    if (was != gone_.rend()) gone_.erase(std::next(was).base());
}

std::vector<std::string> ImageStrip::gone() const {
    std::vector<std::string> out;
    out.reserve(gone_.size());
    for (const Gone& g : gone_) out.push_back(g.file);
    return out;
}

}  // namespace create
