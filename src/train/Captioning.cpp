#include "Captioning.hpp"
#include "TrainScreen.hpp"

namespace train {

std::size_t firstToCaption(const Dataset& dataset) {
    if (dataset.images.empty()) return kNoCell;
    for (std::size_t i = 0; i < dataset.images.size(); ++i)
        if (!dataset.images[i].hasCaption()) return i;
    return 0;
}

std::string positionLine(std::size_t index, std::size_t count) {
    return std::to_string(index + 1) + " of " + std::to_string(count);
}

bool Captioning::open(const Dataset& dataset, std::size_t index) {
    if (index >= dataset.images.size()) return false;
    const DatasetImage& image = dataset.images[index];
    open_   = true;
    index_  = index;
    name_   = image.name;
    onDisk_ = image.caption;
    typed_  = image.caption;
    return true;
}

void Captioning::close() {
    open_ = false;
    index_ = 0;
    name_.clear();
    onDisk_.clear();
    typed_.clear();
}

bool Captioning::changed() const { return open_ && captionFromText(typed_) != onDisk_; }

std::string Captioning::toWrite() const { return captionFromText(typed_); }

void Captioning::written() { onDisk_ = captionFromText(typed_); }

bool Captioning::restore() {
    if (!open_ || typed_ == onDisk_) return false;
    typed_ = onDisk_;
    return true;
}

bool Captioning::follow(const Dataset& dataset) {
    if (!open_) return false;
    const bool typedOver = changed();
    for (std::size_t i = 0; i < dataset.images.size(); ++i) {
        if (dataset.images[i].name != name_) continue;
        index_ = i;
        if (dataset.images[i].caption != onDisk_) {
            onDisk_ = dataset.images[i].caption;
            if (!typedOver) typed_ = onDisk_;
        }
        return true;
    }
    close();
    return false;
}

std::size_t Captioning::previous(const Dataset& dataset) const {
    return open_ && index_ > 0 && index_ <= dataset.images.size() ? index_ - 1 : kNoCell;
}

std::size_t Captioning::next(const Dataset& dataset) const {
    return open_ && index_ + 1 < dataset.images.size() ? index_ + 1 : kNoCell;
}

std::size_t Captioning::nextWithout(const Dataset& dataset) const {
    return open_ ? nextWithoutCaption(dataset, index_) : kNoCell;
}

} // namespace train
