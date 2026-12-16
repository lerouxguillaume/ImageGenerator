#include "View.hpp"

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <utility>

namespace library {

int rowOf(const std::string& name, const View::Images& images) {
    const auto at = std::find_if(images.begin(), images.end(),
                                 [&name](const gallery::ImageEntry& image) { return image.filename == name; });
    return at == images.end() ? -1 : static_cast<int>(std::distance(images.begin(), at));
}

void View::select(const std::string& name, const Images& images) {
    name_ = name;
    row_  = rowOf(name, images);
}

void View::open(const std::string& name, const Images& images) {
    select(name, images);
    large_ = !name.empty();
}

bool View::step(gallery::Step step, int cols, const Images& images) {
    const int to = gallery::moveSelection(row_, static_cast<int>(images.size()), cols, step);
    if (to < 0 || to == row_) return false;
    row_  = to;
    name_ = images[static_cast<std::size_t>(to)].filename;
    return true;
}

bool View::move(const std::string& key, int cols, const Images& images) {
    using gallery::Step;
    const std::pair<const char*, Step> keys[] = {{"left", Step::Previous}, {"right", Step::Next},
                                                 {"up", Step::RowUp},      {"down", Step::RowDown},
                                                 {"home", Step::First},    {"end", Step::Last}};
    for (const auto& [name, step] : keys)
        if (key == name) return this->step(row_ < 0 ? Step::First : step, cols, images);
    return false;
}

void View::follow(const Images& images, bool read) {
    if (name_.empty()) return;
    if (const int now = rowOf(name_, images); now >= 0) {
        row_ = now;
        return;
    }
    if (row_ < 0 && !read) return;
    if (row_ < 0 || images.empty()) {
        *this = View();
        return;
    }
    row_  = std::min(row_, static_cast<int>(images.size()) - 1);
    name_ = images[static_cast<std::size_t>(row_)].filename;
}

}  // namespace library
