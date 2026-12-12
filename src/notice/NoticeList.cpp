#include "NoticeList.hpp"

#include <cstddef>
#include <utility>

namespace notice {

int List::post(Kind kind, std::string title, std::string text, Clock::time_point now) {
    for (std::size_t i = 0; i < notices_.size(); ++i) {
        const Notice& n = notices_[i];
        if (n.kind == kind && n.title == title && n.text == text) {
            leavesAt_[i] = now + kDoneStays;
            return n.id;
        }
    }
    notices_.push_back({++lastId_, kind, std::move(title), std::move(text)});
    leavesAt_.push_back(now + kDoneStays);
    return lastId_;
}

bool List::close(int id) {
    for (std::size_t i = 0; i < notices_.size(); ++i) {
        if (notices_[i].id != id) continue;
        notices_.erase(notices_.begin() + static_cast<std::ptrdiff_t>(i));
        leavesAt_.erase(leavesAt_.begin() + static_cast<std::ptrdiff_t>(i));
        return true;
    }
    return false;
}

bool List::expire(Clock::time_point now) {
    bool left = false;
    for (std::size_t i = notices_.size(); i-- > 0;) {
        if (notices_[i].kind != Kind::Done || leavesAt_[i] > now) continue;
        notices_.erase(notices_.begin() + static_cast<std::ptrdiff_t>(i));
        leavesAt_.erase(leavesAt_.begin() + static_cast<std::ptrdiff_t>(i));
        left = true;
    }
    return left;
}

std::optional<List::Clock::time_point> List::nextExpiry() const {
    std::optional<Clock::time_point> next;
    for (std::size_t i = 0; i < notices_.size(); ++i)
        if (notices_[i].kind == Kind::Done && (!next || leavesAt_[i] < *next)) next = leavesAt_[i];
    return next;
}

}  // namespace notice
