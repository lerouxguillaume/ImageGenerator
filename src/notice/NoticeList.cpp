#include "NoticeList.hpp"

#include <algorithm>
#include <cstddef>
#include <vector>
#include <utility>

namespace notice {

namespace {

std::chrono::seconds staysFor(const Action& action) {
    return action.command.empty() ? List::kDoneStays : List::kActionStays;
}

}  // namespace

int List::post(Kind kind, std::string title, std::string text, Clock::time_point now, Wall::time_point at,
               Action action) {
    for (std::size_t i = 0; i < notices_.size(); ++i) {
        const Notice& n = notices_[i];
        if (n.kind == kind && n.title == title && n.text == text && n.action == action) {
            leavesAt_[i] = now + staysFor(action);
            keep(n, at);
            return n.id;
        }
    }
    notices_.push_back({++lastId_, kind, std::move(title), std::move(text), std::move(action)});
    leavesAt_.push_back(now + staysFor(notices_.back().action));
    keep(notices_.back(), at);
    return lastId_;
}

void List::keep(const Notice& notice, Wall::time_point at) {
    std::erase_if(kept_, [&](const Kept& k) { return k.id == notice.id; });
    for (Kept& k : kept_)
        if (k.action == notice.action) k.action = {};
    kept_.push_back({notice.id, notice.kind, notice.title, notice.text, at, false, notice.action});
    if (kept_.size() > kKeptMax) kept_.erase(kept_.begin());
}

int List::unseenErrors() const {
    int count = 0;
    for (const Kept& k : kept_)
        if (k.kind == Kind::Error && !k.seen) ++count;
    return count;
}

bool List::markSeen() {
    bool changed = false;
    for (Kept& k : kept_) {
        changed = changed || !k.seen;
        k.seen  = true;
    }
    return changed;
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

void List::hold(bool held, Clock::time_point now) {
    if (held_ && !held)
        for (Clock::time_point& at : leavesAt_) at = std::max(at, now + kAfterHold);
    held_ = held;
}

bool List::expire(Clock::time_point now) {
    if (held_) return false;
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
    if (held_) return std::nullopt;
    std::optional<Clock::time_point> next;
    for (std::size_t i = 0; i < notices_.size(); ++i)
        if (notices_[i].kind == Kind::Done && (!next || leavesAt_[i] < *next)) next = leavesAt_[i];
    return next;
}

}  // namespace notice
