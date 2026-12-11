#pragma once
// A fixed pool of worker threads running keyed jobs in submission order, with
// the results collected for the owner to poll. Header-only and free of SFML /
// app state, so domain_tests covers it directly.
//
// Used for gallery thumbnails: one std::async per image started as many threads
// (and full-size decodes) as there are images, and destroying those futures on
// the next refresh blocked the UI thread until every decode had finished.
#include "../managers/Logger.hpp"

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace gallery {

template <class Key, class Result>
class WorkQueue {
public:
    using Job = std::function<Result()>;

    // `logTag`: what the log puts on the lines its workers write ("thumbs");
    // empty: none.
    explicit WorkQueue(unsigned workers, const std::string& logTag = {}) {
        workers = std::max(1u, workers);
        threads_.reserve(workers);
        for (unsigned i = 0; i < workers; ++i)
            threads_.emplace_back([this, logTag] {
                const std::optional<Logger::ThreadTag> named =
                    logTag.empty() ? std::nullopt : std::optional<Logger::ThreadTag>(std::in_place, logTag);
                run();
            });
    }

    // Queued jobs are dropped; only the jobs already running are waited for
    // (at most one per worker).
    ~WorkQueue() {
        {
            std::lock_guard lk(mutex_);
            stopping_ = true;
            queue_.clear();
        }
        wake_.notify_all();
        for (auto& t : threads_) t.join();
    }

    WorkQueue(const WorkQueue&)            = delete;
    WorkQueue& operator=(const WorkQueue&) = delete;

    void submit(Key key, Job job) {
        {
            std::lock_guard lk(mutex_);
            queue_.push_back({std::move(key), std::move(job)});
        }
        wake_.notify_one();
    }

    // Drop every job that has not started and every result not yet taken.
    // Never blocks. A job already running still finishes and delivers its
    // result later, so the owner must tolerate results it no longer wants.
    void clear() {
        std::lock_guard lk(mutex_);
        queue_.clear();
        results_.clear();
    }

    // Results finished since the last call, in completion order. Never blocks.
    std::vector<std::pair<Key, Result>> takeResults() {
        std::lock_guard lk(mutex_);
        return std::exchange(results_, {});
    }

    // Jobs queued or running.
    std::size_t pending() const {
        std::lock_guard lk(mutex_);
        return queue_.size() + running_;
    }

    unsigned workerCount() const { return static_cast<unsigned>(threads_.size()); }

private:
    struct Entry { Key key; Job job; };

    void run() {
        for (;;) {
            Entry entry;
            {
                std::unique_lock lk(mutex_);
                wake_.wait(lk, [this] { return stopping_ || !queue_.empty(); });
                if (stopping_) return;
                entry = std::move(queue_.front());
                queue_.pop_front();
                ++running_;
            }
            // A throwing job delivers no result; it must not take the pool down.
            bool ok = false;
            Result result{};
            try {
                result = entry.job();
                ok = true;
            } catch (...) {}   // NOLINT(bugprone-empty-catch): a job that throws is a job that failed (ok stays false)
            std::lock_guard lk(mutex_);
            --running_;
            if (ok && !stopping_) results_.emplace_back(std::move(entry.key), std::move(result));
        }
    }

    mutable std::mutex                   mutex_;
    std::condition_variable              wake_;
    std::deque<Entry>                    queue_;
    std::vector<std::pair<Key, Result>>  results_;
    std::size_t                          running_  = 0;
    bool                                 stopping_ = false;
    std::vector<std::thread>             threads_;
};

} // namespace gallery
