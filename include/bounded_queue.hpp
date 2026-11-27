#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>

namespace traffic {

template <typename T>
class BoundedQueue {
public:
    explicit BoundedQueue(std::size_t max_size)
        : max_size_(max_size) {
        if (max_size_ == 0) {
            throw std::invalid_argument(
                "BoundedQueue max_size must be greater than zero"
            );
        }
    }

    // Low-latency real-time policy (for live RTSP streams):
    // drops the oldest frame when the queue is full.
    void push_drop_oldest(T item) {
        {
            std::lock_guard<std::mutex> lock(mutex_);

            if (closed_) {
                return;
            }

            if (queue_.size() >= max_size_) {
                queue_.pop_front();
                ++dropped_count_;
            }

            queue_.push_back(std::move(item));
        }

        cv_not_empty_.notify_one();
    }

    // Lossless offline policy (for local video files):
    // blocks the producer until space becomes available.
    void push_blocking(T item) {
        std::unique_lock<std::mutex> lock(mutex_);

        cv_not_full_.wait(lock, [this] {
            return queue_.size() < max_size_ || closed_;
        });

        if (closed_) {
            return;
        }

        queue_.push_back(std::move(item));

        lock.unlock();
        cv_not_empty_.notify_one();
    }

    std::optional<T> pop() {
        std::unique_lock<std::mutex> lock(mutex_);

        cv_not_empty_.wait(lock, [this] {
            return !queue_.empty() || closed_;
        });

        if (queue_.empty()) {
            return std::nullopt;
        }

        T item = std::move(queue_.front());
        queue_.pop_front();

        lock.unlock();
        cv_not_full_.notify_one();

        return item;
    }

    std::optional<T> pop_for(std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(mutex_);

        const bool has_item = cv_not_empty_.wait_for(
            lock,
            timeout,
            [this] {
                return !queue_.empty() || closed_;
            }
        );

        if (!has_item || queue_.empty()) {
            return std::nullopt;
        }

        T item = std::move(queue_.front());
        queue_.pop_front();

        lock.unlock();
        cv_not_full_.notify_one();

        return item;
    }

    void close() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            closed_ = true;
        }

        cv_not_empty_.notify_all();
        cv_not_full_.notify_all();
    }

    bool closed() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return closed_;
    }

    std::size_t size() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return queue_.size();
    }

    std::size_t dropped_count() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return dropped_count_;
    }

private:
    std::size_t max_size_;
    mutable std::mutex mutex_;
    std::condition_variable cv_not_empty_;
    std::condition_variable cv_not_full_;
    std::deque<T> queue_;
    std::size_t dropped_count_{0};
    bool closed_{false};
};

} // namespace traffic