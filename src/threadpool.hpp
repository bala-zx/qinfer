#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace qinfer {

class ThreadPool {
public:
    using Task = void (*)(int, void*);

    explicit ThreadPool(std::size_t worker_count) {
        if (worker_count == 0) {
            worker_count = 1;
        }
        workers_.reserve(worker_count);
        try {
            for (std::size_t i = 0; i < worker_count; ++i) {
                workers_.emplace_back([this] { worker_loop(); });
            }
        } catch (...) {
            stop_workers();
            throw;
        }
    }

    ~ThreadPool() {
        stop_workers();
    }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    void dispatch(int task_count, Task task, void* context) {
        if (task_count < 0 || task == nullptr) {
            throw std::invalid_argument("invalid thread pool dispatch");
        }
        std::lock_guard<std::mutex> dispatch_lock(dispatch_mutex_);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            task_count_ = task_count;
            task_ = task;
            context_ = context;
            next_task_.store(0, std::memory_order_relaxed);
            pending_workers_.store(workers_.size(), std::memory_order_release);
            ++generation_;
        }
        work_available_.notify_all();

        std::unique_lock<std::mutex> lock(mutex_);
        work_complete_.wait(lock, [this] {
            return pending_workers_.load(std::memory_order_acquire) == 0;
        });
    }

    std::size_t worker_count() const noexcept {
        return workers_.size();
    }

private:
    void worker_loop() {
        std::size_t observed_generation = 0;
        for (;;) {
            std::unique_lock<std::mutex> lock(mutex_);
            work_available_.wait(lock, [this, &observed_generation] {
                return stopping_ || generation_ != observed_generation;
            });
            if (stopping_) {
                return;
            }
            observed_generation = generation_;
            lock.unlock();

            for (;;) {
                const int task_index =
                    next_task_.fetch_add(1, std::memory_order_relaxed);
                if (task_index >= task_count_) {
                    break;
                }
                task_(task_index, context_);
            }

            if (pending_workers_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                work_complete_.notify_one();
            }
        }
    }

    void stop_workers() noexcept {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
            ++generation_;
        }
        work_available_.notify_all();
        for (std::thread& worker : workers_) {
            if (worker.joinable()) {
                worker.join();
            }
        }
    }

    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::mutex dispatch_mutex_;
    std::condition_variable work_available_;
    std::condition_variable work_complete_;
    std::atomic<int> next_task_{0};
    std::atomic<std::size_t> pending_workers_{0};
    int task_count_ = 0;
    Task task_ = nullptr;
    void* context_ = nullptr;
    std::size_t generation_ = 0;
    bool stopping_ = false;
};

}
