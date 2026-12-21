#include "tensorforge/thread_pool.h"

#include <algorithm>
#include <utility>

#include "tensorforge/error.h"

namespace tensorforge {
namespace {

thread_local bool inside_chunk = false;

}  // namespace

ThreadPool::ThreadPool(int threads) {
  check(threads >= 0, "ThreadPool: negative thread count");
  if (threads == 0) threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
  workers_.reserve(static_cast<std::size_t>(threads - 1));
  for (int i = 1; i < threads; ++i) workers_.emplace_back([this] { worker_loop(); });
}

ThreadPool::~ThreadPool() {
  {
    const std::lock_guard lock(mutex_);
    stopping_ = true;
  }
  work_ready_.notify_all();
  for (std::thread& worker : workers_) worker.join();
}

void ThreadPool::parallel_for(std::int64_t begin, std::int64_t end, std::int64_t grain,
                              const RangeFunction& function) {
  check(grain > 0, "ThreadPool: grain must be positive");
  if (begin >= end) return;
  if (inside_chunk || workers_.empty() || end - begin <= grain) {
    function(begin, end);
    return;
  }

  const std::lock_guard submission(submit_mutex_);
  std::unique_lock lock(mutex_);
  function_ = &function;
  next_ = begin;
  end_ = end;
  grain_ = grain;
  work_ready_.notify_all();
  run_chunks(lock);
  // Every index is claimed by now, but workers may still be running the chunks they took.
  work_done_.wait(lock, [this] { return running_ == 0; });
  function_ = nullptr;
  if (error_) std::rethrow_exception(std::exchange(error_, nullptr));
}

void ThreadPool::worker_loop() {
  std::unique_lock lock(mutex_);
  while (true) {
    work_ready_.wait(lock, [this] { return stopping_ || next_ < end_; });
    if (stopping_) return;
    run_chunks(lock);
  }
}

void ThreadPool::run_chunks(std::unique_lock<std::mutex>& lock) {
  while (next_ < end_) {
    const std::int64_t begin = next_;
    const std::int64_t end = std::min(end_, begin + grain_);
    const RangeFunction& function = *function_;
    next_ = end;
    ++running_;
    lock.unlock();

    std::exception_ptr error;
    inside_chunk = true;
    try {
      function(begin, end);
    } catch (...) {
      error = std::current_exception();
    }
    inside_chunk = false;

    lock.lock();
    if (error) {
      if (!error_) error_ = error;
      next_ = end_;
    }
    if (--running_ == 0) work_done_.notify_one();
  }
}

}  // namespace tensorforge
