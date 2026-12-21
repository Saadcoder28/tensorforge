#pragma once

#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace tensorforge {

// A fixed set of threads that split index ranges between them. The calling thread takes part, so a
// pool of size 1 starts no threads.
class ThreadPool {
 public:
  using RangeFunction = std::function<void(std::int64_t begin, std::int64_t end)>;

  // `threads` counts the caller. Zero means one per hardware thread.
  explicit ThreadPool(int threads = 0);
  ~ThreadPool();
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  int size() const { return static_cast<int>(workers_.size()) + 1; }

  // Calls `function` on disjoint chunks of at most `grain` indices that together cover
  // [begin, end), and returns once all have finished. If a chunk throws, unstarted chunks are
  // dropped and the first exception is rethrown here. Calls from several threads run one at a time.
  // A call from inside a chunk runs serially, because waiting for the busy pool would deadlock.
  void parallel_for(std::int64_t begin, std::int64_t end, std::int64_t grain,
                    const RangeFunction& function);

 private:
  void worker_loop();
  void run_chunks(std::unique_lock<std::mutex>& lock);

  std::vector<std::thread> workers_;
  std::mutex submit_mutex_;  // Held for the whole of one parallel_for.

  std::mutex mutex_;  // Guards everything below.
  std::condition_variable work_ready_;
  std::condition_variable work_done_;
  const RangeFunction* function_ = nullptr;
  std::int64_t next_ = 0;
  std::int64_t end_ = 0;
  std::int64_t grain_ = 1;
  int running_ = 0;
  std::exception_ptr error_;
  bool stopping_ = false;
};

}  // namespace tensorforge
