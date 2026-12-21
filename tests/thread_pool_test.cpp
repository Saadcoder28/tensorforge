#include "tensorforge/thread_pool.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <stdexcept>
#include <thread>
#include <vector>

#include "tensorforge/error.h"

namespace tensorforge {
namespace {

TEST(ThreadPoolTest, VisitsEveryIndexExactlyOnce) {
  ThreadPool pool(4);
  for (std::int64_t grain : {1, 3, 7, 1000}) {
    std::vector<std::atomic<int>> visits(257);
    pool.parallel_for(0, 257, grain, [&](std::int64_t begin, std::int64_t end) {
      for (std::int64_t i = begin; i < end; ++i) ++visits[static_cast<std::size_t>(i)];
    });
    EXPECT_TRUE(std::all_of(visits.begin(), visits.end(), [](auto& count) { return count == 1; }));
  }
}

TEST(ThreadPoolTest, EmptyRangeDoesNothing) {
  ThreadPool pool(2);
  pool.parallel_for(5, 5, 1, [](std::int64_t, std::int64_t) { FAIL(); });
}

TEST(ThreadPoolTest, RethrowsAndStaysUsable) {
  ThreadPool pool(4);
  EXPECT_THROW(pool.parallel_for(0, 100, 1,
                                 [](std::int64_t begin, std::int64_t) {
                                   if (begin == 10) throw std::runtime_error("chunk failed");
                                 }),
               std::runtime_error);
  std::atomic<std::int64_t> total = 0;
  pool.parallel_for(0, 100, 1, [&](std::int64_t begin, std::int64_t) { total += begin; });
  EXPECT_EQ(total, 4950);
}

TEST(ThreadPoolTest, NestedCallsFinish) {
  ThreadPool pool(3);
  std::atomic<int> total = 0;
  pool.parallel_for(0, 8, 1, [&](std::int64_t, std::int64_t) {
    pool.parallel_for(0, 8, 1, [&](std::int64_t begin, std::int64_t end) {
      total += static_cast<int>(end - begin);
    });
  });
  EXPECT_EQ(total, 64);
}

TEST(ThreadPoolTest, AcceptsConcurrentCallers) {
  ThreadPool pool(3);
  std::atomic<std::int64_t> total = 0;
  std::vector<std::thread> callers;
  for (int caller = 0; caller < 4; ++caller) {
    callers.emplace_back([&] {
      for (int round = 0; round < 50; ++round) {
        pool.parallel_for(0, 64, 4,
                          [&](std::int64_t begin, std::int64_t end) { total += end - begin; });
      }
    });
  }
  for (std::thread& caller : callers) caller.join();
  EXPECT_EQ(total, 4 * 50 * 64);
}

TEST(ThreadPoolTest, RejectsBadArguments) {
  EXPECT_THROW(ThreadPool(-1), Error);
  ThreadPool pool(2);
  EXPECT_THROW(pool.parallel_for(0, 1, 0, [](std::int64_t, std::int64_t) {}), Error);
}

}  // namespace
}  // namespace tensorforge
