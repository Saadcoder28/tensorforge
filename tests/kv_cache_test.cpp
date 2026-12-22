#include "tensorforge/kv_cache.h"

#include <gtest/gtest.h>

#include <random>
#include <set>
#include <utility>
#include <vector>

#include "tensorforge/cpu/cpu_backend.h"

namespace tensorforge {
namespace {

ModelConfig small_config() {
  ModelConfig config;
  config.layers = 2;
  config.kv_heads = 1;
  config.head_dim = 2;
  return config;
}

TEST(KvCacheTest, TakesWholeBlocksAndReturnsThem) {
  cpu::CpuBackend backend(1);
  KvBlockPool pool(backend, small_config(), 4, 8);
  EXPECT_EQ(pool.bytes(), 2u * 2u * 32u * 2u * sizeof(float));
  {
    SequenceCache cache(pool);
    EXPECT_TRUE(cache.try_reserve(9));
    EXPECT_EQ(cache.capacity(), 16);
    EXPECT_EQ(pool.free_blocks(), 2);
    EXPECT_TRUE(cache.try_reserve(16));
    EXPECT_EQ(pool.free_blocks(), 2);
    EXPECT_FALSE(cache.try_reserve(33));
    EXPECT_EQ(pool.free_blocks(), 2);  // A failed request takes nothing.
    EXPECT_EQ(cache.row(9), cache.blocks()[1] * 8 + 1);
    EXPECT_THROW(cache.row(16), Error);
    cache.advance(16);
    EXPECT_THROW(cache.advance(1), Error);
    cache.truncate(8);
    EXPECT_EQ(pool.free_blocks(), 3);
    EXPECT_THROW(cache.truncate(9), Error);
  }
  EXPECT_EQ(pool.free_blocks(), 4);
}

TEST(KvCacheTest, MovingTransfersOwnership) {
  cpu::CpuBackend backend(1);
  KvBlockPool pool(backend, small_config(), 4, 1);
  SequenceCache a(pool);
  SequenceCache b(pool);
  ASSERT_TRUE(a.try_reserve(2) && b.try_reserve(1));
  b = std::move(a);
  EXPECT_EQ(b.capacity(), 2);
  EXPECT_EQ(pool.free_blocks(), 2);
  const SequenceCache c = std::move(b);
  EXPECT_EQ(c.capacity(), 2);
  EXPECT_EQ(pool.free_blocks(), 2);
}

TEST(KvCacheTest, RandomUseNeverSharesOrLosesABlock) {
  cpu::CpuBackend backend(1);
  KvBlockPool pool(backend, small_config(), 32, 4);
  std::mt19937 engine(1);
  std::vector<SequenceCache> caches;
  for (int step = 0; step < 5000; ++step) {
    const auto pick = engine() % (caches.size() + 1);
    if (pick == caches.size()) {
      if (caches.size() < 10) caches.emplace_back(pool);
    } else if (engine() % 4 == 0) {
      caches.erase(caches.begin() + static_cast<std::ptrdiff_t>(pick));
    } else if (engine() % 3 == 0) {
      caches[pick].truncate(caches[pick].length() / 2);
    } else {
      const std::int64_t tokens = engine() % 9;
      if (caches[pick].try_reserve(caches[pick].length() + tokens)) caches[pick].advance(tokens);
    }
    std::set<std::int32_t> used;
    std::size_t held = 0;
    for (const SequenceCache& cache : caches) {
      used.insert(cache.blocks().begin(), cache.blocks().end());
      held += cache.blocks().size();
    }
    ASSERT_EQ(used.size(), held);
    ASSERT_EQ(static_cast<std::int64_t>(held) + pool.free_blocks(), pool.total_blocks());
  }
}

TEST(KvCacheTest, SharedBlocksOutliveTheirWriter) {
  cpu::CpuBackend backend(1);
  KvBlockPool pool(backend, small_config(), 4, 4);
  SequenceCache reader(pool);
  {
    SequenceCache writer(pool);
    ASSERT_TRUE(writer.try_reserve(8));
    writer.advance(8);
    reader.adopt(writer.blocks());
    EXPECT_EQ(reader.length(), 8);
    EXPECT_EQ(pool.free_blocks(), 2);
    EXPECT_THROW(reader.adopt(writer.blocks()), Error);  // Not empty.
    EXPECT_THROW(writer.truncate(6), Error);             // Would overwrite what `reader` sees.
    EXPECT_EQ(writer.length(), 8);
    writer.truncate(4);  // Ends between blocks, so nothing shared is overwritten.
  }
  EXPECT_EQ(pool.free_blocks(), 2);
  reader.truncate(6);  // The only user now.
  reader.truncate(0);
  EXPECT_EQ(pool.free_blocks(), 4);
  EXPECT_THROW(pool.retain(0), Error);
}

}  // namespace
}  // namespace tensorforge
