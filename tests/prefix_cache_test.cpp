#include "tensorforge/prefix_cache.h"

#include <gtest/gtest.h>

#include <map>
#include <random>
#include <vector>

#include "tensorforge/cpu/cpu_backend.h"

namespace tensorforge {
namespace {

using Tokens = std::vector<std::int32_t>;

class PrefixCacheTest : public testing::Test {
 protected:
  static ModelConfig config() {
    ModelConfig config;
    config.layers = 1;
    config.kv_heads = 1;
    config.head_dim = 2;
    return config;
  }

  // A finished sequence that is remembered.
  Tokens remember(const Tokens& tokens) {
    SequenceCache cache(pool_);
    EXPECT_TRUE(cache.try_reserve(static_cast<std::int64_t>(tokens.size())));
    prefixes_.insert(tokens, cache.blocks());
    return {cache.blocks().begin(), cache.blocks().end()};
  }

  cpu::CpuBackend backend_{1};
  KvBlockPool pool_{backend_, config(), 8, 2};
  PrefixCache prefixes_{pool_};
};

TEST_F(PrefixCacheTest, MatchesFullBlocksOfTheLongestPrefix) {
  const Tokens blocks = remember({1, 2, 3, 4, 5});
  EXPECT_EQ(prefixes_.blocks(), 2);  // The third block is not full.
  EXPECT_EQ(pool_.free_blocks(), 6);
  EXPECT_EQ(prefixes_.match(Tokens{1, 2, 3, 4, 5, 6}), (Tokens{blocks[0], blocks[1]}));
  EXPECT_EQ(prefixes_.match(Tokens{1, 2, 3}), Tokens{blocks[0]});
  EXPECT_EQ(prefixes_.match(Tokens{1, 2, 9, 4}), Tokens{blocks[0]});
  EXPECT_TRUE(prefixes_.match(Tokens{3, 4}).empty());  // Known tokens, but not at the start.
  EXPECT_TRUE(prefixes_.match(Tokens{1}).empty());
}

TEST_F(PrefixCacheTest, KeepsOneCopyOfTheSamePrefix) {
  const Tokens first = remember({1, 2, 3, 4});
  const Tokens second = remember({1, 2, 5, 6});
  EXPECT_EQ(prefixes_.blocks(), 3);
  EXPECT_EQ(pool_.free_blocks(), 5);
  EXPECT_EQ(prefixes_.match(Tokens{1, 2, 5, 6}), (Tokens{first[0], second[1]}));
}

TEST_F(PrefixCacheTest, EvictsTheLeastRecentlyUsedLeafFirst) {
  remember({1, 2, 3, 4});
  remember({1, 2, 5, 6});
  remember({7, 8});
  prefixes_.match(Tokens{1, 2, 3, 4});
  EXPECT_EQ(prefixes_.evict(1), 1);
  EXPECT_EQ(prefixes_.match(Tokens{1, 2, 5, 6}).size(), 1u);
  EXPECT_EQ(prefixes_.evict(1), 1);
  EXPECT_TRUE(prefixes_.match(Tokens{7, 8}).empty());
  EXPECT_EQ(prefixes_.match(Tokens{1, 2, 3, 4}).size(), 2u);
  EXPECT_EQ(prefixes_.evict(10), 2);  // The parent goes after its last child.
  EXPECT_EQ(pool_.free_blocks(), 8);
}

TEST_F(PrefixCacheTest, NeverEvictsBlocksInUse) {
  remember({1, 2, 3, 4});
  SequenceCache user(pool_);
  user.adopt(prefixes_.match(Tokens{1, 2}));
  EXPECT_EQ(prefixes_.evictable_blocks(), 1);
  EXPECT_EQ(prefixes_.evict(10), 1);
  EXPECT_EQ(prefixes_.match(Tokens{1, 2, 3, 4}).size(), 1u);
  user.truncate(0);
  EXPECT_EQ(prefixes_.evict(10), 1);
}

// Tracks which tokens each block really holds, and checks every match against that.
TEST_F(PrefixCacheTest, RandomUseNeverServesWrongTokens) {
  std::mt19937 random(1);
  std::map<std::int32_t, Tokens> written;  // The whole sequence up to the end of the block.
  struct Sequence {
    Tokens tokens;
    SequenceCache cache;
  };
  std::vector<Sequence> running;
  int hits = 0;
  for (int step = 0; step < 20000; ++step) {
    if (!running.empty() && random() % 2 == 0) {
      const auto pick = random() % running.size();
      if (random() % 4 != 0) prefixes_.insert(running[pick].tokens, running[pick].cache.blocks());
      if (random() % 2 == 0) {
        running.erase(running.begin() + static_cast<std::ptrdiff_t>(pick));
      }
    } else {
      Tokens tokens(1 + random() % 8);
      for (std::int32_t& token : tokens) token = static_cast<std::int32_t>(random() % 2);
      SequenceCache cache(pool_);
      const Tokens matched = prefixes_.match(tokens);
      cache.adopt(matched);
      hits += matched.empty() ? 0 : 1;
      for (std::size_t i = 0; i < matched.size(); ++i) {
        const Tokens prefix(tokens.begin(),
                            tokens.begin() + static_cast<std::ptrdiff_t>(2 * i + 2));
        ASSERT_EQ(written.at(matched[i]), prefix);
      }
      const auto length = static_cast<std::int64_t>(tokens.size());
      if (!cache.try_reserve(length)) {
        prefixes_.evict(1 + random() % 3);
        if (!cache.try_reserve(length)) continue;
      }
      for (std::size_t i = matched.size(); i < cache.blocks().size(); ++i) {
        const std::size_t end = std::min(tokens.size(), 2 * i + 2);
        written[cache.blocks()[i]] =
            Tokens(tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(end));
      }
      running.push_back({std::move(tokens), std::move(cache)});
    }
  }
  EXPECT_GT(hits, 1000);
  running.clear();
  EXPECT_EQ(prefixes_.evictable_blocks(), prefixes_.blocks());
  EXPECT_EQ(prefixes_.blocks() + pool_.free_blocks(), pool_.total_blocks());
  prefixes_.evict(100);
  EXPECT_EQ(pool_.free_blocks(), pool_.total_blocks());
}

}  // namespace
}  // namespace tensorforge
