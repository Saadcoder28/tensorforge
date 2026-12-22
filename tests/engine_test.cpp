#include "tensorforge/engine.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <filesystem>
#include <map>
#include <thread>
#include <vector>

#include "tensorforge/cpu/cpu_backend.h"

namespace tensorforge {
namespace {

class EngineTest : public testing::Test {
 protected:
  // Prompts of different lengths, some sampled and some greedy.
  static EngineRequest make_request(int index) {
    EngineRequest request;
    for (int i = 0; i < 1 + index * 7 % 40; ++i)
      request.prompt.push_back((index * 31 + i * 17) % 512);
    request.options.max_new_tokens = 1 + index * 5 % 23;
    request.options.ignore_eos = true;
    request.options.sampling.temperature = index % 2 == 0 ? 0.0f : 0.8f;
    request.options.sampling.seed = static_cast<std::uint64_t>(index);
    return request;
  }

  std::vector<std::int32_t> alone(const EngineRequest& request) const {
    return generate(model_, request.prompt, request.options).tokens;
  }

  cpu::CpuBackend backend_{2};
  LlamaModel model_ =
      LlamaModel::load(std::filesystem::path(TENSORFORGE_FIXTURE_DIR) / "tiny_llama", backend_);
  sched::LatencyTable latency_{{"tiled"}, {1, 1024}, {0, 4096}, [](std::size_t, const auto& load) {
                                 return 1e-4 + 1e-5 * static_cast<double>(load.rows);
                               }};
};

// The central promise of batching: company never changes a request's output.
TEST_F(EngineTest, BatchedOutputEqualsRunningAlone) {
  for (sched::ChunkRule rule : {sched::ChunkRule::kFixedBudget, sched::ChunkRule::kDeadline}) {
    EngineOptions options{.cache_blocks = 30, .block_tokens = 8, .max_running = 6};
    options.policy.chunk = rule;
    options.policy.token_budget = 19;
    std::int64_t largest_batch = 0;
    options.on_iteration = [&](const IterationRecord& record) {
      largest_batch = std::max(largest_batch, record.decodes);
      EXPECT_GT(record.seconds, 0);
    };
    Engine engine(model_, latency_, options);
    std::map<int, GenerationResult> results;
    std::map<int, std::vector<std::int32_t>> streamed;
    for (int i = 0; i < 24; ++i) {
      EngineRequest request = make_request(i);
      request.on_token = [&streamed, i](std::int32_t token) {
        streamed[i].push_back(token);
        return true;
      };
      request.on_finish = [&results, i](const GenerationResult& result) { results[i] = result; };
      ASSERT_TRUE(engine.submit(std::move(request)));
    }
    engine.run_until_idle();
    ASSERT_EQ(results.size(), 24u);
    for (int i = 0; i < 24; ++i) {
      EXPECT_EQ(results[i].tokens, alone(make_request(i))) << "request " << i;
      EXPECT_EQ(streamed[i], results[i].tokens);
      EXPECT_EQ(results[i].finish_reason, FinishReason::kMaxNewTokens);
    }
    EXPECT_GT(largest_batch, 1);
    EXPECT_EQ(engine.pool().free_blocks(), engine.pool().total_blocks());
  }
}

TEST_F(EngineTest, ShortRequestsOvertakeLongOnes) {
  Engine engine(model_, latency_, {});
  std::vector<int> order;
  for (int i : {0, 1}) {
    EngineRequest request = make_request(3);
    request.options.max_new_tokens = i == 0 ? 50 : 2;
    request.on_finish = [&order, i](const GenerationResult&) { order.push_back(i); };
    engine.submit(std::move(request));
  }
  engine.run_until_idle();
  EXPECT_EQ(order, (std::vector<int>{1, 0}));
}

TEST_F(EngineTest, CancelsQueuedAndRunningRequests) {
  Engine engine(model_, latency_, {.max_running = 1});
  std::map<int, GenerationResult> results;
  std::vector<Engine::RequestId> ids;
  for (int i = 0; i < 3; ++i) {
    EngineRequest request = make_request(2);
    request.options.max_new_tokens = 20;
    request.on_finish = [&results, i](const GenerationResult& result) { results[i] = result; };
    ids.push_back(engine.submit(std::move(request)).value());
  }
  for (int i = 0; i < 4; ++i) engine.step();
  engine.cancel(ids[0]);  // Running
  engine.cancel(ids[1]);  // Queued
  engine.cancel(12345);   // Unknown
  engine.run_until_idle();
  EXPECT_EQ(results[0].finish_reason, FinishReason::kCancelled);
  EXPECT_EQ(results[0].tokens.size(), 4u);
  EXPECT_EQ(results[1].finish_reason, FinishReason::kCancelled);
  EXPECT_TRUE(results[1].tokens.empty());
  EXPECT_EQ(results[2].tokens.size(), 20u);
  EXPECT_EQ(engine.pool().free_blocks(), engine.pool().total_blocks());
}

TEST_F(EngineTest, StopsWhenTheContextIsFull) {
  Engine engine(model_, latency_, {});
  GenerationResult result;
  EngineRequest request = make_request(1);
  const std::size_t prompt = request.prompt.size();
  request.options.max_new_tokens = 1000;
  request.on_finish = [&](const GenerationResult& finished) { result = finished; };
  engine.submit(std::move(request));
  engine.run_until_idle();
  EXPECT_EQ(result.finish_reason, FinishReason::kContextFull);
  EXPECT_EQ(result.tokens.size(), 128 - prompt + 1);
}

TEST_F(EngineTest, RefusesWorkItCannotTake) {
  Engine engine(model_, latency_, {.cache_blocks = 2, .block_tokens = 8, .max_queued = 2});
  EngineRequest large = make_request(0);
  large.options.max_new_tokens = 17;
  EXPECT_THROW(engine.submit(large), Error);  // One prompt token and 16 fed back need 17 rows.
  EXPECT_THROW(engine.submit({}), Error);
  EngineRequest unknown_token = make_request(0);
  unknown_token.prompt = {512};
  EXPECT_THROW(engine.submit(unknown_token), Error);
  EXPECT_TRUE(engine.submit(make_request(0)));
  EXPECT_TRUE(engine.submit(make_request(0)));
  EXPECT_FALSE(engine.submit(make_request(0)));  // Queue is full.
  engine.run_until_idle();
  EXPECT_TRUE(engine.submit(make_request(0)));

  const sched::LatencyTable unknown({"missing"}, {1, 2}, {0, 1},
                                    [](std::size_t, const auto&) { return 1.0; });
  EXPECT_THROW(Engine(model_, unknown, {}), Error);
}

TEST_F(EngineTest, AcceptsRequestsFromOtherThreads) {
  Engine engine(model_, latency_, {.cache_blocks = 20, .block_tokens = 8});
  constexpr int kThreads = 4;
  constexpr int kEach = 10;
  std::atomic<int> finished = 0;
  std::vector<std::thread> clients;
  for (int t = 0; t < kThreads; ++t) {
    clients.emplace_back([&, t] {
      for (int i = 0; i < kEach; ++i) {
        EngineRequest request = make_request(t * kEach + i);
        request.on_finish = [&](const GenerationResult&) { ++finished; };
        const auto id = engine.submit(std::move(request));
        if (id && i % 3 == 0) engine.cancel(*id);
      }
    });
  }
  while (finished < kThreads * kEach) {
    if (!engine.step()) std::this_thread::yield();
  }
  for (std::thread& client : clients) client.join();
  EXPECT_FALSE(engine.step());
  EXPECT_EQ(engine.pool().free_blocks(), engine.pool().total_blocks());
}

}  // namespace
}  // namespace tensorforge
