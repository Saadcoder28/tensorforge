#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "linear_check.h"
#include "tensorforge/backend.h"
#include "tensorforge/cpu/cpu_backend.h"
#include "tensorforge/llama.h"
#include "tensorforge/safetensors.h"

// Checks that a backend agrees with the CPU backend and with Transformers. The tests run them on
// the emulated CUDA kernels everywhere, and on the real CUDA backend where there is a GPU.
namespace tensorforge::testing_support {

inline Tensor random_tensor(Shape shape, unsigned seed) {
  const Tensor tensor = make_host_tensor(DType::kF32, std::move(shape));
  std::ranges::copy(random_values(tensor.size(), seed), tensor.host<float>().begin());
  return tensor;
}

// An output starts as NaN, so that elements a kernel forgets to write are noticed.
inline Tensor unwritten(Backend& backend, const Shape& shape) {
  const Tensor host = make_host_tensor(DType::kF32, shape);
  std::ranges::fill(host.host<float>(), std::numeric_limits<float>::quiet_NaN());
  return backend.upload(host);
}

inline Tensor to_host(Backend& backend, const Tensor& tensor) {
  const Tensor host = make_host_tensor(tensor.dtype(), tensor.shape());
  backend.copy_to_host(tensor, host);
  return host;
}

inline void expect_close(const Tensor& actual, const Tensor& expected, float tolerance) {
  ASSERT_EQ(actual.shape(), expected.shape());
  for (std::size_t i = 0; i < expected.host<float>().size(); ++i) {
    ASSERT_NEAR(actual.host<float>()[i], expected.host<float>()[i], tolerance) << "element " << i;
  }
}

// Runs `operation(backend)`, which returns a tensor of that backend, on both and compares.
template <typename Operation>
void expect_matches_cpu(Backend& backend, float tolerance, const Operation& operation) {
  cpu::CpuBackend cpu(2);
  expect_close(to_host(backend, operation(backend)), operation(static_cast<Backend&>(cpu)),
               tolerance);
}

inline void check_row_copies(Backend& backend) {
  const Tensor source = random_tensor({7, 3, 50}, 1);
  const std::vector<std::int32_t> rows = {6, 0, 3, 5};
  expect_matches_cpu(backend, 0, [&](Backend& b) {
    const Tensor out = unwritten(b, {4, 3, 50});
    b.gather_rows(b.upload(source), rows, out);
    return out;
  });
  expect_matches_cpu(backend, 0, [&](Backend& b) {
    const Tensor destination = b.upload(source);
    b.scatter_rows(b.upload(random_tensor({4, 3, 50}, 2)), rows, destination);
    return destination;
  });
}

inline void check_elementwise(Backend& backend) {
  const Tensor x = random_tensor({3, 171}, 3);
  const Tensor y = random_tensor({3, 171}, 4);
  x.host<float>()[0] = 200.0f;  // Large gates must not overflow.
  x.host<float>()[1] = -200.0f;
  expect_matches_cpu(backend, 1e-6f, [&](Backend& b) {
    const Tensor gate = b.upload(x);
    b.gated_silu(gate, b.upload(y), gate);  // In place, as the model does.
    return gate;
  });
  expect_matches_cpu(backend, 0, [&](Backend& b) {
    const Tensor target = b.upload(x);
    b.add(target, b.upload(y));
    return target;
  });
}

// Dimensions on both sides of the warp size, and rows on both sides of the warps in a block.
inline void check_rms_norm(Backend& backend) {
  for (const auto& [rows, dim] : {std::pair{1, 1}, {9, 31}, {8, 32}, {3, 576}}) {
    SCOPED_TRACE(dim);
    const Tensor x = random_tensor({rows, dim}, 5);
    const Tensor weight = random_tensor({dim}, 6);
    expect_matches_cpu(backend, 3e-6f, [&](Backend& b) {
      const Tensor out = unwritten(b, x.shape());
      b.rms_norm(b.upload(x), b.upload(weight), 1e-5f, out);
      return out;
    });
    expect_matches_cpu(backend, 3e-6f, [&](Backend& b) {
      const Tensor in_place = b.upload(x);
      b.rms_norm(in_place, b.upload(weight), 1e-5f, in_place);
      return in_place;
    });
  }
}

inline void check_rope(Backend& backend) {
  const Tensor x = random_tensor({5, 3, 38}, 7);
  const Tensor cos = random_tensor({12, 19}, 8);
  const Tensor sin = random_tensor({12, 19}, 9);
  const std::vector<std::int32_t> positions = {11, 0, 4, 4, 7};
  expect_matches_cpu(backend, 2e-6f, [&](Backend& b) {
    const Tensor rotated = b.upload(x);
    b.apply_rope(rotated, b.upload(cos), b.upload(sin), positions);
    return rotated;
  });
}

// Decoding rows and prompts of several lengths, with contexts on both sides of the number of warps
// and of the tile size, in shuffled blocks, with every kernel.
inline void check_attention(Backend& backend) {
  constexpr std::int64_t kBlockTokens = 3;
  std::vector<std::int32_t> blocks(48);
  for (std::size_t i = 0; i < blocks.size(); ++i) {
    blocks[i] = static_cast<std::int32_t>((i * 29 + 7) % blocks.size());
  }
  const std::span<const std::int32_t> all(blocks);
  const std::vector<AttentionSequence> sequences = {{2, 17, all.subspan(0, 6)},
                                                    {1, 1, all.subspan(6, 1)},
                                                    {34, 38, all.subspan(7, 13)},
                                                    {1, 33, all.subspan(20, 11)},
                                                    {9, 41, all.subspan(31, 14)}};
  for (std::string_view variant : backend.variants(Op::kAttention)) {
    backend.select_variant(Op::kAttention, variant);
    for (std::int64_t head_dim : {4, 70, 130}) {
      SCOPED_TRACE(std::string(variant) + " " + std::to_string(head_dim));
      const Tensor q = random_tensor({47, 4, head_dim}, 10);
      const Tensor k = random_tensor({48 * kBlockTokens, 2, head_dim}, 11);
      const Tensor v = random_tensor({48 * kBlockTokens, 2, head_dim}, 12);
      expect_matches_cpu(backend, 5e-6f, [&](Backend& device) {
        const Tensor out = unwritten(device, q.shape());
        device.attention(device.upload(q), device.upload(k), device.upload(v),
                         {sequences, kBlockTokens}, out);
        return out;
      });
    }
  }
}

// On a GPU, shared memory starts with whatever the last kernel left there. A run on NaN leaves NaN.
inline void check_attention_after_nan(Backend& backend) {
  const std::vector<std::int32_t> blocks = {0};
  const std::vector<AttentionSequence> sequences = {{5, 5, blocks}};
  const Tensor x = random_tensor({5, 1, 8}, 13);
  const Tensor nan = make_host_tensor(DType::kF32, {40, 1, 8});
  std::ranges::fill(nan.host<float>(), std::numeric_limits<float>::quiet_NaN());
  const std::vector<std::int32_t> long_blocks = {0, 1, 2, 3, 4, 5, 6, 7};
  const std::vector<AttentionSequence> long_sequence = {{40, 40, long_blocks}};
  for (std::string_view variant : backend.variants(Op::kAttention)) {
    SCOPED_TRACE(std::string(variant));
    backend.select_variant(Op::kAttention, variant);
    expect_matches_cpu(backend, 5e-6f, [&](Backend& device) {
      if (&device == &backend) {  // The CPU backend refuses NaN.
        const Tensor bad = device.upload(nan);
        device.attention(bad, bad, bad, {long_sequence, 5}, unwritten(device, nan.shape()));
      }
      const Tensor out = unwritten(device, x.shape());
      const Tensor good = device.upload(x);
      device.attention(good, good, good, {sequences, 5}, out);
      return out;
    });
  }
}

// A whole model with random weights: a prompt, then a batch that mixes decoding and a new prompt.
inline void check_tiny_llama(Backend& backend) {
  constexpr float kTolerance = 5e-5f;  // As for the CPU backend.
  const std::filesystem::path directory =
      std::filesystem::path(TENSORFORGE_FIXTURE_DIR) / "tiny_llama";
  const LlamaModel model = LlamaModel::load(directory, backend);
  const SafetensorsFile reference(directory / "reference.safetensors");
  const Tensor expected = reference.load_f32("logits");
  const auto bytes = reference.entry("tokens").bytes;
  std::vector<std::int32_t> tokens(bytes.size() / sizeof(std::int32_t));
  std::memcpy(tokens.data(), bytes.data(), bytes.size());

  KvBlockPool pool(backend, model.config(), 12, 4);
  SequenceCache first(pool);
  SequenceCache second(pool);
  const std::span<const std::int32_t> all(tokens);
  const Tensor prompt = model.forward(all.first(18), first, Logits::kEveryPosition);
  expect_close(to_host(backend, prompt), expected.slice(0, 18), kTolerance);
  const std::vector<SequenceInput> batch = {{all.subspan(18, 1), &first}, {all.first(9), &second}};
  const Tensor mixed = to_host(backend, model.forward(batch));
  expect_close(mixed.slice(0, 1), expected.slice(18, 1), kTolerance);
  expect_close(mixed.slice(1, 1), expected.slice(8, 1), kTolerance);
}

// A real checkpoint: a prompt and then one row at a time, against the CPU backend, with every pair
// of kernels. Returns the largest difference between two logits.
inline float largest_pretrained_difference(Backend& backend, const std::filesystem::path& directory,
                                           std::int64_t prompt_rows, std::int64_t decode_rows) {
  // Mostly unlikely text, which exercises the arithmetic as well as any other.
  std::vector<std::int32_t> tokens;
  for (std::int64_t i = 0; i < prompt_rows + decode_rows; ++i) {
    tokens.push_back(static_cast<std::int32_t>(17 + i * 7919 % 40000));
  }
  const std::span<const std::int32_t> all(tokens);
  const auto run = [&](const LlamaModel& model, Backend& device) {
    KvBlockPool pool(device, model.config(), (prompt_rows + decode_rows) / 32 + 1, 32);
    SequenceCache cache(pool);
    std::vector<Tensor> logits;
    const auto prompt = all.first(static_cast<std::size_t>(prompt_rows));
    logits.push_back(to_host(device, model.forward(prompt, cache, Logits::kEveryPosition)));
    for (std::int64_t i = 0; i < decode_rows; ++i) {
      const auto next = all.subspan(static_cast<std::size_t>(prompt_rows + i), 1);
      logits.push_back(to_host(device, model.forward(next, cache, Logits::kEveryPosition)));
    }
    return logits;
  };

  cpu::CpuBackend cpu;
  const std::vector<Tensor> expected = run(LlamaModel::load(directory, cpu), cpu);
  const LlamaModel model = LlamaModel::load(directory, backend);
  float largest = 0;
  for (std::string_view linear : backend.variants(Op::kLinear)) {
    for (std::string_view attention : backend.variants(Op::kAttention)) {
      backend.select_variant(Op::kLinear, linear);
      backend.select_variant(Op::kAttention, attention);
      const std::vector<Tensor> actual = run(model, backend);
      float difference = 0;
      for (std::size_t step = 0; step < expected.size(); ++step) {
        const auto a = actual[step].host<float>();
        const auto e = expected[step].host<float>();
        for (std::size_t i = 0; i < e.size(); ++i) {
          // Written so that NaN counts as a difference.
          if (!(std::abs(a[i] - e[i]) <= difference)) difference = std::abs(a[i] - e[i]);
          if (std::isnan(difference)) return difference;
        }
      }
      std::printf("%-10s %-10s largest logit difference %g\n", std::string(linear).c_str(),
                  std::string(attention).c_str(), static_cast<double>(difference));
      largest = std::max(largest, difference);
    }
  }
  return largest;
}

}  // namespace tensorforge::testing_support
