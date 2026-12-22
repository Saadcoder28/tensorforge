#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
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

// Sequences with contexts shorter and longer than the number of warps, in shuffled blocks.
inline void check_attention(Backend& backend) {
  constexpr std::int64_t kBlockTokens = 3;
  const std::vector<std::int32_t> a = {7, 2, 9, 0, 11, 4};
  const std::vector<std::int32_t> b = {5};
  const std::vector<std::int32_t> c = {1, 8, 3, 6};
  const std::vector<AttentionSequence> sequences = {{2, 17, a}, {1, 1, b}, {4, 10, c}};
  for (std::int64_t head_dim : {4, 32, 70}) {
    SCOPED_TRACE(head_dim);
    const Tensor q = random_tensor({7, 4, head_dim}, 10);
    const Tensor k = random_tensor({12 * kBlockTokens, 2, head_dim}, 11);
    const Tensor v = random_tensor({12 * kBlockTokens, 2, head_dim}, 12);
    expect_matches_cpu(backend, 5e-6f, [&](Backend& device) {
      const Tensor out = unwritten(device, q.shape());
      device.attention(device.upload(q), device.upload(k), device.upload(v),
                       {sequences, kBlockTokens}, out);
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

}  // namespace tensorforge::testing_support
