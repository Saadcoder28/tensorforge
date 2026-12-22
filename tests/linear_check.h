#pragma once

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <random>
#include <vector>

// Shared by the tests of every linear kernel, on every device.
namespace tensorforge::testing_support {

inline std::vector<float> random_values(std::int64_t count, unsigned seed) {
  std::mt19937 engine(seed);
  std::normal_distribution<float> normal;
  std::vector<float> values(static_cast<std::size_t>(count));
  for (float& value : values) value = normal(engine);
  return values;
}

// Compares out[rows, out_dim] with x * transpose(w) computed in double precision. The tolerance is
// the standard bound for a dot product in any order: n * epsilon * sum of |x_i * w_i|.
inline void expect_linear(const float* x, const float* w, const float* out, std::int64_t rows,
                          std::int64_t in_dim, std::int64_t out_dim) {
  for (std::int64_t t = 0; t < rows; ++t) {
    for (std::int64_t j = 0; j < out_dim; ++j) {
      double expected = 0.0;
      double magnitude = 0.0;
      for (std::int64_t i = 0; i < in_dim; ++i) {
        const double product =
            static_cast<double>(x[t * in_dim + i]) * static_cast<double>(w[j * in_dim + i]);
        expected += product;
        magnitude += std::abs(product);
      }
      const double bound =
          static_cast<double>(in_dim + 1) * magnitude * std::numeric_limits<float>::epsilon();
      ASSERT_NEAR(out[t * out_dim + j], expected, bound) << "row " << t << " column " << j;
    }
  }
}

}  // namespace tensorforge::testing_support
