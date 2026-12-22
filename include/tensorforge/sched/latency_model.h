#pragma once

#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace tensorforge::sched {

// The size of one engine iteration, as far as its duration is concerned.
struct Load {
  std::int64_t rows = 0;     // Tokens processed: the prefill chunk plus one per decoding request.
  std::int64_t context = 0;  // Cached tokens read, summed over all requests in the iteration.
};

// Predicts how long an iteration takes with a given kernel set.
class LatencyModel {
 public:
  virtual ~LatencyModel() = default;
  virtual std::span<const std::string> kernels() const = 0;
  virtual double seconds(std::size_t kernel, const Load& load) const = 0;
  // Row counts worth considering, ascending: the ones that were measured.
  virtual std::span<const std::int64_t> candidate_rows() const = 0;

  // The fastest kernel for a load, with ties going to the first.
  std::size_t fastest_kernel(const Load& load) const;
};

using LatencyFunction = std::function<double(std::size_t kernel, const Load& load)>;

// Durations measured on a grid of rows and context, one grid per kernel. Between grid points it
// interpolates linearly, and beyond the grid it extends the last segment.
class LatencyTable final : public LatencyModel {
 public:
  LatencyTable(std::vector<std::string> kernels, std::vector<std::int64_t> rows,
               std::vector<std::int64_t> context, const LatencyFunction& measure);

  std::span<const std::string> kernels() const override { return kernels_; }
  double seconds(std::size_t kernel, const Load& load) const override;
  std::span<const std::int64_t> candidate_rows() const override { return rows_; }

  // The same table with the duration forced to never fall as rows grow. This is how SLOWEAVE makes
  // a stepped profile safe to search, and it serves as a baseline.
  LatencyTable running_maximum() const;

 private:
  double& cell(std::size_t kernel, std::size_t row, std::size_t context);
  double cell(std::size_t kernel, std::size_t row, std::size_t context) const;

  std::vector<std::string> kernels_;
  std::vector<std::int64_t> rows_;
  std::vector<std::int64_t> context_;
  std::vector<double> seconds_;
};

// seconds = a + b * rows + c * context, fitted by least squares to the fastest kernel at each point
// of a table. It cannot represent steps, which is the point of comparing against it.
class LinearModel final : public LatencyModel {
 public:
  LinearModel(const LatencyTable& table, std::span<const std::int64_t> context);

  std::span<const std::string> kernels() const override { return kernels_; }
  double seconds(std::size_t kernel, const Load& load) const override;
  std::span<const std::int64_t> candidate_rows() const override { return rows_; }

 private:
  std::vector<std::string> kernels_ = {"any"};
  std::vector<std::int64_t> rows_;  // Every row count, because a line has no preferred ones.
  double intercept_ = 0;
  double per_row_ = 0;
  double per_context_ = 0;
};

}  // namespace tensorforge::sched
