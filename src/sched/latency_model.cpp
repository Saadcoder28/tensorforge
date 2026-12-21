#include "tensorforge/sched/latency_model.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <utility>

#include "tensorforge/error.h"

namespace tensorforge::sched {
namespace {

void check_axis(const std::vector<std::int64_t>& axis) {
  check(axis.size() >= 2, "LatencyTable: each axis needs at least two points");
  check(std::adjacent_find(axis.begin(), axis.end(), std::greater_equal<>()) == axis.end(),
        "LatencyTable: axes must be strictly ascending");
}

// The grid segment that contains `value`, or the nearest one, and the position within it.
std::pair<std::size_t, double> locate(const std::vector<std::int64_t>& axis, std::int64_t value) {
  const auto above = std::upper_bound(axis.begin() + 1, axis.end() - 1, value);
  const auto low = static_cast<std::size_t>(above - axis.begin()) - 1;
  const double width = static_cast<double>(axis[low + 1] - axis[low]);
  return {low, static_cast<double>(value - axis[low]) / width};
}

// Solves a 3 x 3 system by Gaussian elimination with partial pivoting.
std::array<double, 3> solve(std::array<std::array<double, 4>, 3> system) {
  for (std::size_t column = 0; column < 3; ++column) {
    std::size_t pivot = column;
    for (std::size_t row = column + 1; row < 3; ++row) {
      if (std::abs(system[row][column]) > std::abs(system[pivot][column])) pivot = row;
    }
    std::swap(system[column], system[pivot]);
    check(std::abs(system[column][column]) > 1e-12, "LinearModel: the measurements are degenerate");
    for (std::size_t row = 0; row < 3; ++row) {
      if (row == column) continue;
      const double factor = system[row][column] / system[column][column];
      for (std::size_t i = column; i < 4; ++i) system[row][i] -= factor * system[column][i];
    }
  }
  return {system[0][3] / system[0][0], system[1][3] / system[1][1], system[2][3] / system[2][2]};
}

}  // namespace

std::size_t LatencyModel::fastest_kernel(const Load& load) const {
  std::size_t best = 0;
  for (std::size_t kernel = 1; kernel < kernels().size(); ++kernel) {
    if (seconds(kernel, load) < seconds(best, load)) best = kernel;
  }
  return best;
}

LatencyTable::LatencyTable(std::vector<std::string> kernels, std::vector<std::int64_t> rows,
                           std::vector<std::int64_t> context, const LatencyFunction& measure)
    : kernels_(std::move(kernels)), rows_(std::move(rows)), context_(std::move(context)) {
  check(!kernels_.empty(), "LatencyTable: no kernels");
  check_axis(rows_);
  check_axis(context_);
  seconds_.resize(kernels_.size() * rows_.size() * context_.size());
  for (std::size_t k = 0; k < kernels_.size(); ++k) {
    for (std::size_t r = 0; r < rows_.size(); ++r) {
      for (std::size_t c = 0; c < context_.size(); ++c) {
        const double duration = measure(k, {rows_[r], context_[c]});
        check(std::isfinite(duration) && duration > 0, "LatencyTable: durations must be positive");
        cell(k, r, c) = duration;
      }
    }
  }
}

double& LatencyTable::cell(std::size_t kernel, std::size_t row, std::size_t context) {
  return seconds_[(kernel * rows_.size() + row) * context_.size() + context];
}
double LatencyTable::cell(std::size_t kernel, std::size_t row, std::size_t context) const {
  return seconds_[(kernel * rows_.size() + row) * context_.size() + context];
}

double LatencyTable::seconds(std::size_t kernel, const Load& load) const {
  check(kernel < kernels_.size(), "LatencyTable: no such kernel");
  const auto [r, row_part] = locate(rows_, load.rows);
  const auto [c, context_part] = locate(context_, load.context);
  const double low = std::lerp(cell(kernel, r, c), cell(kernel, r, c + 1), context_part);
  const double high = std::lerp(cell(kernel, r + 1, c), cell(kernel, r + 1, c + 1), context_part);
  return std::lerp(low, high, row_part);
}

LatencyTable LatencyTable::running_maximum() const {
  LatencyTable result = *this;
  for (std::size_t k = 0; k < kernels_.size(); ++k) {
    for (std::size_t r = 1; r < rows_.size(); ++r) {
      for (std::size_t c = 0; c < context_.size(); ++c) {
        result.cell(k, r, c) = std::max(result.cell(k, r, c), result.cell(k, r - 1, c));
      }
    }
  }
  return result;
}

LinearModel::LinearModel(const LatencyTable& table, std::span<const std::int64_t> context) {
  // Normal equations for the features (1, rows, context), scaled to keep them well conditioned.
  constexpr double kScale = 1e-3;
  std::array<std::array<double, 4>, 3> normal{};
  for (std::int64_t rows : table.candidate_rows()) {
    for (std::int64_t tokens : context) {
      const Load load{rows, tokens};
      const double duration = table.seconds(table.fastest_kernel(load), load);
      const std::array<double, 4> sample = {1.0, kScale * static_cast<double>(rows),
                                            kScale * static_cast<double>(tokens), duration};
      for (std::size_t i = 0; i < 3; ++i) {
        for (std::size_t j = 0; j < 4; ++j) normal[i][j] += sample[i] * sample[j];
      }
    }
  }
  const auto [intercept, per_row, per_context] = solve(normal);
  intercept_ = intercept;
  per_row_ = per_row * kScale;
  per_context_ = per_context * kScale;
  rows_.resize(static_cast<std::size_t>(table.candidate_rows().back()));
  std::iota(rows_.begin(), rows_.end(), 1);
}

double LinearModel::seconds(std::size_t, const Load& load) const {
  return intercept_ + per_row_ * static_cast<double>(load.rows) +
         per_context_ * static_cast<double>(load.context);
}

}  // namespace tensorforge::sched
