#include "tensorforge/sched/linear_profile.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <utility>

#include "tensorforge/error.h"

namespace tensorforge::sched {
namespace {

constexpr std::string_view kHeader = "kernel,in_dim,out_dim,calls,rows,median_us,p10_us,p90_us";

// Seconds that `calls` consecutive calls take, including the wait for the device.
double time_calls(Backend& backend, const Tensor& x, const Tensor& weight, const Tensor& out,
                  std::int64_t calls) {
  backend.synchronize();
  const auto start = std::chrono::steady_clock::now();
  for (std::int64_t i = 0; i < calls; ++i) backend.linear(x, weight, out);
  backend.synchronize();
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

// The nearest sample to a quantile of an ascending list.
double quantile(const std::vector<double>& sorted, double q) {
  return sorted[static_cast<std::size_t>(std::lround(q * static_cast<double>(sorted.size() - 1)))];
}

// Ordinary values, so that no kernel meets zeros or denormals that it might treat specially.
Tensor filled_matrix(Backend& backend, std::int64_t rows, std::int64_t columns) {
  const Tensor host = make_host_tensor(DType::kF32, {rows, columns});
  std::int64_t i = 0;
  for (float& value : host.host<float>()) value = static_cast<float>(i++ % 17 - 8) / 8.0f;
  return backend.upload(host);
}

std::string_view take_until(std::string_view& text, char separator) {
  const std::size_t end = text.find(separator);
  const std::string_view part = text.substr(0, end);
  text = end == std::string_view::npos ? std::string_view() : text.substr(end + 1);
  return part;
}

std::int64_t take_count(std::string_view& line) {
  const std::string_view field = take_until(line, ',');
  std::int64_t value = 0;
  const auto [end, error] = std::from_chars(field.data(), field.data() + field.size(), value);
  check(error == std::errc() && end == field.data() + field.size() && value > 0,
        "profile: invalid count " + std::string(field));
  return value;
}

double take_seconds(std::string_view& line) {
  const std::string field(take_until(line, ','));
  char* end = nullptr;
  const double value = std::strtod(field.c_str(), &end);
  check(!field.empty() && end == field.c_str() + field.size() && std::isfinite(value) && value > 0,
        "profile: invalid duration " + field);
  return value * 1e-6;
}

}  // namespace

std::vector<LinearShape> linear_shapes(const ModelConfig& c) {
  const std::int64_t query = c.heads * c.head_dim;
  const std::int64_t kv = c.kv_heads * c.head_dim;
  const std::pair<std::int64_t, std::int64_t> products[] = {
      {c.hidden_size, query},                // Query projection
      {c.hidden_size, kv},                   // Key
      {c.hidden_size, kv},                   // Value
      {query, c.hidden_size},                // Attention output
      {c.hidden_size, c.intermediate_size},  // Gate
      {c.hidden_size, c.intermediate_size},  // Up
      {c.intermediate_size, c.hidden_size},  // Down
  };
  std::vector<LinearShape> shapes;
  for (const auto& [in_dim, out_dim] : products) {
    const auto same = std::find_if(shapes.begin(), shapes.end(), [&](const LinearShape& shape) {
      return shape.in_dim == in_dim && shape.out_dim == out_dim;
    });
    if (same != shapes.end()) {
      same->calls += c.layers;
    } else {
      shapes.push_back({in_dim, out_dim, c.layers});
    }
  }
  return shapes;
}

std::vector<std::int64_t> profile_rows(std::int64_t max_rows) {
  check(max_rows >= 64, "profile_rows: needs at least 64 rows");
  std::vector<std::int64_t> rows = {1, 2, 4, 8, 16, 32, 48, 63};
  for (std::int64_t edge = 64; edge <= max_rows; edge += 64) {
    rows.push_back(edge);
    if (edge + 1 <= max_rows) rows.push_back(edge + 1);
  }
  return rows;
}

std::vector<LinearTiming> measure_linear(Backend& backend, std::span<const LinearShape> shapes,
                                         std::span<const std::int64_t> rows,
                                         const MeasureOptions& options) {
  check(!shapes.empty() && !rows.empty(), "measure_linear: nothing to measure");
  check(options.rounds > 0, "measure_linear: needs at least one round");
  std::vector<std::string> kernels = options.kernels;
  if (kernels.empty()) {
    for (std::string_view name : backend.variants(Op::kLinear)) kernels.emplace_back(name);
  }

  struct Point {
    std::size_t kernel;
    std::size_t shape;
    std::int64_t rows;
    std::int64_t calls = 1;  // Per sample.
    std::vector<double> samples = {};
  };
  std::vector<Point> points;
  for (std::size_t kernel = 0; kernel < kernels.size(); ++kernel) {
    for (std::size_t shape = 0; shape < shapes.size(); ++shape) {
      for (std::int64_t count : rows) points.push_back({kernel, shape, count});
    }
  }

  const std::int64_t max_rows = *std::max_element(rows.begin(), rows.end());
  struct Operands {
    Tensor x, weight, out;
  };
  std::vector<Operands> operands;
  for (const LinearShape& shape : shapes) {
    operands.push_back({filled_matrix(backend, max_rows, shape.in_dim),
                        filled_matrix(backend, shape.out_dim, shape.in_dim),
                        backend.allocate(DType::kF32, {max_rows, shape.out_dim})});
  }

  // Round 0 warms up and finds how many calls make a sample. It is not recorded.
  for (int round = 0; round <= options.rounds; ++round) {
    for (Point& point : points) {
      const Operands& o = operands[point.shape];
      backend.select_variant(Op::kLinear, kernels[point.kernel]);
      const auto sample = [&] {
        return time_calls(backend, o.x.slice(0, point.rows), o.weight, o.out.slice(0, point.rows),
                          point.calls);
      };
      if (round == 0) {
        while (sample() < options.sample_seconds) point.calls *= 2;
      } else {
        point.samples.push_back(sample() / static_cast<double>(point.calls));
      }
    }
    if (round > 0 && options.on_round) options.on_round(round);
  }
  backend.select_variant(Op::kLinear, backend.variants(Op::kLinear).front());

  std::vector<LinearTiming> timings;
  for (Point& point : points) {
    std::sort(point.samples.begin(), point.samples.end());
    timings.push_back({kernels[point.kernel], shapes[point.shape], point.rows,
                       quantile(point.samples, 0.5), quantile(point.samples, 0.1),
                       quantile(point.samples, 0.9)});
  }
  return timings;
}

std::string to_csv(std::span<const LinearTiming> timings) {
  std::string text(kHeader);
  text += '\n';
  for (const LinearTiming& t : timings) {
    char numbers[160];
    std::snprintf(numbers, sizeof(numbers), ",%lld,%lld,%lld,%lld,%.4f,%.4f,%.4f\n",
                  static_cast<long long>(t.shape.in_dim), static_cast<long long>(t.shape.out_dim),
                  static_cast<long long>(t.shape.calls), static_cast<long long>(t.rows),
                  1e6 * t.median, 1e6 * t.p10, 1e6 * t.p90);
    text += t.kernel + numbers;
  }
  return text;
}

std::vector<LinearTiming> timings_from_csv(std::string_view text) {
  std::vector<LinearTiming> timings;
  bool header = false;
  while (!text.empty()) {
    std::string_view line = take_until(text, '\n');
    if (line.empty() || line.front() == '#') continue;
    if (!header) {
      check(line == kHeader, "profile: unexpected header " + std::string(line));
      header = true;
      continue;
    }
    LinearTiming timing;
    timing.kernel = take_until(line, ',');
    timing.shape.in_dim = take_count(line);
    timing.shape.out_dim = take_count(line);
    timing.shape.calls = take_count(line);
    timing.rows = take_count(line);
    timing.median = take_seconds(line);
    timing.p10 = take_seconds(line);
    timing.p90 = take_seconds(line);
    check(!timing.kernel.empty() && line.empty(), "profile: malformed line");
    timings.push_back(std::move(timing));
  }
  check(!timings.empty(), "profile: no timings");
  return timings;
}

LatencyTable linear_latency_table(std::span<const LinearTiming> timings) {
  std::vector<std::string> kernels;  // In the order of the file.
  std::vector<LinearShape> shapes;
  std::vector<std::int64_t> rows;
  const auto add_new = [](auto& list, const auto& value) {
    if (std::find(list.begin(), list.end(), value) == list.end()) list.push_back(value);
  };
  struct Sum {
    double seconds = 0;
    std::size_t shapes = 0;
  };
  std::map<std::pair<std::string, std::int64_t>, Sum> sums;
  for (const LinearTiming& t : timings) {
    add_new(kernels, t.kernel);
    add_new(shapes, t.shape);
    add_new(rows, t.rows);
    Sum& sum = sums[{t.kernel, t.rows}];
    sum.seconds += t.median * static_cast<double>(t.shape.calls);
    ++sum.shapes;
  }
  std::sort(rows.begin(), rows.end());
  const auto seconds = [&](std::size_t kernel, const Load& load) {
    const auto found = sums.find({kernels[kernel], load.rows});
    check(found != sums.end() && found->second.shapes == shapes.size(),
          "profile: " + kernels[kernel] + " was not measured exactly once per shape at " +
              std::to_string(load.rows) + " rows");
    return found->second.seconds;
  };
  return LatencyTable(kernels, rows, {0, 1}, seconds);
}

}  // namespace tensorforge::sched
