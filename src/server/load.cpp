#include "tensorforge/server/load.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <random>
#include <string_view>
#include <thread>
#include <vector>

#include "tensorforge/error.h"
#include "tensorforge/json.h"

namespace tensorforge::server {
namespace {

using Clock = std::chrono::steady_clock;

struct Outcome {
  enum class Status { kFailed, kRejected, kCompleted } status = Status::kFailed;
  Clock::time_point first_text;
  Clock::time_point last_text;
  std::int64_t tokens = 0;
};

class Connection {
 public:
  Connection() : handle_(::socket(AF_INET, SOCK_STREAM, 0)) {}
  ~Connection() {
    if (handle_ >= 0) ::close(handle_);
  }
  Connection(const Connection&) = delete;
  Connection& operator=(const Connection&) = delete;

  bool open(const sockaddr_in& server, double timeout) {
    if (handle_ < 0) return false;
    timeval limit{};
    limit.tv_sec = static_cast<decltype(limit.tv_sec)>(timeout);
    limit.tv_usec =
        static_cast<decltype(limit.tv_usec)>((timeout - static_cast<double>(limit.tv_sec)) * 1e6);
    const int on = 1;
    ::setsockopt(handle_, SOL_SOCKET, SO_RCVTIMEO, &limit, sizeof(limit));
    ::setsockopt(handle_, SOL_SOCKET, SO_SNDTIMEO, &limit, sizeof(limit));
    ::setsockopt(handle_, IPPROTO_TCP, TCP_NODELAY, &on, sizeof(on));
#ifdef SO_NOSIGPIPE
    ::setsockopt(handle_, SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof(on));
#endif
    return ::connect(handle_, reinterpret_cast<const sockaddr*>(&server), sizeof(server)) == 0;
  }

  bool send(std::string_view data) {
#ifdef MSG_NOSIGNAL
    constexpr int kFlags = MSG_NOSIGNAL;
#else
    constexpr int kFlags = 0;
#endif
    while (!data.empty()) {
      const ssize_t sent = ::send(handle_, data.data(), data.size(), kFlags);
      if (sent < 0 && errno == EINTR) continue;
      if (sent <= 0) return false;
      data.remove_prefix(static_cast<std::size_t>(sent));
    }
    return true;
  }

  // Returns everything up to `separator` and removes it from the input, together with the
  // separator. Returns false at the end of the connection.
  bool read_until(std::string_view separator, std::string& part) {
    while (true) {
      const std::size_t end = received_.find(separator);
      if (end != std::string::npos) {
        part = received_.substr(0, end);
        received_.erase(0, end + separator.size());
        return true;
      }
      char buffer[4096];
      const ssize_t count = ::recv(handle_, buffer, sizeof(buffer), 0);
      if (count < 0 && errno == EINTR) continue;
      if (count <= 0) return false;
      received_.append(buffer, static_cast<std::size_t>(count));
    }
  }

 private:
  int handle_;
  std::string received_;
};

std::string request_text(const std::vector<std::int32_t>& prompt, std::int64_t max_tokens) {
  std::string body = "{\"prompt\":[";
  for (std::size_t i = 0; i < prompt.size(); ++i) {
    if (i > 0) body += ',';
    body += std::to_string(prompt[i]);
  }
  body += "],\"max_tokens\":" + std::to_string(max_tokens) +
          ",\"temperature\":0,\"ignore_eos\":true,\"stream\":true,"
          "\"stream_options\":{\"include_usage\":true}}";
  return "POST /v1/completions HTTP/1.1\r\nHost: load\r\nContent-Type: application/json\r\n"
         "Content-Length: " +
         std::to_string(body.size()) + "\r\n\r\n" + body;
}

Outcome send_request(const sockaddr_in& server, const std::string& request, double timeout) {
  Outcome outcome;
  Connection connection;
  std::string part;
  if (!connection.open(server, timeout) || !connection.send(request) ||
      !connection.read_until("\r\n\r\n", part)) {
    return outcome;
  }
  if (part.starts_with("HTTP/1.1 503")) outcome.status = Outcome::Status::kRejected;
  if (!part.starts_with("HTTP/1.1 200")) return outcome;

  bool has_text = false;
  while (connection.read_until("\n\n", part)) {
    const Clock::time_point now = Clock::now();
    if (!part.starts_with("data: ")) return outcome;
    const std::string_view data = std::string_view(part).substr(6);
    if (data == "[DONE]") {
      if (has_text && outcome.tokens > 0) outcome.status = Outcome::Status::kCompleted;
      return outcome;
    }
    const json::Value chunk = json::parse(data);
    if (const json::Value* usage = chunk.find_set("usage")) {
      outcome.tokens = usage->at("completion_tokens").as_int();
      continue;
    }
    // An error in the middle of a stream has no choices.
    const json::Value* choices = chunk.find_set("choices");
    if (choices == nullptr || choices->as_array().empty()) return outcome;
    if (choices->as_array()[0].at("text").as_string().empty()) continue;
    if (!has_text) outcome.first_text = now;
    has_text = true;
    outcome.last_text = now;
  }
  return outcome;
}

}  // namespace

LoadResult run_load(std::span<const sched::SimulatedRequest> workload, const LoadOptions& options) {
  check(options.first_token_id >= 0 && options.first_token_id <= options.last_token_id,
        "load: invalid range of token ids");
  check(options.shared_tokens >= 0 && options.timeout > 0, "load: invalid options");
  sockaddr_in server{};
  server.sin_family = AF_INET;
  server.sin_port = htons(options.port);
  check(::inet_pton(AF_INET, options.address.c_str(), &server.sin_addr) == 1,
        "load: not an IPv4 address: " + options.address);

  // Everything is prepared before the clock starts, so that it does not delay any request.
  std::mt19937_64 random(options.seed);
  const auto choices =
      static_cast<std::uint64_t>(options.last_token_id - options.first_token_id) + 1;
  const auto next_token = [&] {
    return options.first_token_id + static_cast<std::int32_t>(random() % choices);
  };
  std::vector<std::int32_t> shared(static_cast<std::size_t>(options.shared_tokens));
  std::ranges::generate(shared, next_token);
  std::vector<std::string> requests;
  for (const sched::SimulatedRequest& request : workload) {
    check(request.prompt_tokens > 0 && request.output_tokens > 0, "load: empty request");
    std::vector<std::int32_t> prompt(static_cast<std::size_t>(request.prompt_tokens));
    std::ranges::generate(prompt, next_token);
    std::copy_n(shared.begin(), std::min(shared.size(), prompt.size()), prompt.begin());
    requests.push_back(request_text(prompt, request.output_tokens));
  }

  std::vector<Outcome> outcomes(workload.size());
  std::vector<std::thread> threads;
  threads.reserve(workload.size());
  const Clock::time_point start = Clock::now();
  const auto due = [&](std::size_t i) {
    return start + std::chrono::duration_cast<Clock::duration>(
                       std::chrono::duration<double>(workload[i].arrival));
  };
  for (std::size_t i = 0; i < workload.size(); ++i) {
    std::this_thread::sleep_until(due(i));
    threads.emplace_back([&, i] {
      try {
        outcomes[i] = send_request(server, requests[i], options.timeout);
      } catch (const Error&) {  // The server sent something else than expected.
        outcomes[i].status = Outcome::Status::kFailed;
      }
    });
  }
  for (std::thread& thread : threads) thread.join();

  LoadResult result;
  const auto seconds = [](Clock::duration duration) {
    return std::chrono::duration<double>(duration).count();
  };
  result.duration = seconds(Clock::now() - start);
  std::vector<double> first_token;
  std::vector<double> time_per_token;
  std::int64_t tokens = 0;
  for (std::size_t i = 0; i < outcomes.size(); ++i) {
    const Outcome& outcome = outcomes[i];
    if (outcome.status == Outcome::Status::kRejected) ++result.rejected;
    if (outcome.status == Outcome::Status::kFailed) ++result.failed;
    if (outcome.status != Outcome::Status::kCompleted) continue;
    ++result.completed;
    tokens += outcome.tokens;
    const double first = seconds(outcome.first_text - due(i));
    double interval = 0;
    if (outcome.tokens > 1) {
      interval =
          seconds(outcome.last_text - outcome.first_text) / static_cast<double>(outcome.tokens - 1);
      time_per_token.push_back(interval);
    }
    first_token.push_back(first);
    if (first <= options.first_token_target && interval <= options.token_target) {
      ++result.met_targets;
    }
  }
  result.goodput = static_cast<double>(result.met_targets) / result.duration;
  result.output_tokens_per_second = static_cast<double>(tokens) / result.duration;
  result.first_token = sched::percentiles(std::move(first_token));
  result.time_per_token = sched::percentiles(std::move(time_per_token));
  return result;
}

}  // namespace tensorforge::server
