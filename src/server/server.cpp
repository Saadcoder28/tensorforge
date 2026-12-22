#include "tensorforge/server/server.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <optional>
#include <system_error>
#include <utility>
#include <vector>

#include "tensorforge/error.h"

namespace tensorforge::server {
namespace {

using Clock = std::chrono::steady_clock;

// How often a waiting thread looks for a client that hung up, or for the server stopping.
constexpr std::chrono::milliseconds kPollInterval{100};

constexpr const char* kJson = "application/json";

class Socket {
 public:
  explicit Socket(int handle) : handle_(handle) {}
  ~Socket() {
    if (handle_ >= 0) ::close(handle_);
  }
  Socket(const Socket&) = delete;
  Socket& operator=(const Socket&) = delete;
  int release() { return std::exchange(handle_, -1); }
  int get() const { return handle_; }

 private:
  int handle_;
};

void check_system(bool ok, const std::string& what) {
  if (!ok) throw Error("server: " + what + ": " + std::strerror(errno));
}

template <typename T>
void set_option(int socket, int level, int name, const T& value) {
  ::setsockopt(socket, level, name, &value, sizeof(value));
}

// Returns false if the client is gone or does not accept data in time.
bool send_all(int socket, std::string_view data) {
#ifdef MSG_NOSIGNAL
  constexpr int kFlags = MSG_NOSIGNAL;  // A closed connection must not kill the process.
#else
  constexpr int kFlags = 0;  // macOS: SO_NOSIGPIPE is set on the socket.
#endif
  while (!data.empty()) {
    const ssize_t sent = ::send(socket, data.data(), data.size(), kFlags);
    if (sent < 0 && errno == EINTR) continue;
    if (sent <= 0) return false;
    data.remove_prefix(static_cast<std::size_t>(sent));
  }
  return true;
}

// Whether the client has closed its side. Data that it still sends is dropped.
bool is_disconnected(int socket) {
  char buffer[1024];
  while (true) {
    const ssize_t received = ::recv(socket, buffer, sizeof(buffer), MSG_DONTWAIT);
    if (received == 0) return true;
    if (received < 0) return errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR;
  }
}

// Closes so that the client can read the last response. Closing while unread data is waiting would
// reset the connection and might destroy it.
void finish_sending(int socket) {
  ::shutdown(socket, SHUT_WR);
  const Clock::time_point deadline = Clock::now() + std::chrono::seconds(1);
  while (Clock::now() < deadline && !is_disconnected(socket)) {
    pollfd waiting{socket, POLLIN, 0};
    ::poll(&waiting, 1, static_cast<int>(kPollInterval.count()));
  }
}

int open_listener(const std::string& address, std::uint16_t port, std::uint16_t& actual_port) {
  Socket listener(::socket(AF_INET, SOCK_STREAM, 0));
  check_system(listener.get() >= 0, "socket");
  set_option(listener.get(), SOL_SOCKET, SO_REUSEADDR, 1);
  sockaddr_in name{};
  name.sin_family = AF_INET;
  name.sin_port = htons(port);
  check(::inet_pton(AF_INET, address.c_str(), &name.sin_addr) == 1,
        "server: not an IPv4 address: " + address);
  check_system(::bind(listener.get(), reinterpret_cast<sockaddr*>(&name), sizeof(name)) == 0,
               "cannot listen on " + address + ":" + std::to_string(port));
  check_system(::listen(listener.get(), SOMAXCONN) == 0, "listen");
  socklen_t size = sizeof(name);
  check_system(::getsockname(listener.get(), reinterpret_cast<sockaddr*>(&name), &size) == 0,
               "getsockname");
  actual_port = ntohs(name.sin_port);
  return listener.release();
}

std::int64_t microseconds(double seconds) { return std::llround(seconds * 1e6); }

}  // namespace

// Shared by the connection's thread and the engine's callbacks, whichever lives longer.
struct Server::Exchange {
  std::mutex mutex;
  std::condition_variable changed;
  std::vector<TokenId> tokens;  // Not yet taken by the connection.
  std::optional<GenerationResult> result;
};

Server::Server(const LlamaModel& model, const Tokenizer& tokenizer,
               const sched::LatencyModel& latency, ServerOptions options)
    : tokenizer_(tokenizer), options_(std::move(options)), engine_(model, latency, [this] {
        EngineOptions engine = options_.engine;
        engine.on_iteration = [this,
                               next = options_.engine.on_iteration](const IterationRecord& record) {
          ++metrics_.iterations;
          metrics_.iteration_microseconds += microseconds(record.seconds);
          if (next) next(record);
        };
        return engine;
      }()) {
  check(options_.max_connections > 0 && options_.io_timeout > 0 && options_.default_max_tokens > 0,
        "server: limits must be positive");
  metrics_.free_blocks = engine_.pool().free_blocks();
  listener_ = open_listener(options_.address, options_.port, port_);
  engine_thread_ = std::thread([this] { engine_loop(); });
  accept_thread_ = std::thread([this] { accept_loop(); });
}

Server::~Server() {
  stopping_ = true;
  accept_thread_.join();
  ::close(listener_);
  {
    std::unique_lock lock(connections_mutex_);
    connections_done_.wait(lock, [this] { return connections_ == 0; });
  }
  wake_engine();
  engine_thread_.join();
}

void Server::wake_engine() {
  {
    const std::lock_guard lock(engine_mutex_);
    engine_has_work_ = true;
  }
  engine_wake_.notify_one();
}

void Server::engine_loop() {
  try {
    while (!stopping_) {
      {
        std::unique_lock lock(engine_mutex_);
        engine_wake_.wait(lock, [this] { return engine_has_work_; });
        // Cleared before looking at the queue, so a request that arrives meanwhile sets it again.
        engine_has_work_ = false;
      }
      while (!stopping_ && engine_.step()) {
        metrics_.free_blocks = engine_.pool().free_blocks();
        metrics_.prefix_blocks = engine_.prefix_cache().blocks();
      }
      metrics_.free_blocks = engine_.pool().free_blocks();
      metrics_.prefix_blocks = engine_.prefix_cache().blocks();
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "engine failed: %s\n", error.what());
    failed_ = true;  // The connections notice and answer with an error.
  }
}

void Server::accept_loop() {
  while (!stopping_) {
    pollfd waiting{listener_, POLLIN, 0};
    if (::poll(&waiting, 1, static_cast<int>(kPollInterval.count())) <= 0) continue;
    Socket client(::accept(listener_, nullptr, nullptr));
    if (client.get() < 0) {
      // Out of file handles, most likely. Give running requests time to return some.
      if (errno == EMFILE || errno == ENFILE) std::this_thread::sleep_for(kPollInterval);
      continue;
    }
    timeval timeout{};
    timeout.tv_sec = static_cast<decltype(timeout.tv_sec)>(options_.io_timeout);
    timeout.tv_usec = static_cast<decltype(timeout.tv_usec)>(
        (options_.io_timeout - std::floor(options_.io_timeout)) * 1e6);
    set_option(client.get(), SOL_SOCKET, SO_SNDTIMEO, timeout);
    set_option(client.get(), IPPROTO_TCP, TCP_NODELAY, 1);  // Tokens are small and urgent.
#ifdef SO_NOSIGPIPE
    set_option(client.get(), SOL_SOCKET, SO_NOSIGPIPE, 1);
#endif
    {
      const std::lock_guard lock(connections_mutex_);
      if (connections_ >= options_.max_connections) {
        ++metrics_.rejected;
        // Without waiting for the client, because this thread serves everyone.
        const std::string response = http_response(
            503, kJson, error_json(503, "too many connections"), "Retry-After: 1\r\n");
        [[maybe_unused]] const ssize_t sent =
            ::send(client.get(), response.data(), response.size(), MSG_DONTWAIT);
        continue;
      }
      ++connections_;
    }
    const auto finished = [this] {
      // Notified under the lock: once it is free, the server may be destroyed.
      const std::lock_guard lock(connections_mutex_);
      --connections_;
      connections_done_.notify_all();
    };
    try {
      std::thread([this, finished, handle = client.get()] {
        {
          const Socket socket(handle);
          serve_connection(handle);
        }
        finished();
      }).detach();
      client.release();
    } catch (const std::system_error&) {
      finished();  // No thread could be started. The socket closes here.
    }
  }
}

void Server::serve_connection(int socket) {
  HttpRequestParser parser(options_.http);
  try {
    // One deadline for the whole request, so that a client cannot hold a thread by sending one byte
    // at a time.
    const Clock::time_point deadline =
        Clock::now() + std::chrono::duration_cast<Clock::duration>(
                           std::chrono::duration<double>(options_.io_timeout));
    bool continued = false;
    char buffer[16 * 1024];
    while (parser.state() == HttpRequestParser::State::kHead ||
           parser.state() == HttpRequestParser::State::kBody) {
      if (stopping_) return;
      if (Clock::now() >= deadline) {
        send_all(socket, http_response(408, kJson, error_json(408, "the request took too long")));
        return finish_sending(socket);
      }
      pollfd waiting{socket, POLLIN, 0};
      if (::poll(&waiting, 1, static_cast<int>(kPollInterval.count())) <= 0) continue;
      const ssize_t received = ::recv(socket, buffer, sizeof(buffer), MSG_DONTWAIT);
      if (received == 0) return;
      if (received < 0) {
        if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) continue;
        return;
      }
      parser.feed({buffer, static_cast<std::size_t>(received)});
      if (!continued && parser.expects_continue()) {
        continued = true;
        if (!send_all(socket, "HTTP/1.1 100 Continue\r\n\r\n")) return;
      }
    }
    if (parser.state() == HttpRequestParser::State::kError) {
      send_all(socket, http_response(parser.error_status(), kJson,
                                     error_json(parser.error_status(), parser.error_message())));
    } else {
      handle(socket, parser.request());
    }
    finish_sending(socket);
  } catch (const std::exception& error) {
    // Out of memory, for example. The other connections go on.
    std::fprintf(stderr, "connection failed: %s\n", error.what());
  }
}

void Server::handle(int socket, const HttpRequest& request) {
  const auto reply = [socket](int status, std::string_view type, std::string_view body,
                              std::string_view headers = {}) {
    send_all(socket, http_response(status, type, body, headers));
  };
  const bool completion = request.path == "/v1/completions";
  if (completion || request.path == "/v1/chat/completions") {
    if (request.method != "POST") {
      return reply(405, kJson, error_json(405, "use POST"), "Allow: POST\r\n");
    }
    // Web pages may send other types to any address without asking first. This one makes the
    // browser ask, and since the server never consents, a page cannot use a server on the visitor's
    // machine.
    const std::string* type = request.header("content-type");
    if (type == nullptr || type->substr(0, type->find(';')) != kJson) {
      return reply(415, kJson, error_json(415, "Content-Type must be application/json"));
    }
    return complete(socket, completion ? Endpoint::kCompletions : Endpoint::kChatCompletions,
                    request.body);
  }
  const bool known =
      request.path == "/health" || request.path == "/metrics" || request.path == "/v1/models";
  if (!known) return reply(404, kJson, error_json(404, "no such path"));
  if (request.method != "GET") {
    return reply(405, kJson, error_json(405, "use GET"), "Allow: GET\r\n");
  }
  if (request.path == "/health") {
    return failed_ ? reply(503, kJson, "{\"status\":\"failed\"}")
                   : reply(200, kJson, "{\"status\":\"ok\"}");
  }
  if (request.path == "/metrics") {
    return reply(200, "text/plain; version=0.0.4; charset=utf-8", metrics_text());
  }
  reply(200, kJson, models_json(options_.model_name));
}

void Server::complete(int socket, Endpoint endpoint, const std::string& body) {
  const std::uint64_t number = next_id_++;
  const auto exchange = std::make_shared<Exchange>();
  CompletionRequest request;
  std::optional<Engine::RequestId> id;
  std::int64_t prompt_tokens = 0;
  try {
    request = parse_completion_request(endpoint, body, tokenizer_,
                                       {.max_tokens = options_.default_max_tokens, .seed = number});
    prompt_tokens = static_cast<std::int64_t>(request.prompt.size());
    EngineRequest work;
    work.prompt = std::move(request.prompt);
    work.options = request.options;
    // The engine must never wait for a client, so the callbacks only store and signal.
    work.on_token = [exchange](TokenId token) {
      {
        const std::lock_guard lock(exchange->mutex);
        exchange->tokens.push_back(token);
      }
      exchange->changed.notify_one();
      return true;
    };
    work.on_finish = [exchange](const GenerationResult& result) {
      {
        const std::lock_guard lock(exchange->mutex);
        exchange->result = result;
      }
      exchange->changed.notify_one();
    };
    if (!failed_) id = engine_.submit(std::move(work));
  } catch (const Error& error) {
    ++metrics_.rejected;
    send_all(socket, http_response(400, kJson, error_json(400, error.what())));
    return;
  }
  if (!id) {
    ++metrics_.rejected;
    send_all(socket, http_response(503, kJson,
                                   error_json(503, failed_ ? "the engine has failed"
                                                           : "the queue is full, try again later"),
                                   "Retry-After: 1\r\n"));
    return;
  }
  wake_engine();

  const bool chat = endpoint == Endpoint::kChatCompletions;
  const ResponseInfo info{endpoint, (chat ? "chatcmpl-" : "cmpl-") + std::to_string(number),
                          options_.model_name,
                          std::chrono::duration_cast<std::chrono::seconds>(
                              std::chrono::system_clock::now().time_since_epoch())
                              .count()};
  StreamDecoder decoder(tokenizer_);
  StopMatcher matcher(std::move(request.stop));
  std::size_t used_tokens = 0;  // Up to the one that completed a stop string.
  std::string text;             // Not yet sent.
  std::optional<GenerationResult> result;
  bool connected = true;
  if (request.stream) {
    connected = send_all(socket, event_stream_head() + (chat ? event(start_chunk_json(info)) : ""));
  }
  while (connected && !result) {
    std::vector<TokenId> tokens;
    {
      std::unique_lock lock(exchange->mutex);
      exchange->changed.wait_for(lock, kPollInterval,
                                 [&] { return !exchange->tokens.empty() || exchange->result; });
      tokens.swap(exchange->tokens);
      result = exchange->result;
    }
    if (!result && (failed_ || stopping_)) break;
    for (TokenId token : tokens) {
      if (matcher.stopped()) break;
      text += matcher.push(decoder.push(token));
      ++used_tokens;
      if (matcher.stopped()) {
        // The engine compares tokens, not text. It confirms by finishing the request.
        engine_.cancel(*id);
        wake_engine();
      }
    }
    if (result && !matcher.stopped()) text += matcher.push(decoder.finish()) + matcher.finish();
    if (request.stream && !text.empty()) {
      connected = send_all(socket, event(text_chunk_json(info, text)));
      text.clear();
    }
    if (connected && !result) connected = !is_disconnected(socket);
  }

  if (!connected) {
    engine_.cancel(*id);
    wake_engine();
    ++metrics_.cancelled;
    return;
  }
  if (!result) {
    engine_.cancel(*id);
    const std::string error =
        error_json(503, stopping_ ? "the server is stopping" : "the engine has failed");
    send_all(socket, request.stream ? event(error) : http_response(503, kJson, error));
    ++metrics_.cancelled;
    return;
  }
  if (matcher.stopped()) {
    result->finish_reason = FinishReason::kStopToken;
    result->tokens.resize(used_tokens);  // The engine may have been a few tokens ahead.
  }
  ++metrics_.completed;
  metrics_.prompt_tokens += prompt_tokens;
  metrics_.cached_prompt_tokens += result->cached_prompt_tokens;
  metrics_.generated_tokens += static_cast<std::int64_t>(result->tokens.size());
  ++metrics_.first_tokens;
  metrics_.first_token_microseconds += microseconds(result->time_to_first_token.count());
  if (!request.stream) {
    send_all(socket,
             http_response(200, kJson, completion_json(info, text, prompt_tokens, *result)));
    return;
  }
  std::string end = event(end_chunk_json(info, result->finish_reason));
  if (request.include_usage) end += event(usage_chunk_json(info, prompt_tokens, *result));
  send_all(socket, end + event("[DONE]"));
}

std::string Server::metrics_text() const {
  std::string text;
  const auto add = [&text](const char* name, const char* type, double value) {
    char line[256];
    std::snprintf(line, sizeof(line), "# TYPE tensorforge_%s %s\ntensorforge_%s %.15g\n", name,
                  type, name, value);
    text += line;
  };
  const auto count = [](const std::atomic<std::int64_t>& value) {
    return static_cast<double>(value.load());
  };
  add("requests_completed_total", "counter", count(metrics_.completed));
  add("requests_cancelled_total", "counter", count(metrics_.cancelled));
  add("requests_rejected_total", "counter", count(metrics_.rejected));
  add("prompt_tokens_total", "counter", count(metrics_.prompt_tokens));
  add("cached_prompt_tokens_total", "counter", count(metrics_.cached_prompt_tokens));
  add("generated_tokens_total", "counter", count(metrics_.generated_tokens));
  add("iterations_total", "counter", count(metrics_.iterations));
  add("iteration_seconds_total", "counter", 1e-6 * count(metrics_.iteration_microseconds));
  add("cache_blocks", "gauge", static_cast<double>(engine_.pool().total_blocks()));
  add("cache_blocks_free", "gauge", count(metrics_.free_blocks));
  add("cache_blocks_prefix", "gauge", count(metrics_.prefix_blocks));
  char summary[256];
  std::snprintf(summary, sizeof(summary),
                "# TYPE tensorforge_time_to_first_token_seconds summary\n"
                "tensorforge_time_to_first_token_seconds_sum %.15g\n"
                "tensorforge_time_to_first_token_seconds_count %.15g\n",
                1e-6 * count(metrics_.first_token_microseconds), count(metrics_.first_tokens));
  return text + summary;
}

}  // namespace tensorforge::server
