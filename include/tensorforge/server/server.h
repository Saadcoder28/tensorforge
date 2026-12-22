#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>

#include "tensorforge/engine.h"
#include "tensorforge/server/api.h"
#include "tensorforge/server/http.h"
#include "tensorforge/tokenizer.h"

namespace tensorforge::server {

struct ServerOptions {
  std::string address = "127.0.0.1";  // An IPv4 address. There is no authentication or TLS.
  std::uint16_t port = 8080;          // Zero picks a free one.
  std::string model_name = "tensorforge";
  std::int64_t default_max_tokens = 256;
  int max_connections = 256;
  double io_timeout = 10;  // Seconds that a client may take to send its request or accept data.
  HttpLimits http = {};
  EngineOptions engine = {};
};

// Serves one model over HTTP:
//   POST /v1/completions, POST /v1/chat/completions   as in OpenAI's API, also streaming
//   GET /v1/models   GET /health   GET /metrics (Prometheus text format)
//
// One thread runs the engine, one accepts connections, and each connection has its own. When a
// client disconnects, its request is cancelled and its cache memory is freed.
class Server {
 public:
  // Starts serving. `model`, `tokenizer` and `latency` must outlive the server.
  Server(const LlamaModel& model, const Tokenizer& tokenizer, const sched::LatencyModel& latency,
         ServerOptions options);
  // Stops accepting, breaks off requests that are still running and waits for all threads.
  ~Server();
  Server(const Server&) = delete;
  Server& operator=(const Server&) = delete;

  std::uint16_t port() const { return port_; }

 private:
  struct Exchange;  // Carries tokens from the engine to one connection.

  struct Metrics {
    std::atomic<std::int64_t> completed = 0;
    std::atomic<std::int64_t> cancelled = 0;
    std::atomic<std::int64_t> rejected = 0;
    std::atomic<std::int64_t> prompt_tokens = 0;
    std::atomic<std::int64_t> cached_prompt_tokens = 0;
    std::atomic<std::int64_t> generated_tokens = 0;
    std::atomic<std::int64_t> iterations = 0;
    std::atomic<std::int64_t> iteration_microseconds = 0;
    std::atomic<std::int64_t> first_tokens = 0;
    std::atomic<std::int64_t> first_token_microseconds = 0;
    std::atomic<std::int64_t> free_blocks = 0;
    std::atomic<std::int64_t> prefix_blocks = 0;
  };

  void engine_loop();
  void accept_loop();
  void serve_connection(int socket);
  void handle(int socket, const HttpRequest& request);
  void complete(int socket, Endpoint endpoint, const std::string& body);
  void wake_engine();
  std::string metrics_text() const;

  const Tokenizer& tokenizer_;
  ServerOptions options_;
  Metrics metrics_;
  Engine engine_;
  int listener_ = -1;
  std::uint16_t port_ = 0;
  std::atomic<bool> stopping_ = false;
  std::atomic<bool> failed_ = false;  // The engine threw, and serves no more requests.
  std::atomic<std::uint64_t> next_id_ = 0;

  std::mutex engine_mutex_;
  std::condition_variable engine_wake_;
  bool engine_has_work_ = false;

  std::mutex connections_mutex_;
  std::condition_variable connections_done_;
  int connections_ = 0;

  std::thread engine_thread_;
  std::thread accept_thread_;
};

}  // namespace tensorforge::server
