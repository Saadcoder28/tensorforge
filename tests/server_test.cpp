// The whole server over real sockets on the loopback interface.

#include "tensorforge/server/server.h"

#include <arpa/inet.h>
#include <gtest/gtest.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "tensorforge/cpu/cpu_backend.h"
#include "tensorforge/error.h"
#include "tensorforge/json.h"
#include "tensorforge/server/load.h"

namespace tensorforge::server {
namespace {

class Client {
 public:
  explicit Client(std::uint16_t port) : socket_(::socket(AF_INET, SOCK_STREAM, 0)) {
    const timeval timeout{60, 0};  // A hanging server fails the test instead of blocking it.
    ::setsockopt(socket_, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
#ifdef SO_NOSIGPIPE
    const int on = 1;
    ::setsockopt(socket_, SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof(on));
#endif
    sockaddr_in name{};
    name.sin_family = AF_INET;
    name.sin_port = htons(port);
    ::inet_pton(AF_INET, "127.0.0.1", &name.sin_addr);
    if (::connect(socket_, reinterpret_cast<sockaddr*>(&name), sizeof(name)) != 0) {
      throw Error("cannot connect");
    }
  }
  ~Client() { ::close(socket_); }
  Client(const Client&) = delete;
  Client& operator=(const Client&) = delete;

  void send(const std::string& text) const {
#ifdef MSG_NOSIGNAL
    ::send(socket_, text.data(), text.size(), MSG_NOSIGNAL);
#else
    ::send(socket_, text.data(), text.size(), 0);
#endif
  }
  void post(const std::string& path, const std::string& body,
            const std::string& type = "application/json") const {
    send("POST " + path + " HTTP/1.1\r\nHost: x\r\nContent-Type: " + type +
         "\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body);
  }
  // Reads until `text` has arrived, or until the server closes the connection if it is empty.
  std::string read_until(const std::string& text = {}) {
    char buffer[4096];
    while (text.empty() || received_.find(text) == std::string::npos) {
      const ssize_t count = ::recv(socket_, buffer, sizeof(buffer), 0);
      if (count < 0) ADD_FAILURE() << "receiving failed after: " << received_;
      if (count <= 0) break;
      received_.append(buffer, static_cast<std::size_t>(count));
    }
    return received_;
  }

 private:
  int socket_;
  std::string received_;
};

int status(const std::string& response) { return std::stoi(response.substr(9, 3)); }
std::string body(const std::string& response) {
  return response.substr(response.find("\r\n\r\n") + 4);
}

std::vector<std::string> events(const std::string& response) {
  std::vector<std::string> result;
  std::string rest = body(response);
  while (!rest.empty()) {
    const std::size_t end = rest.find("\n\n");
    if (rest.rfind("data: ", 0) != 0 || end == std::string::npos) {
      ADD_FAILURE() << "malformed event: " << rest;
      break;
    }
    result.push_back(rest.substr(6, end - 6));
    rest.erase(0, end + 2);
  }
  return result;
}

class ServerTest : public testing::Test {
 protected:
  ServerOptions options() const {
    ServerOptions options;
    options.port = 0;
    options.model_name = "tiny";
    options.engine.cache_blocks = 64;
    options.engine.block_tokens = 8;
    return options;
  }
  std::unique_ptr<Server> start(const ServerOptions& options) const {
    return std::make_unique<Server>(model_, tokenizer_, latency_, options);
  }
  static std::string post(const Server& server, const std::string& path, const std::string& json) {
    Client client(server.port());
    client.post(path, json);
    return client.read_until();
  }
  static std::string get(const Server& server, const std::string& path) {
    Client client(server.port());
    client.send("GET " + path + " HTTP/1.1\r\n\r\n");
    return client.read_until();
  }
  static double metric(const Server& server, const std::string& name) {
    const std::string text = "\n" + body(get(server, "/metrics"));
    const std::string key = "\ntensorforge_" + name + " ";
    const std::size_t at = text.find(key);
    if (at == std::string::npos) throw Error("no metric " + name);
    return std::stod(text.substr(at + key.size()));
  }
  static void wait_for(const std::function<bool()>& condition) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (!condition()) {
      ASSERT_LT(std::chrono::steady_clock::now(), deadline);
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
  }
  // Every cache block is free or holds a remembered prefix.
  static void wait_until_idle(const Server& server) {
    wait_for([&] {
      return metric(server, "cache_blocks_free") + metric(server, "cache_blocks_prefix") ==
             metric(server, "cache_blocks");
    });
  }
  std::string expected_text(const std::string& prompt, std::int64_t tokens) const {
    GenerationOptions options;
    options.max_new_tokens = tokens;
    options.ignore_eos = true;
    StreamDecoder decoder(tokenizer_);
    std::string text;
    for (TokenId token :
         generate(model_, tokenizer_.encode(prompt, ControlTokens::kAsText), options).tokens) {
      text += decoder.push(token);
    }
    text += decoder.finish();
    // The same replacement of incomplete characters that a client sees.
    return json::parse(json::quote(text)).as_string();
  }

  const std::filesystem::path directory_ =
      std::filesystem::path(TENSORFORGE_FIXTURE_DIR) / "tiny_llama";
  cpu::CpuBackend backend_{2};
  Tokenizer tokenizer_{directory_ / "tokenizer.json"};
  LlamaModel model_ = LlamaModel::load(directory_, backend_);
  sched::LatencyTable latency_{
      {"tiled"}, {1, 2}, {0, 1}, [](std::size_t, const sched::Load&) { return 1.0; }};
};

constexpr const char* kLongRequest =
    R"({"prompt":"Hello","max_tokens":200,"temperature":0,"ignore_eos":true,"stream":true})";

TEST_F(ServerTest, CompletesLikeTheGenerator) {
  const auto server = start(options());
  const std::string response =
      post(*server, "/v1/completions",
           R"({"prompt":"Hello world","max_tokens":12,"temperature":0,"ignore_eos":true})");
  ASSERT_EQ(status(response), 200) << response;
  const json::Value json = json::parse(body(response));
  EXPECT_EQ(json.at("choices").as_array()[0].at("text").as_string(),
            expected_text("Hello world", 12));
  EXPECT_EQ(json.at("usage").at("completion_tokens").as_int(), 12);
}

TEST_F(ServerTest, EndsAtAStopString) {
  ServerOptions slow = options();
  slow.engine.on_iteration = [](const IterationRecord&) {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  };
  // The fast engine gets ahead of the connection, and the slow one shows that it stops early.
  const auto fast_server = start(options());
  const auto slow_server = start(slow);
  const std::string full = expected_text("Hello world", 100);
  // An early ASCII character, because escapes and split characters are not the point here.
  std::size_t at = 5;
  while (at < full.size() && (full[at] <= ' ' || full[at] > '~')) ++at;
  ASSERT_LT(at, full.size());
  const std::string stop(1, full[at]);
  const std::string expected = full.substr(0, full.find(stop));
  std::int64_t tokens = 1;
  while (expected_text("Hello world", tokens).find(stop) == std::string::npos) ++tokens;
  ASSERT_LT(tokens, 30);

  const std::string request =
      R"("prompt":"Hello world","max_tokens":100,"temperature":0,"ignore_eos":true,"stop":)" +
      json::quote(stop) + "}";
  for (const Server* server : {fast_server.get(), slow_server.get()}) {
    const json::Value json = json::parse(body(post(*server, "/v1/completions", "{" + request)));
    const json::Value& choice = json.at("choices").as_array()[0];
    EXPECT_EQ(choice.at("text").as_string(), expected);
    EXPECT_EQ(choice.at("finish_reason").as_string(), "stop");
    EXPECT_EQ(json.at("usage").at("completion_tokens").as_int(), tokens);

    std::string streamed;
    const std::vector<std::string> parts =
        events(post(*server, "/v1/completions", R"({"stream":true,)" + request));
    for (std::size_t i = 0; i + 1 < parts.size(); ++i) {
      streamed += json::parse(parts[i]).at("choices").as_array()[0].at("text").as_string();
    }
    EXPECT_EQ(streamed, expected);
    EXPECT_EQ(parts.back(), "[DONE]");
    EXPECT_EQ(metric(*server, "requests_completed_total"), 2);
    wait_until_idle(*server);
  }
  EXPECT_LT(metric(*slow_server, "iterations_total"), 120);  // Of 200 for two full answers.
}

TEST_F(ServerTest, SendsTheBeginningOfAStopStringThatNeverCompletes) {
  const auto server = start(options());
  // An answer that ends in an ASCII character, which then begins the stop string.
  std::int64_t tokens = 5;
  std::string full = expected_text("Hello world", tokens);
  while (full.empty() || full.back() <= ' ' || full.back() > '~') {
    ASSERT_LT(tokens, 60);
    full = expected_text("Hello world", ++tokens);
  }
  const std::string response =
      post(*server, "/v1/completions",
           R"({"prompt":"Hello world","temperature":0,"ignore_eos":true,"max_tokens":)" +
               std::to_string(tokens) +
               ",\"stop\":" + json::quote(full.back() + std::string(" more")) + "}");
  const json::Value json = json::parse(body(response));
  EXPECT_EQ(json.at("choices").as_array()[0].at("text").as_string(), full);
  EXPECT_EQ(json.at("choices").as_array()[0].at("finish_reason").as_string(), "length");
}

// Many clients at once, and the text of each stream adds up to what it would get alone.
TEST_F(ServerTest, StreamsToManyClients) {
  const auto server = start(options());
  constexpr int kClients = 12;
  std::vector<std::string> responses(kClients);
  std::vector<std::thread> threads;
  const auto prompt = [](int i) { return "Client " + std::to_string(i); };
  for (int i = 0; i < kClients; ++i) {
    threads.emplace_back([&, i] {
      responses[static_cast<std::size_t>(i)] =
          post(*server, "/v1/completions",
               R"({"max_tokens":20,"temperature":0,"ignore_eos":true,"stream":true,)"
               R"("stream_options":{"include_usage":true},"prompt":")" +
                   prompt(i) + "\"}");
    });
  }
  for (std::thread& thread : threads) thread.join();
  for (int i = 0; i < kClients; ++i) {
    const std::string& response = responses[static_cast<std::size_t>(i)];
    ASSERT_EQ(status(response), 200);
    EXPECT_NE(response.find("text/event-stream"), std::string::npos);
    const std::vector<std::string> parts = events(response);
    ASSERT_GE(parts.size(), 4u);
    std::string text;
    for (std::size_t p = 0; p + 2 < parts.size(); ++p) {
      text += json::parse(parts[p]).at("choices").as_array()[0].at("text").as_string();
    }
    EXPECT_EQ(text, expected_text(prompt(i), 20));
    const json::Value usage = json::parse(parts[parts.size() - 2]);
    EXPECT_EQ(usage.at("usage").at("completion_tokens").as_int(), 20);
    EXPECT_EQ(parts.back(), "[DONE]");
  }
  EXPECT_EQ(metric(*server, "requests_completed_total"), kClients);
  EXPECT_EQ(metric(*server, "generated_tokens_total"), 20 * kClients);
  wait_until_idle(*server);
}

TEST_F(ServerTest, StreamsTokensAsTheyAreMade) {
  ServerOptions slow = options();
  slow.engine.on_iteration = [](const IterationRecord&) {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  };
  const auto server = start(slow);
  Client client(server->port());
  client.post("/v1/completions", kLongRequest);
  // The first text arrives while the request, which takes over two seconds, still runs.
  client.read_until("\"text\"");
  EXPECT_EQ(metric(*server, "requests_completed_total"), 0);
  // This gauge changes only when the iteration ends, shortly after its token was sent.
  wait_for([&] { return metric(*server, "cache_blocks_free") < metric(*server, "cache_blocks"); });
  EXPECT_EQ(metric(*server, "requests_completed_total"), 0);
}

TEST_F(ServerTest, AnswersChats) {
  const auto server = start(options());
  const std::string messages = R"("messages":[{"role":"user","content":"Hi"}],"max_tokens":5)";
  const std::string response = post(*server, "/v1/chat/completions", "{" + messages + "}");
  ASSERT_EQ(status(response), 200) << response;
  const json::Value message = json::parse(body(response)).at("choices").as_array()[0].at("message");
  EXPECT_EQ(message.at("role").as_string(), "assistant");
  const std::vector<std::string> parts = events(post(
      *server, "/v1/chat/completions", R"({"stream":true,"stream_options":{},)" + messages + "}"));
  ASSERT_GE(parts.size(), 3u);
  EXPECT_NE(parts[0].find("\"role\":\"assistant\""), std::string::npos);
  EXPECT_EQ(parts.back(), "[DONE]");
}

TEST_F(ServerTest, ReusesPrefixesBetweenConnections) {
  const auto server = start(options());
  const std::string request =
      R"({"prompt":"The same rather long prompt, sent two times in a row.","max_tokens":1})";
  post(*server, "/v1/completions", request);
  post(*server, "/v1/completions", request);
  EXPECT_GE(metric(*server, "cached_prompt_tokens_total"), 8);
}

TEST_F(ServerTest, CancelsWhenTheClientLeaves) {
  ServerOptions slow = options();
  slow.engine.on_iteration = [](const IterationRecord&) {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  };
  const auto server = start(slow);
  std::string quiet = kLongRequest;  // Without a stream, no failing send reveals the absence.
  quiet.replace(quiet.find("\"stream\":true"), 13, "\"stream\":false");
  int cancelled = 0;
  for (const std::string& request : {std::string(kLongRequest), quiet}) {
    {
      Client client(server->port());
      client.post("/v1/completions", request);
      wait_for([&] {
        return metric(*server, "cache_blocks_free") + metric(*server, "cache_blocks_prefix") <
               metric(*server, "cache_blocks");
      });
    }
    ++cancelled;
    wait_for([&] { return metric(*server, "requests_cancelled_total") == cancelled; });
    wait_until_idle(*server);
    // Running until the model's context of 128 tokens is full would take over 100 iterations each.
    EXPECT_LT(metric(*server, "iterations_total"), 100 * cancelled);
  }
  EXPECT_EQ(metric(*server, "requests_completed_total"), 0);
}

TEST_F(ServerTest, RefusesWorkWhenTheQueueIsFull) {
  ServerOptions small = options();
  small.engine.max_running = 1;
  small.engine.max_queued = 1;
  small.engine.on_iteration = [](const IterationRecord&) {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  };
  const auto server = start(small);
  Client running(server->port());
  running.post("/v1/completions", kLongRequest);
  running.read_until("\"text\"");
  Client queued(server->port());
  queued.post("/v1/completions", kLongRequest);
  queued.read_until("event-stream");  // Sent once the request is in the queue.
  const std::string response = post(*server, "/v1/completions", kLongRequest);
  EXPECT_EQ(status(response), 503);
  EXPECT_NE(response.find("Retry-After"), std::string::npos);
}

TEST_F(ServerTest, RefusesTooManyConnections) {
  ServerOptions small = options();
  small.max_connections = 1;
  const auto server = start(small);
  {
    Client first(server->port());
    wait_for([&] {
      Client second(server->port());
      return second.read_until("503").find("too many connections") != std::string::npos;
    });
  }
  wait_for([&] {  // The place becomes free again.
    Client client(server->port());
    client.send("GET /health HTTP/1.1\r\n\r\n");
    return status(client.read_until("\r\n\r\n")) == 200;
  });
}

TEST_F(ServerTest, SurvivesBadRequests) {
  const auto server = start(options());
  EXPECT_EQ(status(post(*server, "/v1/completions", "{")), 400);
  // These pass the parser, and the engine must refuse them before they reach its thread.
  EXPECT_EQ(status(post(*server, "/v1/completions", R"({"prompt":"a","top_p":0})")), 400);
  EXPECT_EQ(status(post(*server, "/v1/completions", R"({"prompt":""})")), 400);
  EXPECT_EQ(
      status(post(*server, "/v1/completions", R"({"prompt":")" + std::string(20000, 'x') + "\"}")),
      400);
  EXPECT_EQ(status(post(*server, "/nothing", "{}")), 404);
  EXPECT_EQ(status(get(*server, "/v1/completions")), 405);
  EXPECT_EQ(status(post(*server, "/health", "")), 405);
  Client plain(server->port());
  plain.post("/v1/completions", R"({"prompt":"a"})", "text/plain");
  EXPECT_EQ(status(plain.read_until()), 415);
  Client garbage(server->port());
  garbage.send("\x16\x03\x01 not http\r\n\r\n");
  EXPECT_EQ(status(garbage.read_until()), 400);

  EXPECT_EQ(status(get(*server, "/health")), 200);
  EXPECT_EQ(status(post(*server, "/v1/completions", R"({"prompt":"a","max_tokens":1})")), 200);
  EXPECT_NE(get(*server, "/v1/models").find("\"tiny\""), std::string::npos);
}

TEST_F(ServerTest, DropsSlowSenders) {
  ServerOptions impatient = options();
  impatient.io_timeout = 0.3;
  const auto server = start(impatient);
  Client client(server->port());
  client.send("GET / HT");
  EXPECT_EQ(status(client.read_until()), 408);
}

TEST_F(ServerTest, SendsContinue) {
  const auto server = start(options());
  Client client(server->port());
  const std::string body = R"({"prompt":"a","max_tokens":1})";
  client.send(
      "POST /v1/completions HTTP/1.1\r\nContent-Type: application/json\r\n"
      "Expect: 100-continue\r\nContent-Length: " +
      std::to_string(body.size()) + "\r\n\r\n");
  client.read_until("100 Continue\r\n\r\n");
  client.send(body);
  EXPECT_NE(client.read_until().find("200 OK"), std::string::npos);
}

TEST_F(ServerTest, ReportsAFailedEngine) {
  ServerOptions broken = options();
  broken.engine.on_iteration = [](const IterationRecord& record) {
    if (record.decodes > 0) throw Error("the device is gone");
  };
  const auto server = start(broken);
  const std::string running = post(*server, "/v1/completions", kLongRequest);
  EXPECT_NE(running.find("the engine has failed"), std::string::npos);
  EXPECT_EQ(running.find("[DONE]"), std::string::npos);
  EXPECT_EQ(status(get(*server, "/health")), 503);
  EXPECT_EQ(status(post(*server, "/v1/completions", R"({"prompt":"a"})")), 503);
}

TEST_F(ServerTest, StopsWithWorkInProgress) {
  ServerOptions slow = options();
  slow.engine.on_iteration = [](const IterationRecord&) {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  };
  auto server = start(slow);
  Client client(server->port());
  Client silent(server->port());
  client.post("/v1/completions", kLongRequest);
  client.read_until("\"text\"");
  std::thread reader(
      [&] { EXPECT_NE(client.read_until().find("the server is stopping"), std::string::npos); });
  const auto begin = std::chrono::steady_clock::now();
  server.reset();
  EXPECT_LT(std::chrono::steady_clock::now() - begin, std::chrono::seconds(3));
  reader.join();
}

TEST_F(ServerTest, LoadGeneratorMeasuresWhatClientsSee) {
  ServerOptions steady = options();
  steady.engine.on_iteration = [](const IterationRecord&) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  };
  const auto server = start(steady);
  LoadOptions load;
  load.port = server->port();
  load.shared_tokens = 16;
  load.first_token_target = 60;
  load.token_target = 60;
  const std::vector<sched::SimulatedRequest> workload = {
      {0, 24, 10}, {0.05, 30, 20}, {0.3, 40, 30}};
  const LoadResult result = run_load(workload, load);
  EXPECT_EQ(result.completed, 3);
  EXPECT_EQ(result.met_targets, 3);
  EXPECT_EQ(metric(*server, "generated_tokens_total"), 60);
  EXPECT_NEAR(result.output_tokens_per_second * result.duration, 60, 1e-6);
  // The last request arrives at 0.3 s, and 30 iterations take at least 10 ms each.
  EXPECT_GT(result.duration, 0.55);
  EXPECT_GT(result.time_per_token.p50, 0.008);
  EXPECT_GE(result.first_token.p50, 0.0);
  EXPECT_LT(result.first_token.p99, result.duration);
  EXPECT_GE(metric(*server, "cached_prompt_tokens_total"), 16);  // For the last request.

  load.token_target = 0.001;
  load.seed = 1;
  EXPECT_EQ(run_load(workload, load).met_targets, 0);
}

// An open loop charges a late start to the server, so waiting in the queue shows up as latency.
TEST_F(ServerTest, LoadGeneratorCountsWaitingAndRefusals) {
  ServerOptions small = options();
  small.engine.max_running = 1;
  small.engine.max_queued = 1;
  small.engine.on_iteration = [](const IterationRecord&) {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  };
  const auto server = start(small);
  LoadOptions load;
  load.port = server->port();
  const std::vector<sched::SimulatedRequest> workload = {{0, 8, 30}, {0.2, 8, 30}, {0.3, 8, 30}};
  const LoadResult result = run_load(workload, load);
  EXPECT_EQ(result.completed, 2);
  EXPECT_EQ(result.rejected, 1);
  EXPECT_EQ(result.failed, 0);
  EXPECT_GT(result.first_token.p99, 0.2);  // The second waits for the first, about 0.4 s.
}

TEST_F(ServerTest, RefusesAnAddressInUse) {
  const auto server = start(options());
  ServerOptions same = options();
  same.port = server->port();
  EXPECT_THROW(start(same), Error);
}

}  // namespace
}  // namespace tensorforge::server
