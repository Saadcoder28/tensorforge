#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// The part of HTTP/1.1 (RFC 9112) that the server needs, without any input or output.
namespace tensorforge::server {

struct HttpRequest {
  std::string method;
  std::string path;                                          // Without the query.
  std::vector<std::pair<std::string, std::string>> headers;  // Names in lower case.
  std::string body;

  const std::string* header(std::string_view lower_case_name) const;
};

struct HttpLimits {
  std::size_t head_bytes = 16 * 1024;
  std::size_t body_bytes = 1024 * 1024;
};

// Reads one request from bytes that arrive in arbitrary pieces. The input comes from the network,
// so everything is limited, and what is not understood is refused instead of guessed: two parties
// that read the same bytes differently are the basis of request smuggling.
class HttpRequestParser {
 public:
  explicit HttpRequestParser(HttpLimits limits = {}) : limits_(limits) {}

  enum class State { kHead, kBody, kComplete, kError };

  State feed(std::string_view bytes);
  State state() const { return state_; }
  const HttpRequest& request() const { return request_; }  // Valid once complete.
  int error_status() const { return error_status_; }
  const std::string& error_message() const { return error_message_; }
  // The client waits for "100 Continue" before it sends the body.
  bool expects_continue() const;

 private:
  State fail(int status, std::string message);
  State parse_head(std::string_view head);

  HttpLimits limits_;
  State state_ = State::kHead;
  HttpRequest request_;
  std::string buffer_;
  std::size_t body_size_ = 0;
  int error_status_ = 0;
  std::string error_message_;
};

const char* status_text(int status);

// A complete response, after which the connection closes.
std::string http_response(int status, std::string_view content_type, std::string_view body,
                          std::string_view extra_headers = {});
// The head of a stream of server-sent events, which lasts until the connection closes.
std::string event_stream_head();
std::string event(std::string_view data);

}  // namespace tensorforge::server
