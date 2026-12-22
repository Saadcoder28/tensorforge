#include "tensorforge/server/http.h"

#include <algorithm>
#include <charconv>

namespace tensorforge::server {
namespace {

// The characters of a "token" in RFC 9110, which methods and header names consist of.
bool is_token_character(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
         std::string_view("!#$%&'*+-.^_`|~").find(c) != std::string_view::npos;
}

bool is_token(std::string_view text) {
  return !text.empty() && std::all_of(text.begin(), text.end(), is_token_character);
}

bool has_control_character(std::string_view text) {
  return std::any_of(text.begin(), text.end(), [](char c) {
    return (static_cast<unsigned char>(c) < 0x20 && c != '\t') || c == 0x7f;
  });
}

std::string lower_case(std::string_view text) {
  std::string result(text);
  for (char& c : result) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return result;
}

std::string_view trim(std::string_view text) {
  const std::size_t first = text.find_first_not_of(" \t");
  if (first == std::string_view::npos) return {};
  return text.substr(first, text.find_last_not_of(" \t") - first + 1);
}

}  // namespace

const std::string* HttpRequest::header(std::string_view name) const {
  for (const auto& [key, value] : headers) {
    if (key == name) return &value;
  }
  return nullptr;
}

HttpRequestParser::State HttpRequestParser::fail(int status, std::string message) {
  error_status_ = status;
  error_message_ = std::move(message);
  buffer_.clear();
  return state_ = State::kError;
}

bool HttpRequestParser::expects_continue() const {
  const std::string* expect = request_.header("expect");
  return state_ == State::kBody && expect != nullptr && lower_case(*expect) == "100-continue";
}

HttpRequestParser::State HttpRequestParser::feed(std::string_view bytes) {
  if (state_ == State::kComplete || state_ == State::kError) return state_;
  if (state_ == State::kHead) {
    // The end may be split between two pieces, so the search starts a little before the new bytes.
    const std::size_t from = buffer_.size() < 3 ? 0 : buffer_.size() - 3;
    buffer_ += bytes;
    const std::size_t end = buffer_.find("\r\n\r\n", from);
    if (end == std::string::npos ? buffer_.size() > limits_.head_bytes : end > limits_.head_bytes) {
      return fail(431, "the request head is too large");
    }
    if (end == std::string::npos) return state_;
    const std::string head = buffer_.substr(0, end + 2);
    buffer_.erase(0, end + 4);
    if (parse_head(head) == State::kError) return state_;
  } else {
    buffer_ += bytes;
  }
  if (buffer_.size() >= body_size_) {
    // The connection closes after one request, so anything after the body is ignored.
    buffer_.resize(body_size_);
    request_.body = std::move(buffer_);
    state_ = State::kComplete;
  }
  return state_;
}

// `head` is the request line and the header lines, each ending in CRLF.
HttpRequestParser::State HttpRequestParser::parse_head(std::string_view head) {
  const auto next_line = [&head] {
    const std::size_t end = head.find("\r\n");
    const std::string_view line = head.substr(0, end);
    head.remove_prefix(end + 2);
    return line;
  };

  const std::string_view line = next_line();
  const std::size_t first = line.find(' ');
  const std::size_t last = line.rfind(' ');
  if (first == std::string_view::npos || first == last) return fail(400, "malformed request line");
  const std::string_view method = line.substr(0, first);
  const std::string_view target = line.substr(first + 1, last - first - 1);
  const std::string_view version = line.substr(last + 1);
  if (!is_token(method) || target.empty() || target.front() != '/' ||
      target.find(' ') != std::string_view::npos || has_control_character(target)) {
    return fail(400, "malformed request line");
  }
  if (version != "HTTP/1.1" && version != "HTTP/1.0") {
    return fail(505, "only HTTP/1.0 and HTTP/1.1 are supported");
  }
  request_.method = method;
  request_.path = target.substr(0, target.find('?'));

  while (!head.empty()) {
    const std::string_view header = next_line();
    const std::size_t colon = header.find(':');
    // A space before the colon and a folded line both fail here, as RFC 9112 demands.
    if (colon == std::string_view::npos || !is_token(header.substr(0, colon)) ||
        has_control_character(header)) {
      return fail(400, "malformed header");
    }
    std::string name = lower_case(header.substr(0, colon));
    const std::string_view value = trim(header.substr(colon + 1));
    if (name == "transfer-encoding") return fail(501, "transfer encodings are not supported");
    if (name == "content-length") {
      if (request_.header(name) != nullptr) return fail(400, "repeated Content-Length");
      const auto [end, error] =
          std::from_chars(value.data(), value.data() + value.size(), body_size_);
      if (value.empty() || end != value.data() + value.size() ||
          (error != std::errc() && error != std::errc::result_out_of_range)) {
        return fail(400, "invalid Content-Length");
      }
      if (error == std::errc::result_out_of_range || body_size_ > limits_.body_bytes) {
        return fail(413, "the request body is too large");
      }
    }
    request_.headers.emplace_back(std::move(name), value);
  }
  return state_ = State::kBody;
}

const char* status_text(int status) {
  switch (status) {
    case 200:
      return "OK";
    case 400:
      return "Bad Request";
    case 404:
      return "Not Found";
    case 405:
      return "Method Not Allowed";
    case 408:
      return "Request Timeout";
    case 413:
      return "Content Too Large";
    case 415:
      return "Unsupported Media Type";
    case 431:
      return "Request Header Fields Too Large";
    case 500:
      return "Internal Server Error";
    case 501:
      return "Not Implemented";
    case 503:
      return "Service Unavailable";
    case 505:
      return "HTTP Version Not Supported";
    default:
      return "Unknown";
  }
}

std::string http_response(int status, std::string_view content_type, std::string_view body,
                          std::string_view extra_headers) {
  std::string response = "HTTP/1.1 " + std::to_string(status) + " " + status_text(status) + "\r\n";
  response += "Content-Type: ";
  response += content_type;
  response += "\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
  response += extra_headers;
  response += "Connection: close\r\n\r\n";
  response += body;
  return response;
}

std::string event_stream_head() {
  return "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
         "Connection: close\r\n\r\n";
}

std::string event(std::string_view data) {
  std::string text = "data: ";
  text += data;
  text += "\n\n";
  return text;
}

}  // namespace tensorforge::server
