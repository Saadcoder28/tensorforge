#include <gtest/gtest.h>

#include <string>

#include "tensorforge/server/http.h"

namespace tensorforge::server {
namespace {

using State = HttpRequestParser::State;

TEST(HttpRequestParserTest, ReadsARequestInAnyPieces) {
  const std::string text =
      "POST /v1/completions?x=1 HTTP/1.1\r\nHost: a\r\nContent-LENGTH:  5 "
      "\r\nX-Empty:\r\n\r\nhello";
  for (std::size_t piece = 1; piece <= text.size(); ++piece) {
    HttpRequestParser parser;
    for (std::size_t i = 0; i < text.size(); i += piece) {
      ASSERT_NE(parser.state(), State::kComplete);
      parser.feed(std::string_view(text).substr(i, piece));
    }
    ASSERT_EQ(parser.state(), State::kComplete) << piece;
    EXPECT_EQ(parser.request().method, "POST");
    EXPECT_EQ(parser.request().path, "/v1/completions");
    EXPECT_EQ(parser.request().body, "hello");
    ASSERT_NE(parser.request().header("content-length"), nullptr);
    EXPECT_EQ(*parser.request().header("content-length"), "5");
    EXPECT_EQ(*parser.request().header("x-empty"), "");
    EXPECT_EQ(parser.request().header("missing"), nullptr);
  }
}

TEST(HttpRequestParserTest, RefusesWhatItDoesNotUnderstand) {
  const struct {
    const char* text;
    int status;
  } cases[] = {
      {"GET\r\n\r\n", 400},
      {"GET /\r\n\r\n", 400},
      {"GET  / HTTP/1.1\r\n\r\n", 400},
      {"GET /a b HTTP/1.1\r\n\r\n", 400},
      {"GET http://a/ HTTP/1.1\r\n\r\n", 400},
      {"G@T / HTTP/1.1\r\n\r\n", 400},
      {"GET / HTTP/2.0\r\n\r\n", 505},
      {"GET / HTTP/1.1\r\nno colon\r\n\r\n", 400},
      {"GET / HTTP/1.1\r\nName : x\r\n\r\n", 400},
      {"GET / HTTP/1.1\r\nA: b\r\n folded\r\n\r\n", 400},
      {"GET / HTTP/1.1\r\nA: b\nC: d\r\n\r\n", 400},
      {"POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n", 501},
      {"POST / HTTP/1.1\r\nContent-Length: 1\r\nContent-Length: 1\r\n\r\nab", 400},
      {"POST / HTTP/1.1\r\nContent-Length: -1\r\n\r\n", 400},
      {"POST / HTTP/1.1\r\nContent-Length: +1\r\n\r\na", 400},
      {"POST / HTTP/1.1\r\nContent-Length: 1, 1\r\n\r\na", 400},
      {"POST / HTTP/1.1\r\nContent-Length:\r\n\r\n", 400},
      {"POST / HTTP/1.1\r\nContent-Length: 99999999999999999999999\r\n\r\n", 413},
      {"POST / HTTP/1.1\r\nContent-Length: 1048577\r\n\r\n", 413},
  };
  for (const auto& test : cases) {
    HttpRequestParser parser;
    EXPECT_EQ(parser.feed(test.text), State::kError) << test.text;
    EXPECT_EQ(parser.error_status(), test.status) << test.text;
    EXPECT_FALSE(parser.error_message().empty());
  }
}

TEST(HttpRequestParserTest, LimitsTheHead) {
  HttpRequestParser parser({.head_bytes = 100, .body_bytes = 10});
  std::size_t accepted = 0;
  parser.feed("GET / HTTP/1.1\r\nA: ");
  while (parser.feed("x") == State::kHead) ASSERT_LT(++accepted, 200u);
  EXPECT_EQ(parser.error_status(), 431);
  // Also when the oversized head arrives at once, complete.
  HttpRequestParser other({.head_bytes = 100, .body_bytes = 10});
  EXPECT_EQ(other.feed("GET / HTTP/1.1\r\nA: " + std::string(200, 'x') + "\r\n\r\n"),
            State::kError);
}

TEST(HttpRequestParserTest, KnowsWhenTheClientWaitsForContinue) {
  HttpRequestParser parser;
  parser.feed("POST / HTTP/1.1\r\nExpect: 100-Continue\r\nContent-Length: 2\r\n\r\n");
  EXPECT_TRUE(parser.expects_continue());
  EXPECT_EQ(parser.feed("ab"), State::kComplete);
  EXPECT_FALSE(parser.expects_continue());
}

TEST(HttpResponseTest, WritesTheExpectedBytes) {
  EXPECT_EQ(http_response(404, "text/plain", "gone", "A: b\r\n"),
            "HTTP/1.1 404 Not Found\r\nContent-Type: text/plain\r\nContent-Length: 4\r\n"
            "A: b\r\nConnection: close\r\n\r\ngone");
  EXPECT_EQ(event("{}"), "data: {}\n\n");
}

}  // namespace
}  // namespace tensorforge::server
