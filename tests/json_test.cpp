#include "tensorforge/json.h"

#include <gtest/gtest.h>

#include <string>

#include "tensorforge/error.h"
#include "tensorforge/unicode.h"

namespace tensorforge {
namespace {

TEST(JsonTest, ParsesNestedDocument) {
  const json::Value value =
      json::parse(R"( {"a": [1, -2.5e2, true, null], "b": {"c": "x"}, "n": null} )");
  EXPECT_EQ(value.at("a").as_array()[0].as_int(), 1);
  EXPECT_EQ(value.at("a").as_array()[1].as_double(), -250.0);
  EXPECT_TRUE(value.at("a").as_array()[2].as_bool());
  EXPECT_TRUE(value.at("a").as_array()[3].is_null());
  EXPECT_EQ(value.at("b").at("c").as_string(), "x");
  EXPECT_NE(value.find("n"), nullptr);
  EXPECT_EQ(value.find_set("n"), nullptr);
  EXPECT_EQ(value.find("missing"), nullptr);
}

TEST(JsonTest, DecodesEscapes) {
  EXPECT_EQ(json::parse(R"("\u0120\n\"\\\ud83d\ude00")").as_string(),
            "\xC4\xA0\n\"\\\xF0\x9F\x98\x80");
}

TEST(JsonTest, QuotesText) {
  EXPECT_EQ(json::quote("a\"\\\n\xC3\xA9"), "\"a\\\"\\\\\\u000a\xC3\xA9\"");
  EXPECT_EQ(json::quote("\xff"), "\"\xEF\xBF\xBD\"");
  std::string every_byte;
  for (int c = 0; c < 128; ++c) every_byte += static_cast<char>(c);
  EXPECT_EQ(json::parse(json::quote(every_byte)).as_string(), every_byte);
}

TEST(JsonTest, RejectsMalformedInput) {
  for (const char* text :
       {"", "{", "[1,]", "{\"a\":1,}", "01", "1.", "tru", "\"\\x\"", "\"\\ud83d\"", "\"a", "1 2",
        "{\"a\":1,\"a\":2}", "\"\n\"", "+1", "1e999", "nan"}) {
    EXPECT_THROW(json::parse(text), Error) << text;
  }
  EXPECT_THROW(json::parse(std::string(100000, '[')), Error);
}

TEST(JsonTest, RejectsWrongTypes) {
  EXPECT_THROW(json::parse("1.5").as_int(), Error);
  EXPECT_THROW(json::parse("1").as_string(), Error);
  EXPECT_THROW(json::parse("{}").at("a"), Error);
}

TEST(UnicodeTest, RoundTripsUtf8) {
  for (char32_t codepoint : {U'a', U'\u00e9', U'\u4e2d', U'\U0001F600', U'\U0010FFFF'}) {
    std::string text;
    append_utf8(text, codepoint);
    const Codepoint decoded = decode_utf8(text, 0);
    EXPECT_TRUE(decoded.valid);
    EXPECT_EQ(decoded.value, codepoint);
    EXPECT_EQ(decoded.length, text.size());
  }
}

TEST(UnicodeTest, FlagsMalformedUtf8) {
  // Stray continuation, overlong encoding, surrogate, above U+10FFFF, truncated.
  for (const char* text :
       {"\x80", "\xC0\x80", "\xE0\x80\x80", "\xED\xA0\x80", "\xF4\x90\x80\x80", "\xE4\xB8"}) {
    EXPECT_FALSE(decode_utf8(text, 0).valid);
    EXPECT_EQ(decode_utf8(text, 0).length, 1u);
  }
}

TEST(UnicodeTest, FindsCompletePrefix) {
  EXPECT_EQ(complete_utf8_prefix(""), 0u);
  EXPECT_EQ(complete_utf8_prefix("ab"), 2u);
  EXPECT_EQ(complete_utf8_prefix("a\xF0\x9F\x98"), 1u);
  EXPECT_EQ(complete_utf8_prefix("a\xF0\x9F\x98\x80"), 5u);
  EXPECT_EQ(complete_utf8_prefix("\xE4"), 0u);
  EXPECT_EQ(complete_utf8_prefix("\x80\x80\x80\x80"), 4u);  // Never valid, so do not hold it back.
}

TEST(UnicodeTest, ClassifiesCodepoints) {
  EXPECT_TRUE(is_letter(U'z') && is_letter(U'\u4e2d') && !is_letter(U'1') && !is_letter(U'_'));
  EXPECT_TRUE(is_number(U'7') && is_number(U'\u00bd') && !is_number(U'a'));
  EXPECT_TRUE(is_whitespace(U'\u3000') && !is_whitespace(U'\u200b'));
}

}  // namespace
}  // namespace tensorforge
