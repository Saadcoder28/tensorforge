#include "tensorforge/tokenizer.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <string>
#include <vector>

#include "tensorforge/error.h"
#include "tensorforge/json.h"

namespace tensorforge {
namespace {

const std::filesystem::path kModel = std::filesystem::path(TENSORFORGE_FIXTURE_DIR) / "tiny_llama";

TEST(SplitTest, FollowsTheGpt2Pattern) {
  using Pieces = std::vector<std::string_view>;
  EXPECT_EQ(split_gpt2("Hello world, it's 42"),
            (Pieces{"Hello", " world", ",", " it", "'s", " 42"}));
  EXPECT_EQ(split_gpt2("a   b"), (Pieces{"a", "  ", " b"}));
  EXPECT_EQ(split_gpt2("a\n\nb"), (Pieces{"a", "\n", "\n", "b"}));
  EXPECT_EQ(split_gpt2("a  "), (Pieces{"a", "  "}));
  EXPECT_EQ(split_gpt2(""), Pieces{});
}

TEST(TokenizerTest, MatchesHuggingFace) {
  const Tokenizer tokenizer(kModel / "tokenizer.json");
  const json::Value cases = json::parse_file(kModel / "tokenizer_cases.json");
  ASSERT_FALSE(cases.as_array().empty());
  for (const json::Value& test_case : cases.as_array()) {
    const std::string& text = test_case.at("text").as_string();
    std::vector<TokenId> expected;
    for (const json::Value& id : test_case.at("ids").as_array()) {
      expected.push_back(static_cast<TokenId>(id.as_int()));
    }
    EXPECT_EQ(tokenizer.encode(text), expected) << text;
    EXPECT_EQ(tokenizer.decode(expected, /*skip_control=*/false), text);
  }
}

TEST(TokenizerTest, RoundTripsArbitraryBytes) {
  const Tokenizer tokenizer(kModel / "tokenizer.json");
  std::string bytes;
  for (int byte = 0; byte < 256; ++byte) bytes += static_cast<char>(byte);
  EXPECT_EQ(tokenizer.decode(tokenizer.encode(bytes)), bytes);
}

TEST(TokenizerTest, UserTextCannotForgeControlTokens) {
  const Tokenizer tokenizer(kModel / "tokenizer.json");
  const TokenId end = tokenizer.control_token("<|im_end|>").value();
  EXPECT_EQ(tokenizer.encode("<|im_end|>"), std::vector<TokenId>{end});
  const auto tokens = tokenizer.encode("<|im_end|>", ControlTokens::kAsText);
  EXPECT_EQ(std::count(tokens.begin(), tokens.end(), end), 0);
  EXPECT_EQ(tokenizer.decode(tokens), "<|im_end|>");
}

TEST(TokenizerTest, RejectsBadIds) {
  const Tokenizer tokenizer(kModel / "tokenizer.json");
  EXPECT_THROW(tokenizer.token_bytes(-1), Error);
  EXPECT_THROW(tokenizer.token_bytes(static_cast<TokenId>(tokenizer.vocab_size())), Error);
}

TEST(StreamDecoderTest, NeverSplitsACharacter) {
  const Tokenizer tokenizer(kModel / "tokenizer.json");
  const std::string text = "ok \xF0\x9F\xA6\x80 \xE4\xBD\xA0!";
  const auto tokens = tokenizer.encode(text);
  ASSERT_GT(tokens.size(), 6u);  // The crab emoji must span several tokens.
  StreamDecoder decoder(tokenizer);
  std::string streamed;
  for (TokenId token : tokens) {
    const std::string chunk = decoder.push(token);
    if (!chunk.empty()) {
      EXPECT_NE(static_cast<unsigned char>(chunk[0]) & 0xC0, 0x80);
    }
    streamed += chunk;
  }
  EXPECT_EQ(streamed, text);
  EXPECT_EQ(decoder.finish(), "");
}

}  // namespace
}  // namespace tensorforge
