#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace tensorforge {

using TokenId = std::int32_t;

// Whether text such as "<|im_end|>" becomes the control token of that name. Use kAsText for
// anything a user typed, or users could forge the turn boundaries of a chat prompt.
enum class ControlTokens : std::uint8_t { kParse, kAsText };

// Byte-level BPE as used by GPT-2 and SmolLM, read from a Hugging Face tokenizer.json. A file that
// asks for a feature this class lacks is rejected, because ignoring it would change token ids.
class Tokenizer {
 public:
  explicit Tokenizer(const std::filesystem::path& tokenizer_json);

  std::vector<TokenId> encode(std::string_view text,
                              ControlTokens control = ControlTokens::kParse) const;

  // Raw bytes of the tokens. One token can hold part of a character, so the result is only
  // guaranteed to be UTF-8 for a complete sequence. StreamDecoder handles the partial case.
  std::string decode(std::span<const TokenId> tokens, bool skip_control = true) const;
  const std::string& token_bytes(TokenId token) const;

  std::optional<TokenId> control_token(std::string_view text) const;
  bool is_control(TokenId token) const;
  // One past the largest token id.
  std::int64_t vocab_size() const { return static_cast<std::int64_t>(tokens_.size()); }

 private:
  struct Merge {
    std::int32_t rank;  // Lower ranks were learned earlier and are applied first.
    TokenId result;
  };
  struct AddedToken {
    std::string text;
    TokenId id;
    bool control;
  };

  void encode_ordinary(std::string_view text, std::vector<TokenId>& output) const;
  void encode_word(std::string_view word, std::vector<TokenId>& output) const;

  std::vector<std::string> tokens_;                  // Id to raw bytes.
  std::array<TokenId, 256> byte_tokens_{};           // Byte to the id of its one-byte token.
  std::unordered_map<std::uint64_t, Merge> merges_;  // Keyed by the pair of ids.
  std::vector<AddedToken> added_tokens_;             // Longest first.
  std::vector<bool> control_;
  bool split_digits_ = false;
};

// Turns a stream of tokens into text without ever emitting part of a UTF-8 character.
class StreamDecoder {
 public:
  explicit StreamDecoder(const Tokenizer& tokenizer) : tokenizer_(&tokenizer) {}

  std::string push(TokenId token);  // Text that became complete with this token. May be empty.
  std::string finish();             // Whatever is left, which is then not valid UTF-8.

 private:
  const Tokenizer* tokenizer_;
  std::string pending_;
};

// Splits text the way GPT-2's regular expression does:
//   's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
// The pieces are consecutive and cover the whole text.
std::vector<std::string_view> split_gpt2(std::string_view text);

}  // namespace tensorforge
