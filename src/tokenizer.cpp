#include "tensorforge/tokenizer.h"

#include <algorithm>
#include <limits>
#include <queue>
#include <utility>

#include "tensorforge/error.h"
#include "tensorforge/json.h"
#include "tensorforge/unicode.h"

namespace tensorforge {
namespace {

constexpr TokenId kNoToken = -1;

// GPT-2 stores each byte as one printable character. Printable Latin-1 bytes stand for themselves,
// and the other 68 bytes map to U+0100 onwards. A space, for example, becomes U+0120.
std::array<char32_t, 256> byte_characters() {
  std::array<char32_t, 256> characters{};
  char32_t next = 0x100;
  for (std::size_t byte = 0; byte < 256; ++byte) {
    const bool printable = (byte >= 0x21 && byte <= 0x7E) || (byte >= 0xA1 && byte <= 0xAC) ||
                           (byte >= 0xAE && byte <= 0xFF);
    characters[byte] = printable ? static_cast<char32_t>(byte) : next++;
  }
  return characters;
}

std::string to_raw_bytes(std::string_view stored,
                         const std::unordered_map<char32_t, char>& character_bytes) {
  std::string bytes;
  for (std::size_t offset = 0; offset < stored.size();) {
    const Codepoint character = decode_utf8(stored, offset);
    const auto found = character_bytes.find(character.value);
    check(character.valid && found != character_bytes.end(),
          "tokenizer: \"" + std::string(stored) + "\" is not a byte-level token");
    bytes += found->second;
    offset += character.length;
  }
  return bytes;
}

std::uint64_t pair_key(TokenId left, TokenId right) {
  return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(left)) << 32) |
         static_cast<std::uint32_t>(right);
}

bool flag(const json::Value& object, std::string_view key, bool fallback = false) {
  const json::Value* value = object.find_set(key);
  return value != nullptr ? value->as_bool() : fallback;
}

// Accepts ByteLevel, alone or after Digits. Returns whether every digit is its own piece.
bool parse_pre_tokenizer(const json::Value& spec) {
  std::vector<const json::Value*> steps;
  if (spec.at("type").as_string() == "Sequence") {
    for (const json::Value& step : spec.at("pretokenizers").as_array()) steps.push_back(&step);
  } else {
    steps.push_back(&spec);
  }
  bool digits = false;
  bool byte_level = false;
  for (const json::Value* step : steps) {
    const std::string& type = step->at("type").as_string();
    if (type == "Digits" && !byte_level && flag(*step, "individual_digits")) {
      digits = true;
    } else if (type == "ByteLevel" && !byte_level && !flag(*step, "add_prefix_space", true) &&
               flag(*step, "use_regex", true)) {
      byte_level = true;
    } else {
      throw Error("tokenizer: unsupported pre-tokenizer step " + type);
    }
  }
  check(byte_level, "tokenizer: only byte-level BPE is supported");
  return digits;
}

std::pair<std::string, std::string> parse_merge(const json::Value& merge) {
  if (merge.is_array()) {  // Newer files: ["a", "b"]
    check(merge.as_array().size() == 2, "tokenizer: malformed merge");
    return {merge.as_array()[0].as_string(), merge.as_array()[1].as_string()};
  }
  const std::string& text = merge.as_string();  // Older files: "a b"
  const std::size_t space = text.find(' ');
  check(space != std::string::npos, "tokenizer: malformed merge");
  return {text.substr(0, space), text.substr(space + 1)};
}

enum class CharacterClass : std::uint8_t { kLetter, kNumber, kSpace, kOther };

CharacterClass classify(char32_t codepoint) {
  if (is_letter(codepoint)) return CharacterClass::kLetter;
  if (is_number(codepoint)) return CharacterClass::kNumber;
  if (is_whitespace(codepoint)) return CharacterClass::kSpace;
  return CharacterClass::kOther;
}

std::size_t contraction_length(std::string_view text) {
  for (std::string_view suffix : {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"}) {
    if (text.starts_with(suffix)) return suffix.size();
  }
  return 0;
}

}  // namespace

std::vector<std::string_view> split_gpt2(std::string_view text) {
  std::vector<std::string_view> pieces;
  // End of the run of characters of class `wanted` that starts at `offset`.
  const auto run_end = [text](std::size_t offset, CharacterClass wanted) {
    while (offset < text.size()) {
      const Codepoint character = decode_utf8(text, offset);
      if (classify(character.value) != wanted) break;
      offset += character.length;
    }
    return offset;
  };

  std::size_t start = 0;
  while (start < text.size()) {
    std::size_t end = start + contraction_length(text.substr(start));
    if (end == start) {
      // One plain space may lead a run of any other class.
      const std::size_t body = text[start] == ' ' && start + 1 < text.size() ? start + 1 : start;
      CharacterClass type = classify(decode_utf8(text, body).value);
      if (type != CharacterClass::kSpace) {
        end = run_end(body, type);
      } else {
        end = run_end(start, CharacterClass::kSpace);
        if (end < text.size()) {
          // \s+(?!\S) gives back the last space of a run that text follows, so that it can lead the
          // next piece. A run of one character has nothing to give back and matches \s+ instead.
          std::size_t last = end - 1;
          while ((static_cast<unsigned char>(text[last]) & 0xC0) == 0x80) --last;
          if (last > start) end = last;
        }
      }
    }
    pieces.push_back(text.substr(start, end - start));
    start = end;
  }
  return pieces;
}

Tokenizer::Tokenizer(const std::filesystem::path& tokenizer_json) {
  const json::Value root = json::parse_file(tokenizer_json);
  const json::Value& model = root.at("model");
  check(model.at("type").as_string() == "BPE", "tokenizer: model is not BPE");
  check(root.find_set("normalizer") == nullptr, "tokenizer: normalizers are not supported");
  for (const char* key : {"dropout", "continuing_subword_prefix", "end_of_word_suffix"}) {
    const json::Value* value = model.find_set(key);
    check(value == nullptr || (value->is_string() && value->as_string().empty()),
          std::string("tokenizer: ") + key + " is not supported");
  }
  check(!flag(model, "ignore_merges"), "tokenizer: ignore_merges is not supported");
  if (const json::Value* post = root.find_set("post_processor")) {
    check(post->at("type").as_string() == "ByteLevel", "tokenizer: unsupported post-processor");
  }
  split_digits_ = parse_pre_tokenizer(root.at("pre_tokenizer"));

  const auto characters = byte_characters();
  std::unordered_map<char32_t, char> character_bytes;
  for (std::size_t byte = 0; byte < 256; ++byte) {
    character_bytes[characters[byte]] = static_cast<char>(byte);
  }

  // Added tokens often appear in the vocabulary too. Their text is literal, not byte-level.
  std::unordered_map<std::string, TokenId> ids;
  const auto define = [this](std::int64_t id, std::string bytes) {
    constexpr std::int64_t kMaxTokens = 1 << 24;
    check(id >= 0 && id < kMaxTokens, "tokenizer: token id out of range");
    const auto index = static_cast<std::size_t>(id);
    if (index >= tokens_.size()) {
      tokens_.resize(index + 1);
      control_.resize(index + 1);
    }
    tokens_[index] = std::move(bytes);
    return static_cast<TokenId>(id);
  };
  if (const json::Value* added = root.find_set("added_tokens")) {
    for (const json::Value& token : added->as_array()) {
      check(!flag(token, "single_word") && !flag(token, "lstrip") && !flag(token, "rstrip"),
            "tokenizer: added-token matching options are not supported");
      const std::string& text = token.at("content").as_string();
      check(!text.empty(), "tokenizer: empty added token");
      const TokenId id = define(token.at("id").as_int(), text);
      const bool control = flag(token, "special");
      control_[static_cast<std::size_t>(id)] = control;
      added_tokens_.push_back({text, id, control});
      ids[text] = id;
    }
  }
  std::stable_sort(
      added_tokens_.begin(), added_tokens_.end(),
      [](const AddedToken& a, const AddedToken& b) { return a.text.size() > b.text.size(); });
  for (const json::Member& member : model.at("vocab").as_object()) {
    if (ids.contains(member.key)) continue;
    ids[member.key] = define(member.value.as_int(), to_raw_bytes(member.key, character_bytes));
  }

  for (std::size_t byte = 0; byte < 256; ++byte) {
    std::string stored;
    append_utf8(stored, characters[byte]);
    const auto found = ids.find(stored);
    byte_tokens_[byte] = found != ids.end() ? found->second : kNoToken;
  }

  const auto id_of = [&ids](const std::string& stored) {
    const auto found = ids.find(stored);
    check(found != ids.end(), "tokenizer: merge uses unknown token \"" + stored + "\"");
    return found->second;
  };
  std::int32_t rank = 0;
  for (const json::Value& entry : model.at("merges").as_array()) {
    const auto [left, right] = parse_merge(entry);
    merges_.emplace(pair_key(id_of(left), id_of(right)), Merge{rank++, id_of(left + right)});
  }
}

std::vector<TokenId> Tokenizer::encode(std::string_view text, ControlTokens control) const {
  std::vector<TokenId> output;
  std::size_t ordinary = 0;  // Start of the text that has not been encoded yet.
  std::size_t offset = 0;
  while (offset < text.size()) {
    const auto match =
        std::find_if(added_tokens_.begin(), added_tokens_.end(), [&](const AddedToken& token) {
          return (control == ControlTokens::kParse || !token.control) &&
                 text.substr(offset).starts_with(token.text);
        });
    if (match == added_tokens_.end()) {
      ++offset;
      continue;
    }
    encode_ordinary(text.substr(ordinary, offset - ordinary), output);
    output.push_back(match->id);
    offset += match->text.size();
    ordinary = offset;
  }
  encode_ordinary(text.substr(ordinary), output);
  return output;
}

void Tokenizer::encode_ordinary(std::string_view text, std::vector<TokenId>& output) const {
  const auto encode_pieces = [&](std::string_view part) {
    for (std::string_view word : split_gpt2(part)) encode_word(word, output);
  };
  if (!split_digits_) {
    encode_pieces(text);
    return;
  }
  // Digits are cut out before the GPT-2 split, so a space never attaches to a following digit.
  std::size_t start = 0;
  for (std::size_t offset = 0; offset < text.size();) {
    const Codepoint character = decode_utf8(text, offset);
    if (is_number(character.value)) {
      encode_pieces(text.substr(start, offset - start));
      encode_word(text.substr(offset, character.length), output);
      start = offset + character.length;
    }
    offset += character.length;
  }
  encode_pieces(text.substr(start));
}

// Applies merges in rank order, leftmost first on a tie. The symbols form a linked list and the
// candidate merges a heap, so a word of n bytes costs O(n log n). Rescanning the word for its best
// merge each time would cost O(n^2), which a long run of one character would make painful.
void Tokenizer::encode_word(std::string_view word, std::vector<TokenId>& output) const {
  constexpr std::size_t kEnd = std::numeric_limits<std::size_t>::max();
  struct Symbol {
    TokenId token;
    std::size_t previous;
    std::size_t next;
  };
  struct Candidate {
    std::int32_t rank;
    std::size_t left;
    TokenId left_token;
    TokenId right_token;
    TokenId result;
    bool operator>(const Candidate& other) const {
      return std::pair(rank, left) > std::pair(other.rank, other.left);
    }
  };
  if (word.empty()) return;

  std::vector<Symbol> symbols;
  symbols.reserve(word.size());
  for (std::size_t i = 0; i < word.size(); ++i) {
    const TokenId token = byte_tokens_[static_cast<unsigned char>(word[i])];
    check(token != kNoToken, "tokenizer: the vocabulary has no token for a byte of the input");
    symbols.push_back({token, i == 0 ? kEnd : i - 1, i + 1 == word.size() ? kEnd : i + 1});
  }

  std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> queue;
  const auto propose = [&](std::size_t left) {
    if (left == kEnd || symbols[left].next == kEnd) return;
    const TokenId left_token = symbols[left].token;
    const TokenId right_token = symbols[symbols[left].next].token;
    const auto merge = merges_.find(pair_key(left_token, right_token));
    if (merge == merges_.end()) return;
    queue.push({merge->second.rank, left, left_token, right_token, merge->second.result});
  };
  for (std::size_t i = 0; i < symbols.size(); ++i) propose(i);

  while (!queue.empty()) {
    const Candidate best = queue.top();
    queue.pop();
    // Earlier merges may have consumed either side. Merged-away symbols hold kNoToken.
    Symbol& left = symbols[best.left];
    if (left.token != best.left_token || left.next == kEnd) continue;
    Symbol& right = symbols[left.next];
    if (right.token != best.right_token) continue;
    left.token = best.result;
    right.token = kNoToken;
    left.next = right.next;
    if (left.next != kEnd) symbols[left.next].previous = best.left;
    propose(left.previous);
    propose(best.left);
  }
  for (std::size_t i = 0; i != kEnd; i = symbols[i].next) output.push_back(symbols[i].token);
}

const std::string& Tokenizer::token_bytes(TokenId token) const {
  check(token >= 0 && token < vocab_size(), "tokenizer: token id out of range");
  return tokens_[static_cast<std::size_t>(token)];
}

bool Tokenizer::is_control(TokenId token) const {
  check(token >= 0 && token < vocab_size(), "tokenizer: token id out of range");
  return control_[static_cast<std::size_t>(token)];
}

std::string Tokenizer::decode(std::span<const TokenId> tokens, bool skip_control) const {
  std::string text;
  for (TokenId token : tokens) {
    if (!skip_control || !is_control(token)) text += token_bytes(token);
  }
  return text;
}

std::optional<TokenId> Tokenizer::control_token(std::string_view text) const {
  for (const AddedToken& token : added_tokens_) {
    if (token.control && token.text == text) return token.id;
  }
  return std::nullopt;
}

std::string StreamDecoder::push(TokenId token) {
  if (tokenizer_->is_control(token)) return {};
  pending_ += tokenizer_->token_bytes(token);
  const std::size_t ready = complete_utf8_prefix(pending_);
  std::string text = pending_.substr(0, ready);
  pending_.erase(0, ready);
  return text;
}

std::string StreamDecoder::finish() { return std::exchange(pending_, {}); }

}  // namespace tensorforge
