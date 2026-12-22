#include "tensorforge/json.h"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <locale>
#include <sstream>
#include <unordered_set>
#include <utility>

#include "tensorforge/error.h"
#include "tensorforge/unicode.h"

namespace tensorforge::json {
namespace {

// The parser recurses once per nesting level, so hostile input must not choose the stack depth.
constexpr int kMaxDepth = 128;

class Parser {
 public:
  explicit Parser(std::string_view text) : text_(text) {}

  Value parse_document() {
    Value value = parse_value(0);
    skip_whitespace();
    if (position_ != text_.size()) fail("unexpected text after the document");
    return value;
  }

 private:
  [[noreturn]] void fail(const std::string& reason) const {
    throw Error("JSON: " + reason + " at byte " + std::to_string(position_));
  }

  char peek() const { return position_ < text_.size() ? text_[position_] : '\0'; }

  bool consume(char expected) {
    if (position_ >= text_.size() || text_[position_] != expected) return false;
    ++position_;
    return true;
  }

  void expect(char expected) {
    if (!consume(expected)) fail(std::string("expected '") + expected + "'");
  }

  void skip_whitespace() {
    while (position_ < text_.size()) {
      const char c = text_[position_];
      if (c != ' ' && c != '\n' && c != '\t' && c != '\r') return;
      ++position_;
    }
  }

  void expect_word(std::string_view word) {
    if (text_.substr(position_, word.size()) != word) fail("unexpected character");
    position_ += word.size();
  }

  Value parse_value(int depth) {
    if (depth > kMaxDepth) fail("nesting is too deep");
    skip_whitespace();
    switch (peek()) {
      case '{':
        return parse_object(depth);
      case '[':
        return parse_array(depth);
      case '"':
        return Value(parse_string());
      case 't':
        expect_word("true");
        return Value(true);
      case 'f':
        expect_word("false");
        return Value(false);
      case 'n':
        expect_word("null");
        return Value();
      default:
        return parse_number();
    }
  }

  Value parse_object(int depth) {
    expect('{');
    Value::Object members;
    std::unordered_set<std::string> keys;
    skip_whitespace();
    if (consume('}')) return Value(std::move(members));
    do {
      skip_whitespace();
      std::string key = parse_string();
      if (!keys.insert(key).second) fail("repeated key \"" + key + "\"");
      skip_whitespace();
      expect(':');
      Value value = parse_value(depth + 1);
      members.push_back({std::move(key), std::move(value)});
      skip_whitespace();
    } while (consume(','));
    expect('}');
    return Value(std::move(members));
  }

  Value parse_array(int depth) {
    expect('[');
    Value::Array values;
    skip_whitespace();
    if (consume(']')) return Value(std::move(values));
    do {
      values.push_back(parse_value(depth + 1));
      skip_whitespace();
    } while (consume(','));
    expect(']');
    return Value(std::move(values));
  }

  std::string parse_string() {
    expect('"');
    std::string result;
    while (true) {
      if (position_ >= text_.size()) fail("unterminated string");
      const char c = text_[position_];
      if (static_cast<unsigned char>(c) < 0x20) fail("control character in string");
      ++position_;
      if (c == '"') return result;
      if (c != '\\') {
        result += c;
        continue;
      }
      parse_escape(result);
    }
  }

  void parse_escape(std::string& result) {
    const char c = peek();
    ++position_;
    switch (c) {
      case '"':
      case '\\':
      case '/':
        result += c;
        return;
      case 'b':
        result += '\b';
        return;
      case 'f':
        result += '\f';
        return;
      case 'n':
        result += '\n';
        return;
      case 'r':
        result += '\r';
        return;
      case 't':
        result += '\t';
        return;
      case 'u':
        append_utf8(result, parse_escaped_codepoint());
        return;
      default:
        fail("invalid escape");
    }
  }

  // Code points above U+FFFF are written as two \u escapes, a high and a low surrogate.
  char32_t parse_escaped_codepoint() {
    const char32_t high = parse_hex4();
    if (high >= 0xDC00 && high <= 0xDFFF) fail("unpaired surrogate");
    if (high < 0xD800 || high > 0xDBFF) return high;
    if (!consume('\\') || !consume('u')) fail("unpaired surrogate");
    const char32_t low = parse_hex4();
    if (low < 0xDC00 || low > 0xDFFF) fail("unpaired surrogate");
    return 0x10000 + ((high - 0xD800) << 10) + (low - 0xDC00);
  }

  char32_t parse_hex4() {
    char32_t value = 0;
    for (int i = 0; i < 4; ++i) {
      const char c = peek();
      char32_t digit = 0;
      if (c >= '0' && c <= '9') {
        digit = static_cast<char32_t>(c - '0');
      } else if (c >= 'a' && c <= 'f') {
        digit = static_cast<char32_t>(c - 'a' + 10);
      } else if (c >= 'A' && c <= 'F') {
        digit = static_cast<char32_t>(c - 'A' + 10);
      } else {
        fail("invalid \\u escape");
      }
      value = value * 16 + digit;
      ++position_;
    }
    return value;
  }

  void skip_digits() {
    if (peek() < '0' || peek() > '9') fail("invalid number");
    while (peek() >= '0' && peek() <= '9') ++position_;
  }

  Value parse_number() {
    const std::size_t start = position_;
    consume('-');
    if (!consume('0')) skip_digits();
    if (consume('.')) skip_digits();
    if (consume('e') || consume('E')) {
      if (!consume('+')) consume('-');
      skip_digits();
    }
    // strtod obeys the global locale, and not every standard library has from_chars for double.
    std::istringstream stream{std::string(text_.substr(start, position_ - start))};
    stream.imbue(std::locale::classic());
    double value = 0.0;
    stream >> value;
    if (!stream || !std::isfinite(value)) fail("number out of range");
    return Value(value);
  }

  std::string_view text_;
  std::size_t position_ = 0;
};

template <typename T, typename Data>
const T& get(const Data& data, const char* expected) {
  const T* value = std::get_if<T>(&data);
  if (value == nullptr) throw Error(std::string("JSON: value is not ") + expected);
  return *value;
}

}  // namespace

Value::Value() = default;
Value::Value(bool value) : data_(value) {}
Value::Value(double value) : data_(value) {}
Value::Value(std::string value) : data_(std::move(value)) {}
Value::Value(Array value) : data_(std::move(value)) {}
Value::Value(Object value) : data_(std::move(value)) {}
Value::Value(const Value&) = default;
Value::Value(Value&&) noexcept = default;
Value& Value::operator=(const Value&) = default;
Value& Value::operator=(Value&&) noexcept = default;
Value::~Value() = default;

bool Value::as_bool() const { return get<bool>(data_, "a boolean"); }
double Value::as_double() const { return get<double>(data_, "a number"); }
const std::string& Value::as_string() const { return get<std::string>(data_, "a string"); }
const Value::Array& Value::as_array() const { return get<Array>(data_, "an array"); }
const Value::Object& Value::as_object() const { return get<Object>(data_, "an object"); }

std::int64_t Value::as_int() const {
  constexpr double kLargestExact = 9007199254740992.0;  // 2^53
  const double value = as_double();
  check(std::abs(value) <= kLargestExact && std::trunc(value) == value,
        "JSON: value is not an exact integer");
  return static_cast<std::int64_t>(value);
}

const Value* Value::find(std::string_view key) const {
  const Object* object = std::get_if<Object>(&data_);
  if (object == nullptr) return nullptr;
  for (const Member& member : *object) {
    if (member.key == key) return &member.value;
  }
  return nullptr;
}

const Value* Value::find_set(std::string_view key) const {
  const Value* value = find(key);
  return value != nullptr && !value->is_null() ? value : nullptr;
}

const Value& Value::at(std::string_view key) const {
  const Value* value = find(key);
  if (value == nullptr) throw Error("JSON: missing key \"" + std::string(key) + "\"");
  return *value;
}

Value parse(std::string_view text) { return Parser(text).parse_document(); }

Value parse_file(const std::filesystem::path& path) {
  std::ifstream stream(path, std::ios::binary);
  check(stream.good(), "cannot open " + path.string());
  const std::string text{std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
  try {
    return parse(text);
  } catch (const Error& error) {
    throw Error(path.string() + ": " + error.what());
  }
}

std::string quote(std::string_view text) {
  std::string json = "\"";
  for (std::size_t i = 0; i < text.size();) {
    const Codepoint codepoint = decode_utf8(text, i);
    i += codepoint.length;
    if (codepoint.value == U'"' || codepoint.value == U'\\') {
      json += '\\';
      json += static_cast<char>(codepoint.value);
    } else if (codepoint.value < 0x20) {
      char escape[8];
      std::snprintf(escape, sizeof(escape), "\\u%04x", static_cast<unsigned>(codepoint.value));
      json += escape;
    } else {
      append_utf8(json, codepoint.value);
    }
  }
  return json + '"';
}

}  // namespace tensorforge::json
