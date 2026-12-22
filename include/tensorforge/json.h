#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

// A small strict JSON (RFC 8259) reader for model metadata, tokenizer files and requests.
namespace tensorforge::json {

struct Member;

class Value {
 public:
  using Array = std::vector<Value>;
  using Object = std::vector<Member>;  // In file order. A repeated key is an error.

  // Defined in json.cpp, where Member is complete. Defining them here would need its size too
  // early.
  Value();
  explicit Value(bool value);
  explicit Value(double value);
  explicit Value(std::string value);
  explicit Value(Array value);
  explicit Value(Object value);
  Value(const Value&);
  Value(Value&&) noexcept;
  Value& operator=(const Value&);
  Value& operator=(Value&&) noexcept;
  ~Value();

  bool is_null() const { return std::holds_alternative<std::monostate>(data_); }
  bool is_number() const { return std::holds_alternative<double>(data_); }
  bool is_string() const { return std::holds_alternative<std::string>(data_); }
  bool is_array() const { return std::holds_alternative<Array>(data_); }
  bool is_object() const { return std::holds_alternative<Object>(data_); }

  // Each accessor throws Error if the value has another type.
  bool as_bool() const;
  double as_double() const;
  std::int64_t as_int() const;  // Also throws if the number is not a whole one.
  const std::string& as_string() const;
  const Array& as_array() const;
  const Object& as_object() const;

  // Looks a key up by linear scan. find() returns null if this is not an object or lacks the key;
  // at() throws. find_set() also returns null when the key is present but holds JSON null.
  const Value* find(std::string_view key) const;
  const Value* find_set(std::string_view key) const;
  const Value& at(std::string_view key) const;

 private:
  std::variant<std::monostate, bool, double, std::string, Array, Object> data_;
};

struct Member {
  std::string key;
  Value value;
};

Value parse(std::string_view text);
Value parse_file(const std::filesystem::path& path);

// `text` as a JSON string, with the quotes. Bytes that are not valid UTF-8 become U+FFFD, because
// JSON must be valid UTF-8.
std::string quote(std::string_view text);

}  // namespace tensorforge::json
