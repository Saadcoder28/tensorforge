#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace tensorforge {

struct Codepoint {
  char32_t value;
  std::size_t length;  // Bytes used in the UTF-8 text.
  bool valid;
};

// Decodes the code point at `offset`, which must be inside `text`. A malformed or truncated
// sequence gives U+FFFD with length 1 and valid = false.
Codepoint decode_utf8(std::string_view text, std::size_t offset);
void append_utf8(std::string& text, char32_t codepoint);

// Length of the longest prefix of `text` that does not end in the middle of a character.
std::size_t complete_utf8_prefix(std::string_view text);

bool is_letter(char32_t codepoint);      // General category L*
bool is_number(char32_t codepoint);      // General category N*
bool is_whitespace(char32_t codepoint);  // White_Space property

}  // namespace tensorforge
