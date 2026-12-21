#include "tensorforge/unicode.h"

#include <algorithm>
#include <iterator>

namespace tensorforge {
namespace {

struct Range {
  char32_t first;
  char32_t last;
};

#include "unicode_tables.inc"

template <std::size_t N>
bool contains(const Range (&ranges)[N], char32_t codepoint) {
  const Range* range =
      std::upper_bound(std::begin(ranges), std::end(ranges), codepoint,
                       [](char32_t value, const Range& entry) { return value < entry.first; });
  return range != std::begin(ranges) && codepoint <= std::prev(range)->last;
}

unsigned char byte_at(std::string_view text, std::size_t index) {
  return static_cast<unsigned char>(text[index]);
}

// Bytes in the sequence that starts with `lead`, or 0 if no sequence can start with it.
std::size_t sequence_length(unsigned char lead) {
  if (lead < 0x80) return 1;
  if (lead >= 0xC2 && lead <= 0xDF) return 2;
  if (lead >= 0xE0 && lead <= 0xEF) return 3;
  if (lead >= 0xF0 && lead <= 0xF4) return 4;
  return 0;
}

}  // namespace

Codepoint decode_utf8(std::string_view text, std::size_t offset) {
  constexpr Codepoint kInvalid{0xFFFD, 1, false};
  constexpr char32_t kSmallest[] = {0, 0, 0x80, 0x800, 0x10000};
  const unsigned char lead = byte_at(text, offset);
  const std::size_t length = sequence_length(lead);
  if (length == 0 || length > text.size() - offset) return kInvalid;
  if (length == 1) return {lead, 1, true};

  char32_t value = lead & (0x7Fu >> length);
  for (std::size_t i = 1; i < length; ++i) {
    const unsigned char byte = byte_at(text, offset + i);
    if ((byte & 0xC0) != 0x80) return kInvalid;
    value = (value << 6) | (byte & 0x3Fu);
  }
  const bool surrogate = value >= 0xD800 && value <= 0xDFFF;
  if (value < kSmallest[length] || value > 0x10FFFF || surrogate) return kInvalid;
  return {value, length, true};
}

void append_utf8(std::string& text, char32_t codepoint) {
  const auto append = [&text](char32_t byte) { text += static_cast<char>(byte); };
  if (codepoint < 0x80) {
    append(codepoint);
  } else if (codepoint < 0x800) {
    append(0xC0 | (codepoint >> 6));
    append(0x80 | (codepoint & 0x3F));
  } else if (codepoint < 0x10000) {
    append(0xE0 | (codepoint >> 12));
    append(0x80 | ((codepoint >> 6) & 0x3F));
    append(0x80 | (codepoint & 0x3F));
  } else {
    append(0xF0 | (codepoint >> 18));
    append(0x80 | ((codepoint >> 12) & 0x3F));
    append(0x80 | ((codepoint >> 6) & 0x3F));
    append(0x80 | (codepoint & 0x3F));
  }
}

std::size_t complete_utf8_prefix(std::string_view text) {
  // Only the last three bytes can belong to an unfinished character.
  for (std::size_t back = 1; back <= std::min<std::size_t>(3, text.size()); ++back) {
    const unsigned char byte = byte_at(text, text.size() - back);
    if ((byte & 0xC0) == 0x80) continue;
    return sequence_length(byte) > back ? text.size() - back : text.size();
  }
  return text.size();
}

bool is_letter(char32_t codepoint) { return contains(kLetters, codepoint); }
bool is_number(char32_t codepoint) { return contains(kNumbers, codepoint); }

bool is_whitespace(char32_t codepoint) {
  return (codepoint >= 0x9 && codepoint <= 0xD) || codepoint == 0x20 || codepoint == 0x85 ||
         codepoint == 0xA0 || codepoint == 0x1680 || (codepoint >= 0x2000 && codepoint <= 0x200A) ||
         codepoint == 0x2028 || codepoint == 0x2029 || codepoint == 0x202F || codepoint == 0x205F ||
         codepoint == 0x3000;
}

}  // namespace tensorforge
