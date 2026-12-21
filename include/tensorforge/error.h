#pragma once

#include <stdexcept>
#include <string>

namespace tensorforge {

// Every failure that TensorForge detects itself is reported as this type.
class Error : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// Throws Error(message) unless `condition` holds. Used for caller mistakes and malformed files, so
// it stays active in release builds. Hot loops must not call it.
inline void check(bool condition, const char* message) {
  if (!condition) throw Error(message);
}
inline void check(bool condition, const std::string& message) {
  if (!condition) throw Error(message);
}

}  // namespace tensorforge
