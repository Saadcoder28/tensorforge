#pragma once

#include <memory>
#include <string_view>

#include "tensorforge/backend.h"

namespace tensorforge {

// Creates the backend for "cpu" or "cuda". Throws if this build or machine does not have it.
// `threads` is for the CPU backend: zero means one per hardware thread.
std::unique_ptr<Backend> make_backend(std::string_view device, int threads = 0);

}  // namespace tensorforge
