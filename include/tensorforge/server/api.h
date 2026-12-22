#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "tensorforge/generator.h"
#include "tensorforge/tokenizer.h"

// Translates between the JSON of OpenAI's completion endpoints and the engine, without any input or
// output.
namespace tensorforge::server {

enum class Endpoint : std::uint8_t { kCompletions, kChatCompletions };

struct CompletionRequest {
  std::vector<TokenId> prompt;
  GenerationOptions options;
  std::vector<std::string> stop;  // The answer ends before the first of these texts.
  bool stream = false;
  bool include_usage = false;  // Ends a stream with a chunk that holds the token counts.
};

struct RequestDefaults {
  std::int64_t max_tokens = 256;
  std::uint64_t seed = 0;  // For requests that do not name one.
};

// Reads a request body. Throws Error if it is malformed, or if it asks for something that would
// change the answer and is not implemented. Ignoring such a field would be a silent wrong answer.
CompletionRequest parse_completion_request(Endpoint endpoint, std::string_view body,
                                           const Tokenizer& tokenizer,
                                           const RequestDefaults& defaults);

// Cuts a text that arrives in pieces before the first stop string. Text that may turn out to be the
// beginning of a stop string is held back, so that a stream never shows part of one.
class StopMatcher {
 public:
  explicit StopMatcher(std::vector<std::string> stops) : stops_(std::move(stops)) {}

  // Returns the text that is safe to send now. Nothing more comes after a stop string was found.
  std::string push(std::string_view text);
  // Returns the text that was held back, when no more will come.
  std::string finish();
  bool stopped() const { return stopped_; }

 private:
  std::vector<std::string> stops_;
  std::string held_;
  bool stopped_ = false;
};

// What all parts of one response have in common.
struct ResponseInfo {
  Endpoint endpoint;
  std::string id;
  std::string model;
  std::int64_t created;  // Seconds since 1970.
};

std::string completion_json(const ResponseInfo& info, std::string_view text,
                            std::int64_t prompt_tokens, const GenerationResult& result);

// The parts of a stream: a start for chats, one chunk per piece of text, an end, and token counts.
std::string start_chunk_json(const ResponseInfo& info);
std::string text_chunk_json(const ResponseInfo& info, std::string_view text);
std::string end_chunk_json(const ResponseInfo& info, FinishReason reason);
std::string usage_chunk_json(const ResponseInfo& info, std::int64_t prompt_tokens,
                             const GenerationResult& result);

std::string models_json(std::string_view model);
std::string error_json(int status, std::string_view message);

}  // namespace tensorforge::server
