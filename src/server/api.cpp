#include "tensorforge/server/api.h"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>

#include "tensorforge/chat.h"
#include "tensorforge/error.h"
#include "tensorforge/json.h"

namespace tensorforge::server {
namespace {

double number_in(const json::Value& value, const std::string& name, double low, double high) {
  const double number = value.as_double();
  check(number >= low && number <= high, name + " is out of range");
  return number;
}

// Text is a string, or for chats a list of {"type": "text", "text": ...}.
std::string read_content(const json::Value& content) {
  if (content.is_string()) return content.as_string();
  std::string text;
  for (const json::Value& part : content.as_array()) {
    check(part.at("type").as_string() == "text", "only text content is supported");
    text += part.at("text").as_string();
  }
  return text;
}

std::vector<TokenId> read_prompt(const json::Value& prompt, const Tokenizer& tokenizer) {
  if (prompt.is_string()) return tokenizer.encode(prompt.as_string(), ControlTokens::kAsText);
  std::vector<TokenId> tokens;
  check(prompt.is_array(), "prompt must be a string or a list of token ids");
  for (const json::Value& token : prompt.as_array()) {
    check(token.is_number(), "only one prompt per request is supported");
    const std::int64_t id = token.as_int();
    check(id >= 0 && id < tokenizer.vocab_size(), "token id out of range");
    tokens.push_back(static_cast<TokenId>(id));
  }
  return tokens;
}

const char* finish_reason(FinishReason reason) {
  return reason == FinishReason::kStopToken ? "stop" : "length";
}

std::string envelope(const ResponseInfo& info, std::string_view object, std::string_view rest) {
  std::string json = "{\"id\":" + json::quote(info.id) + ",\"object\":" + json::quote(object);
  json += ",\"created\":" + std::to_string(info.created) + ",\"model\":" + json::quote(info.model);
  json += ",";
  json += rest;
  json += "}";
  return json;
}

std::string usage(std::int64_t prompt_tokens, const GenerationResult& result) {
  const auto completion = static_cast<std::int64_t>(result.tokens.size());
  return "\"usage\":{\"prompt_tokens\":" + std::to_string(prompt_tokens) +
         ",\"completion_tokens\":" + std::to_string(completion) +
         ",\"total_tokens\":" + std::to_string(prompt_tokens + completion) +
         ",\"prompt_tokens_details\":{\"cached_tokens\":" +
         std::to_string(result.cached_prompt_tokens) + "}}";
}

// `content` is the member that holds the text, such as "text":"...".
std::string choices(std::string_view content, const char* reason) {
  std::string json = "\"choices\":[{\"index\":0,";
  json += content;
  json += ",\"logprobs\":null,\"finish_reason\":";
  json += reason == nullptr ? "null" : json::quote(reason);
  json += "}]";
  return json;
}

const char* chunk_object(Endpoint endpoint) {
  return endpoint == Endpoint::kChatCompletions ? "chat.completion.chunk" : "text_completion";
}

}  // namespace

CompletionRequest parse_completion_request(Endpoint endpoint, std::string_view body,
                                           const Tokenizer& tokenizer,
                                           const RequestDefaults& defaults) {
  const json::Value root = json::parse(body);
  CompletionRequest request;
  request.options.max_new_tokens = defaults.max_tokens;
  request.options.sampling.temperature = 1.0f;  // OpenAI's default.
  request.options.sampling.seed = defaults.seed;
  const bool chat = endpoint == Endpoint::kChatCompletions;
  bool has_prompt = false;

  for (const auto& [name, value] : root.as_object()) {
    if (value.is_null()) continue;  // The same as leaving it out.
    if (name == "messages" && chat) {
      std::vector<ChatMessage> messages;
      for (const json::Value& message : value.as_array()) {
        messages.push_back({message.at("role").as_string(), read_content(message.at("content"))});
      }
      ChatPrompt prompt = chatml_prompt(tokenizer, messages);
      request.prompt = std::move(prompt.tokens);
      request.options.stop_tokens.push_back(prompt.end_of_turn);
      has_prompt = true;
    } else if (name == "prompt" && !chat) {
      request.prompt = read_prompt(value, tokenizer);
      has_prompt = true;
    } else if (name == "max_tokens" || (name == "max_completion_tokens" && chat)) {
      request.options.max_new_tokens = value.as_int();
      check(request.options.max_new_tokens > 0, name + " must be positive");
    } else if (name == "temperature") {
      request.options.sampling.temperature = static_cast<float>(number_in(value, name, 0, 2));
    } else if (name == "top_p") {
      request.options.sampling.top_p = static_cast<float>(number_in(value, name, 0, 1));
    } else if (name == "top_k") {  // Not in OpenAI's API, but common.
      request.options.sampling.top_k = static_cast<std::int32_t>(
          number_in(value, name, 0, std::numeric_limits<std::int32_t>::max()));
    } else if (name == "seed") {
      request.options.sampling.seed = static_cast<std::uint64_t>(value.as_int());
    } else if (name == "ignore_eos") {  // For benchmarks. Not in OpenAI's API either.
      request.options.ignore_eos = value.as_bool();
    } else if (name == "stop") {
      if (value.is_string()) {
        request.stop.push_back(value.as_string());
      } else {
        for (const json::Value& stop : value.as_array()) request.stop.push_back(stop.as_string());
      }
      check(request.stop.size() <= 4, "stop allows up to 4 texts");  // The same limit as OpenAI's.
      for (const std::string& stop : request.stop) check(!stop.empty(), "stop must not be empty");
    } else if (name == "stream") {
      request.stream = value.as_bool();
    } else if (name == "stream_options") {
      if (const json::Value* include = value.find_set("include_usage")) {
        request.include_usage = include->as_bool();
      }
    } else if (name == "n" || name == "best_of") {
      check(value.as_int() == 1, name + " other than 1 is not supported");
    } else if (name == "presence_penalty" || name == "frequency_penalty") {
      check(value.as_double() == 0, name + " is not supported");
    } else if (name != "model" && name != "user") {  // These do not change the answer.
      throw Error("unsupported parameter: " + name);
    }
  }
  check(has_prompt, chat ? "messages is required" : "prompt is required");
  return request;
}

std::string StopMatcher::push(std::string_view text) {
  if (stopped_) return {};
  held_ += text;
  std::size_t first = std::string::npos;
  for (const std::string& stop : stops_) first = std::min(first, held_.find(stop));
  if (first != std::string::npos) {
    stopped_ = true;
    held_.resize(first);
    return std::exchange(held_, {});
  }
  // The longest end of the text that begins some stop string.
  std::size_t keep = 0;
  for (const std::string& stop : stops_) {
    for (std::size_t length = std::min(stop.size() - 1, held_.size()); length > keep; --length) {
      if (held_.ends_with(std::string_view(stop).substr(0, length))) keep = length;
    }
  }
  std::string safe = held_.substr(0, held_.size() - keep);
  held_.erase(0, safe.size());
  return safe;
}

std::string StopMatcher::finish() { return std::exchange(held_, {}); }

std::string completion_json(const ResponseInfo& info, std::string_view text,
                            std::int64_t prompt_tokens, const GenerationResult& result) {
  const bool chat = info.endpoint == Endpoint::kChatCompletions;
  const std::string content =
      chat ? "\"message\":{\"role\":\"assistant\",\"content\":" + json::quote(text) + "}"
           : "\"text\":" + json::quote(text);
  return envelope(
      info, chat ? "chat.completion" : "text_completion",
      choices(content, finish_reason(result.finish_reason)) + "," + usage(prompt_tokens, result));
}

std::string start_chunk_json(const ResponseInfo& info) {
  return envelope(info, chunk_object(info.endpoint),
                  choices("\"delta\":{\"role\":\"assistant\",\"content\":\"\"}", nullptr));
}

std::string text_chunk_json(const ResponseInfo& info, std::string_view text) {
  const std::string content = info.endpoint == Endpoint::kChatCompletions
                                  ? "\"delta\":{\"content\":" + json::quote(text) + "}"
                                  : "\"text\":" + json::quote(text);
  return envelope(info, chunk_object(info.endpoint), choices(content, nullptr));
}

std::string end_chunk_json(const ResponseInfo& info, FinishReason reason) {
  const bool chat = info.endpoint == Endpoint::kChatCompletions;
  return envelope(info, chunk_object(info.endpoint),
                  choices(chat ? "\"delta\":{}" : "\"text\":\"\"", finish_reason(reason)));
}

std::string usage_chunk_json(const ResponseInfo& info, std::int64_t prompt_tokens,
                             const GenerationResult& result) {
  return envelope(info, chunk_object(info.endpoint),
                  "\"choices\":[]," + usage(prompt_tokens, result));
}

std::string models_json(std::string_view model) {
  return "{\"object\":\"list\",\"data\":[{\"id\":" + json::quote(model) +
         ",\"object\":\"model\",\"created\":0,\"owned_by\":\"tensorforge\"}]}";
}

std::string error_json(int status, std::string_view message) {
  const char* type = status >= 500 ? "server_error" : "invalid_request_error";
  return "{\"error\":{\"message\":" + json::quote(message) + ",\"type\":" + json::quote(type) +
         ",\"param\":null,\"code\":null}}";
}

}  // namespace tensorforge::server
