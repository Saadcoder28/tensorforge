#include "tensorforge/chat.h"

#include <string_view>

#include "tensorforge/error.h"

namespace tensorforge {

bool supports_chatml(const Tokenizer& tokenizer) {
  return tokenizer.control_token("<|im_start|>") && tokenizer.control_token("<|im_end|>");
}

ChatPrompt chatml_prompt(const Tokenizer& tokenizer, std::span<const ChatMessage> messages) {
  check(supports_chatml(tokenizer), "chat: this tokenizer has no ChatML tokens");
  check(!messages.empty(), "chat: there are no messages");
  const TokenId start = *tokenizer.control_token("<|im_start|>");
  ChatPrompt prompt;
  prompt.end_of_turn = *tokenizer.control_token("<|im_end|>");

  const auto append = [&](std::string_view text) {
    const auto encoded = tokenizer.encode(text, ControlTokens::kAsText);
    prompt.tokens.insert(prompt.tokens.end(), encoded.begin(), encoded.end());
  };
  const auto add_message = [&](const ChatMessage& message) {
    check(message.role == "system" || message.role == "user" || message.role == "assistant",
          "chat: unknown role " + message.role);
    prompt.tokens.push_back(start);
    append(message.role + "\n" + message.content);
    prompt.tokens.push_back(prompt.end_of_turn);
    append("\n");
  };
  if (messages.front().role != "system") {
    add_message({"system", "You are a helpful AI assistant named SmolLM, trained by Hugging Face"});
  }
  for (const ChatMessage& message : messages) add_message(message);
  prompt.tokens.push_back(start);
  append("assistant\n");
  return prompt;
}

}  // namespace tensorforge
