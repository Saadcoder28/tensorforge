#pragma once

#include <span>
#include <string>
#include <vector>

#include "tensorforge/tokenizer.h"

namespace tensorforge {

struct ChatMessage {
  std::string role;  // "system", "user" or "assistant".
  std::string content;
};

struct ChatPrompt {
  std::vector<TokenId> tokens;
  TokenId end_of_turn = 0;  // Add this to the stop tokens.
};

// Whether the tokenizer has the control tokens of ChatML.
bool supports_chatml(const Tokenizer& tokenizer);

// Formats a conversation in ChatML, the format of SmolLM2-Instruct, and opens the assistant's turn.
// Message text cannot produce control tokens, so a user cannot forge another speaker's turn. If the
// first message is not from the system, SmolLM2's own system message goes first, as in its
// template.
ChatPrompt chatml_prompt(const Tokenizer& tokenizer, std::span<const ChatMessage> messages);

}  // namespace tensorforge
