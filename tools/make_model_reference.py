#!/usr/bin/env python3
"""Records what Transformers computes for a real checkpoint, for tests/model_reference_test.cpp.

Usage: make_model_reference.py MODEL_DIR [--extended]
Writes MODEL_DIR/reference/cases.json and MODEL_DIR/reference/logits.safetensors.
"""

import argparse
import json
import pathlib

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
    "In 1969, Apollo 11 landed on the Moon. Größe, 你好, 🙂. The next year,",
    "<|im_start|>user\nWhat is gravity?<|im_end|>\n<|im_start|>assistant\n",
    # Several hundred tokens, so that late positions and long attention rows are covered too.
    "The history of computing is a history of memory. " * 40 + "In short,",
]
NEW_TOKENS = 32
# --extended adds 20 prompts with 256 new tokens each. The test then takes minutes, not seconds.
TOPICS = [
    "ocean tides", "the French Revolution", "binary search", "photosynthesis", "how to bake bread",
    "GPU memory", "chess openings", "the Moon", "tax law", "jazz", "volcanoes", "Python decorators",
    "Shakespeare", "vaccines", "black holes", "football", "prime numbers", "coffee",
    "the Roman Empire", "neural networks",
]  # fmt: skip
EXTENDED_NEW_TOKENS = 256


def extended_prompt(index, topic):
    if index % 2 == 0:
        return f"An article about {topic}:\n\n"
    return f"<|im_start|>user\nTell me about {topic}.<|im_end|>\n<|im_start|>assistant\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=pathlib.Path)
    parser.add_argument("--extended", action="store_true")
    arguments = parser.parse_args()
    directory = arguments.model
    prompts = [(prompt, NEW_TOKENS) for prompt in PROMPTS]
    if arguments.extended:
        prompts += [(extended_prompt(*item), EXTENDED_NEW_TOKENS) for item in enumerate(TOPICS)]
    tokenizer = AutoTokenizer.from_pretrained(directory)
    model = AutoModelForCausalLM.from_pretrained(
        directory, dtype=torch.float32, attn_implementation="eager"
    ).eval()

    cases, tensors = [], {}
    for index, (prompt, new_tokens) in enumerate(prompts):
        tokens = tokenizer(prompt, return_tensors="pt").input_ids
        with torch.no_grad():
            logits = model(tokens).logits[0]
            output = model.generate(
                tokens,
                attention_mask=torch.ones_like(tokens),
                max_new_tokens=new_tokens,
                do_sample=False,
                repetition_penalty=1.0,
            )[0, tokens.shape[1] :]
        # The last rows are enough to compare and keep the file small.
        tensors[f"logits.{index}"] = logits[-16:].contiguous().clone()
        cases.append(
            {
                "text": prompt,
                "tokens": tokens[0].tolist(),
                "new_tokens": new_tokens,
                "greedy": output.tolist(),
            }
        )

    reference = directory / "reference"
    reference.mkdir(exist_ok=True)
    save_file(tensors, reference / "logits.safetensors")
    (reference / "cases.json").write_text(json.dumps(cases, indent=1) + "\n")


if __name__ == "__main__":
    main()
