#!/usr/bin/env python3
"""Regenerates tests/fixtures with Hugging Face code as the independent reference.

The tiny model has random weights. It is not useful as a language model, but it runs every code
path of a real Llama checkpoint and is small enough to commit.
"""

import json
import pathlib
import shutil

import tokenizers
import torch
from safetensors.torch import save_file
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.models.llama import modeling_llama

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures"
CONTROL_TOKENS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
TRAINING_TEXT = [
    (ROOT / "LICENSE").read_text(),
    "The quick brown fox jumps over the lazy dog. She's sure they'll say it isn't what we've seen.",
    "Größe, naïve café, señor, Привет мир, 你好世界, こんにちは, 안녕하세요, مرحبا, שלום 🙂🚀",
    "for (int i = 0; i < n; ++i) {\n\t\tsum += x[i] * w[i];\n    }\n",
]
TOKENIZER_CASES = [
    "",
    " ",
    "Hello world",
    "  leading and trailing  ",
    "a\n\n  b\t\tc \n",
    "It's we'll they've I'm you're he'd isn't 'tis ''s 'S",
    "In 2024, 3.14159 and 1234567890 or x86_64 ½ ² Ⅷ ٣",
    "naïve café Größe Привет 你好世界 こんにちは 안녕 مرحبا שלום",
    "🙂🚀 👩‍👩‍👧 e\u0301 \u200b zero-width",
    "nbsp\u00a0here\u3000ideographic \u2003 em",
    "!!!??? ... --- ===> ([{}])",
    "for (int i = 0; i < n; ++i) { x[i] *= 2.0f; }",
    "a" * 500,
    " " * 65 + "x",
    "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n",
    "<|im_start|<|im_start|>|> <|endoftext|><|endoftext|>",
    "NOTWITHSTANDING the License, Derivative Works shall contribute",
]


def make_tokenizer(directory):
    tokenizer = tokenizers.Tokenizer(tokenizers.models.BPE())
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Sequence(
        [
            tokenizers.pre_tokenizers.Digits(individual_digits=True),
            tokenizers.pre_tokenizers.ByteLevel(add_prefix_space=False),
        ]
    )
    tokenizer.post_processor = tokenizers.processors.ByteLevel(trim_offsets=True)
    tokenizer.decoder = tokenizers.decoders.ByteLevel()
    trainer = tokenizers.trainers.BpeTrainer(
        vocab_size=512,
        special_tokens=CONTROL_TOKENS,
        initial_alphabet=sorted(tokenizers.pre_tokenizers.ByteLevel.alphabet()),
        show_progress=False,
    )
    tokenizer.train_from_iterator(TRAINING_TEXT, trainer)
    tokenizer.save(str(directory / "tokenizer.json"))
    cases = [{"text": text, "ids": tokenizer.encode(text).ids} for text in TOKENIZER_CASES]
    (directory / "tokenizer_cases.json").write_text(json.dumps(cases, indent=1) + "\n")
    return tokenizer.get_vocab_size()


def make_model(directory, vocab_size):
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=3,
        num_attention_heads=6,
        num_key_value_heads=2,
        max_position_embeddings=128,
        rms_norm_eps=1e-5,
        rope_theta=100000.0,
        tie_word_embeddings=True,
        # Large enough for attention patterns to be far from uniform.
        initializer_range=0.3,
        bos_token_id=1,
        eos_token_id=2,
        attn_implementation="eager",
    )
    model = LlamaForCausalLM(config).eval()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "norm" in name:  # Otherwise all ones, which would hide a missing norm weight.
                parameter.uniform_(0.5, 1.5)
        for parameter in model.parameters():  # Match what the BF16 checkpoint can store.
            parameter.copy_(parameter.to(torch.bfloat16).to(torch.float32))
        tokens = torch.randint(0, vocab_size, (1, 40))
        logits = model(tokens).logits[0]
        generated = model.generate(
            tokens[:, :8], max_new_tokens=32, do_sample=False, eos_token_id=None, pad_token_id=0
        )[0]
    save_file(
        {
            "tokens": tokens[0].to(torch.int32),
            "logits": logits.contiguous(),
            "generated": generated.to(torch.int32),
        },
        directory / "reference.safetensors",
    )
    model.to(torch.bfloat16).save_pretrained(directory)
    (directory / "generation_config.json").unlink(missing_ok=True)


def make_kernels(path):
    """One call of each Hugging Face building block, so that a failure points at one kernel."""
    torch.manual_seed(1)
    rows, heads, kv_heads, head_dim, past = 5, 6, 2, 8, 7
    dim = heads * head_dim
    theta = 100000.0
    config = LlamaConfig(
        hidden_size=dim,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        rope_theta=theta,
        max_position_embeddings=64,
    )

    x = torch.randn(rows, dim) * 3
    norm = modeling_llama.LlamaRMSNorm(dim, eps=1e-5)
    torch.nn.init.uniform_(norm.weight, 0.5, 1.5)

    rope_input = torch.randn(1, heads, rows, head_dim)
    positions = torch.arange(past, past + rows)[None]
    cos, sin = modeling_llama.LlamaRotaryEmbedding(config)(rope_input, positions)
    rope_output, _ = modeling_llama.apply_rotary_pos_emb(rope_input, rope_input, cos, sin)

    total = past + rows
    q = torch.randn(1, heads, rows, head_dim)
    k = torch.randn(1, kv_heads, total, head_dim)
    v = torch.randn(1, kv_heads, total, head_dim)
    repeat = heads // kv_heads
    mask = torch.ones(rows, total, dtype=torch.bool).tril(diagonal=past)
    attended = torch.nn.functional.scaled_dot_product_attention(
        q, k.repeat_interleave(repeat, 1), v.repeat_interleave(repeat, 1), attn_mask=mask
    )

    gate, up = torch.randn(64) * 4, torch.randn(64)
    logits = torch.randn(100) * 30

    def rows_first(tensor):  # [1, heads, rows, dim] to our [rows, heads, dim]
        return tensor[0].transpose(0, 1).contiguous()

    save_file(
        {
            "norm.x": x,
            "norm.weight": norm.weight.detach(),
            "norm.out": norm(x).detach().contiguous(),
            "rope.x": rows_first(rope_input),
            "rope.out": rows_first(rope_output),
            "attention.q": rows_first(q),
            "attention.k": rows_first(k),
            "attention.v": rows_first(v),
            "attention.out": rows_first(attended),
            "silu.gate": gate,
            "silu.up": up,
            "silu.out": torch.nn.functional.silu(gate) * up,
            "softmax.x": logits,
            "softmax.out": torch.softmax(logits, 0),
        },
        path,
    )


def main():
    shutil.rmtree(FIXTURES, ignore_errors=True)
    model_directory = FIXTURES / "tiny_llama"
    model_directory.mkdir(parents=True)
    make_model(model_directory, make_tokenizer(model_directory))
    make_kernels(FIXTURES / "kernels.safetensors")


if __name__ == "__main__":
    main()
