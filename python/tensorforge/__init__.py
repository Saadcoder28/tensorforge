"""Python interface to the TensorForge inference engine."""

from __future__ import annotations

import os
from collections.abc import Iterator, Sequence
from typing import Union

from ._core import LLM as _LLM
from ._core import Completion, Error, Options

__all__ = ["LLM", "Completion", "Error"]

Prompt = Union[str, Sequence[int]]
Message = dict[str, str]


def _options(
    *,
    max_tokens: int = 128,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    seed: int = 0,
    stop_tokens: Sequence[int] = (),
    ignore_eos: bool = False,
) -> Options:
    return Options(max_tokens, temperature, top_k, top_p, seed, list(stop_tokens), ignore_eos)


class LLM:
    """A model with its tokenizer and engine.

    ``weights`` is ``compact``, ``f32``, ``int8`` or ``int4``. The last two quantize the matrices
    while loading, which saves memory and costs some accuracy.

    Methods may be called from several threads. Their requests then share batches.

    Keyword arguments of the generating methods: ``max_tokens`` (128), ``temperature`` (0, which
    always picks the most likely token), ``top_k``, ``top_p``, ``seed``, ``stop_tokens`` and
    ``ignore_eos``.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        device: str = "cpu",
        threads: int = 0,
        cache_tokens: int = 16384,
        max_running: int = 32,
        prefix_cache: bool = True,
        weights: str = "compact",
    ) -> None:
        self._llm = _LLM(path, device, threads, cache_tokens, max_running, prefix_cache, weights)

    def encode(self, text: str) -> list[int]:
        """Returns the token ids of a text. Names of control tokens in it stay plain text."""
        return self._llm.encode(text)

    def decode(self, tokens: Sequence[int]) -> str:
        """Returns the text of tokens, without control tokens."""
        return self._llm.decode(list(tokens))

    def generate(self, prompts: Sequence[Prompt], **options) -> list[Completion]:
        """Completes several prompts together. A prompt is a text or a list of token ids."""
        if isinstance(prompts, str):
            raise TypeError("prompts must be a list, for example [prompt]")
        return self._llm.generate(list(prompts), _options(**options))

    def stream(self, prompt: Prompt, **options) -> Iterator[str]:
        """Yields the completion of one prompt piece by piece. Dropping the iterator cancels it."""
        return self._llm.stream(prompt, _options(**options))

    def chat(self, messages: Sequence[Message], *, stream: bool = False, **options):
        """Answers a conversation of ``{"role": ..., "content": ...}`` messages.

        Returns a ``Completion``, or an iterator of text if ``stream`` is true.
        """
        prompt, end_of_turn = self._llm.chat_prompt(
            [(message["role"], message["content"]) for message in messages]
        )
        options["stop_tokens"] = [*options.get("stop_tokens", ()), end_of_turn]
        if stream:
            return self.stream(prompt, **options)
        return self.generate([prompt], **options)[0]
