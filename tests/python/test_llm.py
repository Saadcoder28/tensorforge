import signal
import threading
import time
from pathlib import Path

import pytest

import tensorforge

FIXTURE = Path(__file__).parent.parent / "fixtures" / "tiny_llama"


@pytest.fixture(scope="module")
def llm():
    return tensorforge.LLM(FIXTURE, threads=2, cache_tokens=1024)


def test_encodes_and_decodes(llm):
    text = "Hello, wörld! <|im_end|>"
    assert llm.decode(llm.encode(text)) == text


def test_batch_equals_single_prompts(llm):
    prompts = [f"Prompt number {i}" for i in range(40)]  # More than fit in a batch.
    options = {"max_tokens": 10, "ignore_eos": True}
    batch = llm.generate(prompts, **options)
    assert [c.tokens for c in batch] == [llm.generate([p], **options)[0].tokens for p in prompts]
    assert all(len(c.tokens) == 10 and c.finish_reason == "length" for c in batch)
    assert batch[0].text == llm.decode(batch[0].tokens)
    assert batch[0].prompt_tokens == len(llm.encode(prompts[0]))
    assert batch[0].time_to_first_token > 0


def test_text_and_tokens_are_the_same_prompt(llm):
    by_text, by_tokens = llm.generate(["Hello", llm.encode("Hello")], max_tokens=5)
    assert by_text.tokens == by_tokens.tokens


def test_stream_adds_up_to_the_completion(llm):
    unfinished = 0
    for max_tokens in range(1, 31):
        options = {"max_tokens": max_tokens, "ignore_eos": True}
        text = "".join(llm.stream("Hello world", **options))
        expected = llm.generate(["Hello world"], **options)[0].text
        # Bytes that are not text become U+FFFD, but how many depends on where the pieces end.
        assert text.replace("\ufffd", "") == expected.replace("\ufffd", "")
        assert text[-1:] == expected[-1:]
        unfinished += text.endswith("\ufffd")
    assert unfinished > 0  # The random model does end in the middle of characters.
    assert len(list(llm.stream("Hello world", max_tokens=30, ignore_eos=True))) > 1


def test_threads_share_the_engine(llm):
    options = {"max_tokens": 20, "ignore_eos": True}
    prompts = [f"Thread {i}" for i in range(6)]
    results = {}

    def run(prompt):
        results[prompt] = "".join(llm.stream(prompt, **options))

    threads = [threading.Thread(target=run, args=(p,)) for p in prompts]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results == {p: "".join(llm.stream(p, **options)) for p in prompts}


def test_dropped_streams_are_cancelled():
    # The cache holds one request at a time, so without cancelling, the last one waits for all.
    llm = tensorforge.LLM(FIXTURE, threads=1, cache_tokens=128)
    options = {"max_tokens": 100, "ignore_eos": True}
    start = time.perf_counter()
    assert len(llm.generate(["Hello"], **options)[0].tokens) == 100
    one_request = time.perf_counter() - start

    first = llm.stream("Hello", **options)
    assert next(first)
    streams = [first] + [llm.stream(f"Dropped {i}", **options) for i in range(100)]
    del first, streams
    start = time.perf_counter()
    assert len(llm.generate(["x"], **options)[0].tokens) == 100
    assert time.perf_counter() - start < 20 * one_request


def test_stream_outlives_the_model_object():
    stream = tensorforge.LLM(FIXTURE, threads=1).stream("Hello", max_tokens=5, ignore_eos=True)
    assert "".join(stream)


def test_signals_interrupt_long_work(llm):
    class Interrupted(Exception):
        pass

    def interrupt(*_):
        raise Interrupted

    options = {"max_tokens": 100, "temperature": 1.0, "ignore_eos": True}
    start = time.perf_counter()
    llm.generate(["Hello"] * 200, **options)
    small_batch = time.perf_counter() - start
    previous = signal.signal(signal.SIGALRM, interrupt)
    try:
        signal.setitimer(signal.ITIMER_REAL, small_batch / 4)
        start = time.perf_counter()
        with pytest.raises(Interrupted):
            llm.generate(["Hello"] * 4000, **options)  # Twenty times as much work.
        assert time.perf_counter() - start < 5 * small_batch
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    assert len(llm.generate(["x"], max_tokens=5, ignore_eos=True)[0].tokens) == 5


def test_chat(llm):
    messages = [{"role": "user", "content": "Hi"}]
    answer = llm.chat(messages, max_tokens=5)
    assert answer.prompt_tokens > len(llm.encode("Hi"))
    assert isinstance("".join(llm.chat(messages, stream=True, max_tokens=5)), str)


def test_sampling_is_reproducible(llm):
    options = {"max_tokens": 20, "temperature": 1.0, "ignore_eos": True}
    first, again = (llm.generate(["Hello"], seed=1, **options)[0].tokens for _ in range(2))
    other = llm.generate(["Hello"], seed=2, **options)[0].tokens
    assert first == again != other


def test_errors(llm):
    assert issubclass(tensorforge.Error, ValueError)
    with pytest.raises(tensorforge.Error, match="prompt is empty"):
        llm.generate([""])
    with pytest.raises(tensorforge.Error, match="top_p"):
        llm.stream("a", top_p=0)
    with pytest.raises(tensorforge.Error, match="out of range"):
        llm.decode([10_000])
    with pytest.raises(tensorforge.Error, match="unknown role"):
        llm.chat([{"role": "root", "content": "a"}])
    with pytest.raises(TypeError):
        llm.generate("not a list")
    with pytest.raises(TypeError):
        llm.generate(["a"], unknown=1)
    with pytest.raises(tensorforge.Error):
        tensorforge.LLM("/nonexistent")
    # A refused prompt does not disturb the ones around it.
    with pytest.raises(tensorforge.Error):
        llm.generate(["good", ""], max_tokens=5)
    assert len(llm.generate(["good"], max_tokens=5, ignore_eos=True)[0].tokens) == 5


def test_quantized_weights():
    prompt = [5, 6, 7]
    for weights in ("int8", "int4"):
        llm = tensorforge.LLM(FIXTURE, threads=1, cache_tokens=256, weights=weights)
        assert len(llm.generate([prompt], max_tokens=4, ignore_eos=True)[0].tokens) == 4
    with pytest.raises(tensorforge.Error, match="weight format"):
        tensorforge.LLM(FIXTURE, weights="int2")
