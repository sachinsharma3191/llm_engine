"""SSE framing for the gateway relay: terminal detection, split chunks and bounded memory."""

import pytest

from custom_lllm_infereence_engine.gateway.sse import SseObserver


def _feed_bytes(observer: SseObserver, payload: bytes) -> None:
    for index in range(len(payload)):
        observer.feed(payload[index : index + 1])


def test_generated_text_containing_the_sentinel_is_not_a_terminal_event():
    observer = SseObserver()
    observer.feed(b'data: {"choices":[{"text":"[DONE]"}]}\n\n')
    assert observer.done is False


def test_a_terminal_event_split_across_every_byte_is_still_detected():
    observer = SseObserver()
    _feed_bytes(observer, b'data: {"choices":[{"text":"hi"}]}\n\ndata: [DONE]\n\n')
    assert observer.done is True
    assert observer.error_seen is False


def test_an_error_event_before_done_is_reported_as_an_error():
    observer = SseObserver()
    observer.feed(b'event: error\ndata: {"type":"timeout"}\n\ndata: [DONE]\n\n')
    assert observer.done is True
    assert observer.error_seen is True


def test_crlf_separators_are_recognised():
    observer = SseObserver()
    observer.feed(b"data: [DONE]\r\n\r\n")
    assert observer.done is True


def test_a_stream_without_done_is_not_complete():
    observer = SseObserver()
    observer.feed(b'data: {"choices":[{"text":"a"}]}\n\n')
    assert observer.done is False


def test_an_oversized_event_is_discarded_with_bounded_memory_and_parsing_resumes():
    observer = SseObserver(max_event_bytes=1024)
    for _ in range(200):
        observer.feed(b"x" * 512)
        assert len(observer._buffer) <= 1024
    observer.feed(b"\n\ndata: [DONE]\n\n")
    assert observer.done is True


def test_the_limit_must_allow_a_terminal_event():
    with pytest.raises(ValueError):
        SseObserver(max_event_bytes=4)


def test_a_blank_line_split_across_chunks_after_an_oversized_event_is_recognised():
    observer = SseObserver(max_event_bytes=1024)
    observer.feed(b"x" * 2000)
    observer.feed(b"tail\n")
    observer.feed(b"\ndata: [DONE]\n\n")
    assert observer.done is True
