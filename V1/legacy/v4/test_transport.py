"""Interrupted long streams keep their record order and per-offset retry budget."""
import io
import json
from types import SimpleNamespace
import urllib.error

import pytest

from halludet import transport


class Response(io.BytesIO):
    def __init__(self, payload, *, status=200, headers=None, fail_after=None):
        super().__init__(payload)
        self.status = status
        self.headers = headers if headers is not None else {"Content-Length": str(len(payload))}
        self.fail_after = fail_after
        self.reads = 0

    def readline(self, size=-1):
        if self.fail_after is not None and self.reads >= self.fail_after:
            raise ConnectionError("simulated network interruption")
        self.reads += 1
        return super().readline(size)


def install(monkeypatch, factory):
    replies, delays = [], []

    def open_url(request, timeout):
        reply = factory(request, len(replies))
        replies.append(reply)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(transport.urllib.request, "urlopen", open_url)
    monkeypatch.setattr(transport.time, "sleep", delays.append)
    return replies, delays


def resumed(payload, offset, *, body=None, headers=None):
    values = {"Content-Length": str(len(payload) - offset),
              "Content-Range": f"bytes {offset}-{len(payload)-1}/{len(payload)}"}
    if headers:
        values.update(headers)
    return Response(payload[offset:] if body is None else body, status=206, headers=values)


def test_separate_interruptions_reset_budget_and_never_duplicate_rows(monkeypatch):
    lines = [json.dumps({"id": n}).encode() + b"\n" for n in range(7)]
    payload = b"".join(lines)
    offsets = [sum(map(len, lines[:n])) for n in range(len(lines))]

    def factory(request, index):
        offset = offsets[index]
        assert request.get_header("Range") == (f"bytes={offset}-" if offset else None)
        reply = Response(payload[offset:], fail_after=1) if index == 0 else resumed(payload, offset)
        if index < len(lines) - 1:
            reply.fail_after = 1
        return reply

    replies, delays = install(monkeypatch, factory)
    stats = SimpleNamespace(retries=0)
    assert list(transport.iter_http_jsonl("https://source/long.jsonl", stats=stats, max_retries=1)) == [{"id": n} for n in range(7)]
    assert stats.retries == 6 and delays == [1.] * 6
    assert all(reply.closed for reply in replies)


def test_repeated_failure_at_same_offset_exhausts_only_consecutive_budget(monkeypatch):
    replies, delays = install(monkeypatch, lambda request, index: Response(b'{"id":', headers={"Content-Length": "100"}))
    stats = SimpleNamespace(retries=0)
    with pytest.raises(ConnectionError, match="interrupted"):
        list(transport.iter_http_jsonl("https://source/long.jsonl", stats=stats, max_retries=2))
    assert len(replies) == 3 and stats.retries == 2 and delays == [1., 2.]
    assert all(reply.closed for reply in replies)


@pytest.mark.parametrize("length_header", [True, False])
def test_partial_utf8_row_recovers_from_committed_newline(monkeypatch, length_header):
    first = b'{"id":1}\n'
    second = '{"answer":"İstanbul"}\n'.encode()
    payload = first + second
    cut = first + second[:second.index("İ".encode()) + 1]

    def factory(request, index):
        if index == 0:
            return Response(cut, headers={"Content-Length": str(len(payload))} if length_header else {})
        assert request.get_header("Range") == f"bytes={len(first)}-"
        return resumed(payload, len(first))

    replies, _ = install(monkeypatch, factory)
    assert list(transport.iter_http_jsonl("https://source/utf8.jsonl")) == [{"id": 1}, {"answer": "İstanbul"}]
    assert all(reply.closed for reply in replies)


def test_complete_malformed_json_is_fatal_without_retries(monkeypatch):
    replies, delays = install(monkeypatch, lambda request, index: Response(b'{broken}\n'))
    with pytest.raises(json.JSONDecodeError):
        list(transport.iter_http_jsonl("https://source/bad.jsonl"))
    assert len(replies) == 1 and not delays and replies[0].closed


@pytest.mark.parametrize("headers", [{}, {"Content-Length": "8"}])
def test_valid_final_json_without_newline_is_accepted(monkeypatch, headers):
    replies, _ = install(monkeypatch, lambda request, index: Response(b'{"id":1}', headers=headers))
    assert list(transport.iter_http_jsonl("https://source/final.jsonl")) == [{"id": 1}]
    assert replies[0].closed


def test_ignored_resume_range_is_fatal_instead_of_repeating_examples(monkeypatch):
    payload = b'{"id":1}\n{"id":2}\n'
    replies, _ = install(monkeypatch, lambda request, index: Response(payload, fail_after=1 if index == 0 else None))
    reader = transport.iter_http_jsonl("https://source/ignored.jsonl")
    assert next(reader) == {"id": 1}
    with pytest.raises(RuntimeError, match="honor"):
        next(reader)
    assert all(reply.closed for reply in replies)


def test_wrong_resume_offset_is_fatal(monkeypatch):
    payload = b'{"id":1}\n{"id":2}\n'
    replies, _ = install(monkeypatch, lambda request, index: Response(payload, fail_after=1) if index == 0 else resumed(payload, 0))
    with pytest.raises(RuntimeError, match="byte offset"):
        list(transport.iter_http_jsonl("https://source/wrong.jsonl"))
    assert all(reply.closed for reply in replies)


def test_transient_http_status_retries_but_permanent_status_does_not(monkeypatch):
    unavailable = urllib.error.HTTPError("https://source/file", 503, "Unavailable", {"Retry-After": "999"}, io.BytesIO())
    replies, delays = install(monkeypatch, lambda request, index: unavailable if index == 0 else Response(b'{"id":1}\n'))
    assert list(transport.iter_http_jsonl("https://source/file")) == [{"id": 1}]
    assert delays == [30.] and all(reply.closed for reply in replies)
    missing = urllib.error.HTTPError("https://source/file", 404, "Missing", {}, io.BytesIO())
    replies, delays = install(monkeypatch, lambda request, index: missing)
    with pytest.raises(urllib.error.HTTPError):
        list(transport.iter_http_jsonl("https://source/file"))
    assert len(replies) == 1 and not delays and replies[0].closed


@pytest.mark.parametrize("total,accepted", [(9, True), (99, False)])
def test_416_only_confirms_exact_committed_eof(monkeypatch, total, accepted):
    first = b'{"id":1}\n'

    def factory(request, index):
        if index == 0:
            return Response(first, headers={}, fail_after=1)
        return urllib.error.HTTPError(request.full_url, 416, "Range", {"Content-Range": f"bytes */{total}"}, io.BytesIO())

    replies, _ = install(monkeypatch, factory)
    if accepted:
        assert list(transport.iter_http_jsonl("https://source/eof")) == [{"id": 1}]
    else:
        with pytest.raises(RuntimeError, match="416"):
            list(transport.iter_http_jsonl("https://source/eof"))
    assert all(reply.closed for reply in replies)


def test_generator_close_closes_http_response(monkeypatch):
    replies, _ = install(monkeypatch, lambda request, index: Response(b'{"id":1}\n{"id":2}\n'))
    reader = transport.iter_http_jsonl("https://source/close")
    assert next(reader) == {"id": 1}
    reader.close()
    assert replies[0].closed


def test_memory_bound_rejects_oversized_line_without_retry(monkeypatch):
    replies, delays = install(monkeypatch, lambda request, index: Response(b'{"payload":"01234567890123456789"}\n'))
    with pytest.raises(ValueError, match="bounded line size"):
        list(transport.iter_http_jsonl("https://source/large", max_line_bytes=16))
    assert len(replies) == 1 and not delays and replies[0].closed
