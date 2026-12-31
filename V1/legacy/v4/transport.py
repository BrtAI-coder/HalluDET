"""Bounded HTTP JSONL reading with recovery at committed record boundaries.

Only transport changes live here: source data, conversion, ordering and split
logic remain in data.py so existing trained checkpoints keep their identity.
"""
import email.utils
import http.client
import json
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request

from .data import StreamStats


TRANSPORT_VERSION = "http-jsonl-resume-v2"
_NETWORK_ERRORS = (OSError, TimeoutError, ConnectionError, urllib.error.URLError,
                   http.client.HTTPException, socket.timeout)
_CONTENT_RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+|\*)", re.IGNORECASE)
_UNSATISFIED_RANGE = re.compile(r"bytes \*/(\d+)", re.IGNORECASE)


def _retry_delay(error, attempt):
    delay = min(30., float(2 ** min(attempt - 1, 5)))
    headers = getattr(error, "headers", None)
    value = headers.get("Retry-After") if headers is not None else None
    if value:
        try:
            requested = float(value)
        except (TypeError, ValueError):
            try:
                requested = email.utils.parsedate_to_datetime(value).timestamp() - time.time()
            except (TypeError, ValueError, OverflowError):
                requested = 0.
        delay = max(delay, min(30., max(0., requested)))
    return delay


def _response_bounds(response, offset, total):
    """Check range semantics before consuming any possibly repeated bytes."""
    status = getattr(response, "status", 200)
    content_range = response.headers.get("Content-Range", "")
    encoding = response.headers.get("Content-Encoding", "identity").lower()
    if encoding not in ("", "identity"):
        raise RuntimeError("HTTP JSONL byte-offset recovery requires identity Content-Encoding")
    length_header = response.headers.get("Content-Length")
    length = int(length_header) if length_header is not None else None
    if length is not None and length < 0:
        raise ValueError("HTTP JSONL Content-Length cannot be negative")
    if offset and status != 206:
        raise RuntimeError("HTTP source did not honor a resume Range; refusing duplicate rows")
    if status == 206:
        match = _CONTENT_RANGE.fullmatch(content_range.strip())
        if match is None:
            raise RuntimeError("HTTP JSONL resume response has no valid Content-Range")
        start, end = int(match[1]), int(match[2])
        if start != offset or end < start:
            raise RuntimeError("HTTP source did not honor the requested byte offset")
        advertised_total = None if match[3] == "*" else int(match[3])
        if advertised_total is not None and end >= advertised_total:
            raise RuntimeError("HTTP JSONL Content-Range exceeds the advertised file size")
        if length is not None and length != end - start + 1:
            raise RuntimeError("HTTP JSONL Content-Length disagrees with Content-Range")
        if total is not None and advertised_total is not None and total != advertised_total:
            raise RuntimeError("Pinned HTTP JSONL source size changed while reconnecting")
        return end + 1, advertised_total if advertised_total is not None else total
    if status != 200:
        raise RuntimeError(f"Unexpected HTTP JSONL response status: {status}")
    if total is not None and length is not None and length != total:
        raise RuntimeError("Pinned HTTP JSONL source size changed while reconnecting")
    return (None if length is None else length), (length if length is not None else total)


def iter_http_jsonl(url, *, stats=None, max_retries=8, timeout=60,
                    max_line_bytes=32 * 1024 * 1024):
    """Yield each complete JSON object once, retrying a lost connection safely.

    Retry limits count consecutive failures without a committed line. A later
    successful row restores the budget, so several unrelated interruptions in
    a many-hour stream do not permanently exhaust a lifetime retry counter.
    No remote corpus is written to disk; RAM is bounded by one JSONL record.
    """
    if type(max_retries) is not int or max_retries < 0:
        raise ValueError("max_retries must be a nonnegative integer")
    if type(max_line_bytes) is not int or max_line_bytes < 1:
        raise ValueError("max_line_bytes must be a positive integer")
    stats = stats if stats is not None else StreamStats()
    committed, attempts, total = 0, 0, None
    label = urllib.parse.urlsplit(url).path.rsplit("/", 1)[-1] or "JSONL"
    while True:
        response = None
        try:
            headers = {"Accept-Encoding": "identity", "User-Agent": "halludet-v4/transport-v2"}
            if committed:
                headers["Range"] = f"bytes={committed}-"
            response = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout)
            response_end, total = _response_bounds(response, committed, total)
            received = committed
            while True:
                line = bytearray()
                eof = False
                while not line.endswith(b"\n"):
                    chunk = response.readline(max_line_bytes - len(line) + 1)
                    if not chunk:
                        eof = True
                        break
                    line.extend(chunk)
                    received += len(chunk)
                    if len(line) > max_line_bytes:
                        raise ValueError("JSONL row exceeds configured bounded line size")
                if eof and response_end is not None and received < response_end:
                    raise ConnectionError("HTTP JSONL row was interrupted before Content-Length")
                if eof and total is not None and received < total and line:
                    raise ConnectionError("HTTP JSONL row was interrupted before source EOF")
                if not line:
                    if total is not None and committed < total:
                        # A server may return a bounded 206 slice. At a record
                        # boundary it is safe to request the next byte range.
                        break
                    return
                try:
                    row = json.loads(line.decode("utf-8")) if line.strip() else None
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    if not line.endswith(b"\n") and response_end is None:
                        # With unknown response length, an invalid EOF fragment
                        # may be a truncated record, not malformed source data.
                        raise ConnectionError("HTTP JSONL final record was interrupted") from exc
                    raise
                if row is not None and not isinstance(row, dict):
                    raise ValueError("JSONL record is not an object")
                committed += len(line)
                attempts = 0
                if row is not None:
                    yield row
                if eof:
                    return
        except _NETWORK_ERRORS as exc:
            if isinstance(exc, urllib.error.HTTPError):
                response = exc
                if exc.code == 416:
                    match = _UNSATISFIED_RANGE.fullmatch(exc.headers.get("Content-Range", "").strip())
                    if match is not None and int(match[1]) == committed and (total is None or total == committed):
                        return
                    raise RuntimeError("HTTP 416 does not confirm the committed JSONL EOF") from exc
                if exc.code not in (408, 425, 429) and not 500 <= exc.code <= 599:
                    raise
            if attempts >= max_retries:
                raise
            attempts += 1
            stats.retries += 1
            delay = _retry_delay(exc, attempts)
            if response is not None:
                response.close()
                response = None
            print(f"[BAĞLANTI] {label}: byte={committed} | yeniden deneme={attempts}/{max_retries} "
                  f"| {delay:.1f} sn sonra devam edilecek.", flush=True)
            time.sleep(delay)
        finally:
            if response is not None:
                response.close()
