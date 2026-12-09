"""Bounded, validated disk cache of encoder windows; never stores source rows.

Each tokenizer/policy combination has its own SQLite database. Record keys cover
text and supervision, while compressed JSON checksums detect damaged entries.
The single connection is serialized so a bounded CPU prefetch worker can use it.
"""
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import sqlite3
import threading
import zlib

from . import model as encoder_detector


CACHE_VERSION = 1
_RECORD_FIELDS = ("id", "record_id", "question", "answer", "answer_label", "label",
                  "char_spans", "token_char_labels", "annotations_complete")


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _hash(value):
    return hashlib.sha256(value).hexdigest()


def tokenizer_fingerprint(tokenizer, *, max_length, stride, max_question_tokens):
    """Include actual tokenizer behavior, not just its potentially reused path."""
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError("WindowCache requires a fast tokenizer")
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None or not hasattr(backend, "to_str"):
        raise ValueError("WindowCache requires a serializable fast tokenizer backend")
    backend_config = json.loads(backend.to_str())
    # Fast tokenization mutates these temporary backend settings on every call.
    # encode_record supplies its own padding/truncation settings explicitly.
    backend_config.pop("padding", None)
    backend_config.pop("truncation", None)
    policy_file = Path(encoder_detector.__file__)
    policy_hash = _hash(policy_file.read_bytes())
    special = getattr(tokenizer, "special_tokens_map", {})
    special = {key: [str(item) for item in value] if isinstance(value, (list, tuple)) else str(value)
               for key, value in special.items()}
    descriptor = {
        "version": CACHE_VERSION, "policy_sha256": policy_hash,
        "tokenizer_backend": backend_config, "tokenizer_class": type(tokenizer).__name__,
        "special_tokens": special, "all_special_ids": list(getattr(tokenizer, "all_special_ids", [])),
        "padding_side": getattr(tokenizer, "padding_side", None),
        "truncation_side": getattr(tokenizer, "truncation_side", None),
        "model_max_length": getattr(tokenizer, "model_max_length", None),
        "max_length": max_length, "stride": stride, "max_question_tokens": max_question_tokens,
    }
    return _hash(_json(descriptor).encode("utf-8"))


class WindowCache:
    def __init__(self, directory, tokenizer, *, max_length=1024, stride=96,
                 max_question_tokens=None, commit_every=64, memory_entries=0,
                 max_record_bytes=128 * 1024 * 1024):
        for name, value, minimum in (("commit_every", commit_every, 1), ("memory_entries", memory_entries, 0),
                                     ("max_record_bytes", max_record_bytes, 1)):
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if type(max_length) is not int or max_length < 8 or type(stride) is not int or stride < 0:
            raise ValueError("Invalid encoder window settings")
        if max_question_tokens is not None and (type(max_question_tokens) is not int or max_question_tokens < 1):
            raise ValueError("max_question_tokens must be a positive integer or None")
        self.fingerprint = tokenizer_fingerprint(tokenizer, max_length=max_length, stride=stride,
                                                 max_question_tokens=max_question_tokens)
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.database_path = self.directory / f"windows-{self.fingerprint}.sqlite3"
        self.tokenizer = tokenizer
        self.settings = dict(max_length=max_length, stride=stride, max_question_tokens=max_question_tokens)
        self.commit_every, self.memory_entries, self.max_record_bytes = commit_every, memory_entries, max_record_bytes
        self._lock = threading.RLock()
        self._closed = False
        self._pending = 0
        self._memory = OrderedDict()
        self._stats = dict(hits=0, misses=0, writes=0, corruptions=0, memory_hits=0, oversized=0)
        self._connection = sqlite3.connect(self.database_path, timeout=30, check_same_thread=False)
        try:
            self._connection.execute("PRAGMA journal_mode=WAL")
            self._connection.execute("PRAGMA synchronous=NORMAL")
            self._connection.execute("PRAGMA cache_size=-2048")
            self._connection.execute("PRAGMA mmap_size=0")
            self._connection.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            self._connection.execute("CREATE TABLE IF NOT EXISTS windows (record_key TEXT PRIMARY KEY, checksum TEXT NOT NULL, payload BLOB NOT NULL)")
            expected = {"version": str(CACHE_VERSION), "fingerprint": self.fingerprint}
            existing = dict(self._connection.execute("SELECT key,value FROM metadata"))
            if existing and existing != expected:
                raise ValueError("Window cache metadata does not match its tokenizer/policy namespace")
            self._connection.executemany("INSERT OR IGNORE INTO metadata(key,value) VALUES (?,?)", expected.items())
            self._connection.commit()
        except BaseException:
            self._connection.close()
            self._closed = True
            raise

    @property
    def stats(self):
        with self._lock:
            return dict(self._stats)

    def _ensure_open(self):
        if self._closed:
            raise RuntimeError("WindowCache is closed")

    def record_key(self, record):
        # Missing keys are distinct from explicit nulls, matching schema behavior.
        return _hash(_json({name: record[name] for name in _RECORD_FIELDS if name in record}).encode("utf-8"))

    def _decode(self, key, payload, checksum):
        if _hash(payload) != checksum:
            raise ValueError("Cached window checksum mismatch")
        decompressor = zlib.decompressobj()
        unpacked = decompressor.decompress(payload, self.max_record_bytes + 1)
        if len(unpacked) > self.max_record_bytes or not decompressor.eof or decompressor.unused_data:
            raise ValueError("Cached window payload is truncated or too large")
        envelope = json.loads(unpacked)
        if (not isinstance(envelope, dict) or envelope.get("version") != CACHE_VERSION
                or envelope.get("record_key") != key):
            raise ValueError("Cached window version or record key mismatch")
        windows = envelope.get("windows")
        if not isinstance(windows, list) or not windows:
            raise ValueError("Cached window list is missing")
        for window in windows:
            if not isinstance(window, dict):
                raise ValueError("Invalid cached window")
            length = len(window["input_ids"])
            if not 0 < length <= self.settings["max_length"]:
                raise ValueError("Invalid cached window length")
            for name in ("attention_mask", "answer_mask", "offsets", "token_labels", "token_keys", "token_weights"):
                if len(window[name]) != length:
                    raise ValueError("Cached window arrays differ in length")
            if "token_type_ids" in window and len(window["token_type_ids"]) != length:
                raise ValueError("Cached token type IDs differ in length")
            window["offsets"] = [tuple(offset) for offset in window["offsets"]]
            window["token_keys"] = [None if item is None else tuple(item) for item in window["token_keys"]]
        return windows

    def _remember(self, key, payload, checksum):
        if not self.memory_entries:
            return
        self._memory[key] = (payload, checksum)
        self._memory.move_to_end(key)
        while len(self._memory) > self.memory_entries:
            self._memory.popitem(last=False)

    def get(self, record):
        with self._lock:
            self._ensure_open()
            key = self.record_key(record)
            saved = self._memory.get(key)
            memory_hit = saved is not None
            if saved is None:
                saved_row = self._connection.execute("SELECT payload,checksum FROM windows WHERE record_key=?", (key,)).fetchone()
                saved = saved_row if saved_row is not None else None
            if saved is not None:
                payload, checksum = saved
                try:
                    result = self._decode(key, payload, checksum)
                except (ValueError, TypeError, KeyError, IndexError, zlib.error, UnicodeDecodeError):
                    self._stats["corruptions"] += 1
                    self._memory.pop(key, None)
                    self._connection.execute("DELETE FROM windows WHERE record_key=?", (key,))
                else:
                    self._stats["hits"] += 1
                    if memory_hit:
                        self._stats["memory_hits"] += 1
                        self._memory.move_to_end(key)
                    else:
                        self._remember(key, payload, checksum)
                    return result
            self._stats["misses"] += 1
            windows = encoder_detector.encode_record(self.tokenizer, record, **self.settings)
            envelope = dict(version=CACHE_VERSION, record_key=key, windows=windows)
            raw = _json(envelope).encode("utf-8")
            if len(raw) > self.max_record_bytes:
                self._stats["oversized"] += 1
                return windows
            payload = zlib.compress(raw, level=1)
            checksum = _hash(payload)
            self._connection.execute("INSERT OR REPLACE INTO windows(record_key,checksum,payload) VALUES (?,?,?)",
                                     (key, checksum, sqlite3.Binary(payload)))
            self._remember(key, payload, checksum)
            self._stats["writes"] += 1
            self._pending += 1
            if self._pending >= self.commit_every:
                self.flush()
            return windows

    def flush(self):
        with self._lock:
            self._ensure_open()
            self._connection.commit()
            self._pending = 0

    def close(self):
        with self._lock:
            if self._closed:
                return
            try:
                self.flush()
            finally:
                self._connection.close()
                self._memory.clear()
                self._closed = True

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
