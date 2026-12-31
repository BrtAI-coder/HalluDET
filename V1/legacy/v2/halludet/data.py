"""Lazy, bounded streaming of pinned public hallucination datasets.

No corpus files are downloaded or converted in advance. Parquet readers fetch
remote row groups on demand; JSONL readers consume a bounded HTTP buffer. Model
and tokenizer assets are the only ordinary Hugging Face cache downloads.

Selection protocol: deterministic weighted source mix -> source-group hash
split -> first N accepted rows -> bounded per-epoch shuffle. This is a new,
approximately 90/10 protocol, not the offline v1 exact partition. It keeps each
source group together, but is not global cross-dataset question deduplication.
"""
from collections import Counter
from dataclasses import dataclass, field
import hashlib
import http.client
from itertools import islice, zip_longest
import json
import math
from pathlib import Path
import random
import socket
import time
import urllib.error
import urllib.request

from .adapters import (QWEN_REPO, QWEN_REVISION, psiloqa_record,
                       ragtruth_tr_record, tokenhd_record)


PROTOCOL_VERSION = "v2-source-hash-stream-1"
PSILO_LANGUAGE_WEIGHTS = {"ar": 2072, "ca": 6240, "cs": 4984, "de": 1378, "en": 18103,
                         "es": 2364, "eu": 2121, "fa": 3272, "fi": 7073, "fr": 2026,
                         "hi": 6864, "it": 2181, "sv": 5609, "zh": 5757}
SOURCE_MANIFEST = {
    "PsiloQA": {"repo": "s-nlp/PsiloQA", "revision": "375c3321b8331a689d664f77eb2753c6cdb17159",
                "license": "CC-BY-4.0", "raw_rows": 70044,
                "files": [f"data/{split}-00000-of-00001.parquet" for split in ("train", "validation", "test")],
                "language_weights": PSILO_LANGUAGE_WEIGHTS},
    "TokenHD-math": {"repo": "mr233/TokenHD-training-data", "revision": "b00428d5d779f2ae7b9b857eeecae48b458304ec",
                     "license": "MIT", "raw_rows": 82191, "files": ["tokenhd_math_train.jsonl"]},
    "TokenHD-code": {"repo": "mr233/TokenHD-training-data", "revision": "b00428d5d779f2ae7b9b857eeecae48b458304ec",
                     "license": "MIT", "raw_rows": 41880, "files": ["tokenhd_code_train.jsonl"]},
    "RAGTruth-TR": {"repo": "newmindai/RAGTruth-TR", "revision": "930930e51bfb83abaee2a7bbc930ee9ee553c68a",
                    "license": "MIT", "raw_rows": 17790, "files": ["data/train-00000-of-00001.parquet"],
                    "alignment_url": "https://raw.githubusercontent.com/ParticleMedia/RAGTruth/c103204b9ce28d6bbad859304bf30de72b8ed8fe/dataset/response.jsonl"},
}
DEFAULT_WEIGHTS = {key: value["raw_rows"] for key, value in SOURCE_MANIFEST.items()}
_TRANSPORT_ERRORS = (OSError, TimeoutError, ConnectionError, urllib.error.URLError,
                     http.client.HTTPException, socket.timeout)


@dataclass
class StreamStats:
    """Small counters only; rejected raw records are never retained in memory."""
    on_reject: object = None
    seen: Counter = field(default_factory=Counter)
    accepted: Counter = field(default_factory=Counter)
    rejected: Counter = field(default_factory=Counter)
    selected: Counter = field(default_factory=Counter)
    emitted: Counter = field(default_factory=Counter)
    reasons: Counter = field(default_factory=Counter)
    retries: int = 0

    def reject(self, source, record_id, error):
        self.rejected[source] += 1
        self.reasons[f"{source}: {error}"] += 1
        if self.on_reject is not None:
            self.on_reject({"dataset": source, "id": record_id, "reason": str(error)})

    def snapshot(self):
        return {name: dict(getattr(self, name)) for name in
                ("seen", "accepted", "rejected", "selected", "emitted", "reasons")} | {"retries": self.retries}


def _url(source, filename):
    spec = SOURCE_MANIFEST[source]
    return f"https://huggingface.co/datasets/{spec['repo']}/resolve/{spec['revision']}/{filename}"


def _retry_iterable(factory, stats, max_retries=3):
    """Reopen a failed pinned Parquet stream and replay to its last row cursor."""
    delivered, attempts = 0, 0
    while True:
        iterator = None
        try:
            iterator = iter(factory())
            for _ in range(delivered):
                try:
                    next(iterator)
                except StopIteration as exc:
                    raise RuntimeError("Pinned stream ended before its retry cursor") from exc
            for row in iterator:
                delivered += 1
                yield row
            return
        except _TRANSPORT_ERRORS:
            if attempts >= max_retries:
                raise
            attempts += 1
            stats.retries += 1
            time.sleep(min(2., .25 * 2**(attempts - 1)))
        finally:
            close = getattr(iterator, "close", None)
            if close is not None:
                close()


def _parquet_rows(url, stats, filters=None):
    def factory():
        from datasets import DownloadConfig, load_dataset
        return load_dataset("parquet", data_files={"train": [url]}, split="train", streaming=True,
                            filters=filters, download_config=DownloadConfig(max_retries=3))
    yield from _retry_iterable(factory, stats)


def iter_http_jsonl(url, *, stats=None, max_retries=3, timeout=60,
                    max_line_bytes=32 * 1024 * 1024):
    """Read progressive JSONL, resuming network interruptions at a complete line.

    No remote corpus is written to disk. A resumed request must honor Range;
    retry exhaustion or malformed JSON is fatal rather than silently dropped.
    """
    stats = stats if stats is not None else StreamStats()
    offset, attempts = 0, 0
    while True:
        response = None
        try:
            headers = {"Accept-Encoding": "identity", "User-Agent": "halludet-v2/1"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            response = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout)
            status = getattr(response, "status", 200)
            content_range = response.headers.get("Content-Range", "")
            if offset and (status != 206 or not content_range.startswith(f"bytes {offset}-")):
                raise RuntimeError("HTTP source did not honor a resume Range; refusing duplicate rows")
            length = response.headers.get("Content-Length")
            expected_end = offset + int(length) if length is not None else None
            while True:
                line = response.readline(max_line_bytes + 1)
                if not line:
                    if expected_end is not None and offset < expected_end:
                        raise ConnectionError("HTTP JSONL response ended before Content-Length")
                    return
                if len(line) > max_line_bytes:
                    raise ValueError("JSONL row exceeds configured bounded line size")
                if not line.endswith(b"\n") and expected_end is not None and offset + len(line) < expected_end:
                    raise ConnectionError("HTTP JSONL row was interrupted")
                row = json.loads(line.decode("utf-8")) if line.strip() else None
                offset += len(line)
                if row is not None:
                    if not isinstance(row, dict):
                        raise ValueError("JSONL record is not an object")
                    yield row
        except _TRANSPORT_ERRORS:
            if attempts >= max_retries:
                raise
            attempts += 1
            stats.retries += 1
            time.sleep(min(2., .25 * 2**(attempts - 1)))
        finally:
            if response is not None:
                response.close()


def _converted(source, pairs, adapter, stats):
    for raw, extra in pairs:
        stats.seen[source] += 1
        try:
            row = adapter(raw, extra)
            if not isinstance(row.get("question"), str) or not row["question"].strip():
                raise ValueError("Empty question/source prompt")
            if not isinstance(row.get("answer"), str) or not row["answer"].strip():
                raise ValueError("Empty answer")
        except (ValueError, TypeError, KeyError) as exc:
            stats.reject(source, raw.get("id", extra), exc)
            continue
        stats.accepted[source] += 1
        yield row


def _psiloqa(stats, seed=2026):
    def pairs(language):
        for split, filename in zip(("train", "validation", "test"), SOURCE_MANIFEST["PsiloQA"]["files"]):
            # The pinned Parquet is language-sorted. Predicate pushdown skips
            # unrelated row groups instead of downloading the English prefix
            # before lower-resource languages can enter the first-N subset.
            for raw in _parquet_rows(_url("PsiloQA", filename), stats, filters=[("lang", "=", language)]):
                if raw["lang"] != language:
                    raise RuntimeError("Parquet language filter was not applied")
                yield raw, split
    factories = {language: (lambda language=language: _converted("PsiloQA", pairs(language), psiloqa_record, stats))
                 for language in PSILO_LANGUAGE_WEIGHTS}
    yield from _mixed(factories, PSILO_LANGUAGE_WEIGHTS, seed + 47)


def _tokenhd(source, stats):
    tokenizer = None
    filename = SOURCE_MANIFEST[source]["files"][0]
    for index, raw in enumerate(iter_http_jsonl(_url(source, filename), stats=stats)):
        stats.seen[source] += 1
        if tokenizer is None:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(QWEN_REPO, revision=QWEN_REVISION, use_fast=True)
        try:
            encoded = tokenizer(raw["raw_answer"], add_special_tokens=False,
                                return_offsets_mapping=True, truncation=False, verbose=False)
            row = tokenhd_record(raw, encoded, index)
            if not row["question"].strip() or not row["answer"].strip():
                raise ValueError("Empty question or answer")
        except (ValueError, TypeError, KeyError) as exc:
            stats.reject(source, index, exc)
            continue
        stats.accepted[source] += 1
        yield row


def _ragtruth(stats):
    translated = _parquet_rows(_url("RAGTruth-TR", SOURCE_MANIFEST["RAGTruth-TR"]["files"][0]), stats)
    original = iter_http_jsonl(SOURCE_MANIFEST["RAGTruth-TR"]["alignment_url"], stats=stats)
    missing = object()

    def pairs():
        count = 0
        try:
            for index, (raw, english) in enumerate(zip_longest(translated, original, fillvalue=missing)):
                if raw is missing or english is missing:
                    raise RuntimeError("Pinned Turkish/English RAGTruth streams have different lengths")
                if raw["split"] != english["split"] or not .6 <= len(raw["answer"]) / max(1, len(english["response"])) <= 1.8:
                    raise RuntimeError(f"Cannot verify Turkish/English RAGTruth alignment at row {index}")
                raw = dict(raw, _original_source_id=english["source_id"], _original_response_id=english["id"],
                           _original_model=english["model"], _original_span_count=len(english["labels"]))
                count += 1
                yield raw, index
            if count != SOURCE_MANIFEST["RAGTruth-TR"]["raw_rows"]:
                raise RuntimeError("Pinned RAGTruth row count changed")
        finally:
            translated.close()
            original.close()
    yield from _converted("RAGTruth-TR", pairs(), ragtruth_tr_record, stats)


def live_source_factories(stats, seed=2026):
    """Construct lazy factories without opening a network connection."""
    return {"PsiloQA": lambda: _psiloqa(stats, seed),
            "TokenHD-math": lambda: _tokenhd("TokenHD-math", stats),
            "TokenHD-code": lambda: _tokenhd("TokenHD-code", stats),
            "RAGTruth-TR": lambda: _ragtruth(stats)}


def source_group(row):
    source = row.get("source_id")
    if source in (None, ""):
        raise ValueError("A source_id is required for group-isolated streaming")
    identity = [row["dataset"], str(source)]
    return hashlib.sha256(json.dumps(identity, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def group_partition(row, seed=2026, test_fraction=.1):
    group = source_group(row)
    digest = hashlib.sha256(f"{PROTOCOL_VERSION}:{seed}:{group}".encode()).digest()
    fraction = int.from_bytes(digest[:8], "big") / 2**64
    return ("test" if fraction < test_fraction else "train"), group


def _mixed(factories, weights, seed):
    rng = random.Random(seed)
    active = {name: iter(factories[name]()) for name in sorted(factories)}
    try:
        while active:
            names = list(active)
            name = rng.choices(names, weights=[weights[n] for n in names], k=1)[0]
            try:
                yield next(active[name])
            except StopIteration:
                del active[name]
    finally:
        for iterator in active.values():
            close = getattr(iterator, "close", None)
            if close is not None:
                close()


def _bounded_shuffle(rows, buffer_size, seed):
    rng = random.Random(seed)
    rows = iter(rows)
    buffer = list(islice(rows, buffer_size))
    try:
        for row in rows:
            position = rng.randrange(len(buffer))
            yield buffer[position]
            buffer[position] = row
        while buffer:
            yield buffer.pop(rng.randrange(len(buffer)))
    finally:
        close = getattr(rows, "close", None)
        if close is not None:
            close()


def stream_fingerprint(split="train", *, seed=2026, test_fraction=.1, shuffle_buffer=256, max_samples=None):
    """Metadata for rejecting resume with a different stream definition."""
    spec = {"protocol": PROTOCOL_VERSION, "sources": SOURCE_MANIFEST, "split": split, "seed": seed,
            "test_fraction": test_fraction, "shuffle_buffer": shuffle_buffer, "max_samples": max_samples,
            "adapter_sha256": hashlib.sha256(Path(__file__).with_name("adapters.py").read_bytes()).hexdigest(),
            "stream_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def get_dataset_iterator(split, *, epoch=0, seed=2026, test_fraction=.1, shuffle_buffer=256,
                         max_samples=None, source_factories=None, source_weights=None, stats=None):
    """Yield a deterministic, finite, source-group-isolated online selection.

    The same first N accepted examples are selected in every epoch. Only their
    bounded shuffle changes by epoch. On resume, replay this epoch and discard
    its committed output count; reading may revisit earlier network bytes.
    """
    if split not in ("train", "test"):
        raise ValueError("split must be train or test")
    if type(epoch) is not int or epoch < 0 or type(seed) is not int:
        raise ValueError("epoch and seed must be integers; epoch must be nonnegative")
    if isinstance(test_fraction, bool) or not isinstance(test_fraction, (int, float)) or not math.isfinite(test_fraction) or not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    if type(shuffle_buffer) is not int or shuffle_buffer < 1:
        raise ValueError("shuffle_buffer must be a positive integer")
    if max_samples is not None and (type(max_samples) is not int or max_samples < 1):
        raise ValueError("max_samples must be positive or None")
    stats = stats if stats is not None else StreamStats()
    factories = source_factories if source_factories is not None else live_source_factories(stats, seed)
    if not factories:
        raise ValueError("At least one data source is required")
    weights = source_weights if source_weights is not None else (DEFAULT_WEIGHTS if source_factories is None else {name: 1. for name in factories})
    if set(weights) != set(factories) or any(not isinstance(w, (int, float)) or not math.isfinite(w) or w <= 0 for w in weights.values()):
        raise ValueError("Each source needs a finite positive mixing weight")

    def selected():
        mixed = _mixed(factories, weights, seed)
        count = 0
        try:
            for row in mixed:
                partition, group = group_partition(row, seed, test_fraction)
                if partition != split:
                    continue
                row = dict(row, group_id=group, split=split)
                stats.selected[row["dataset"]] += 1
                count += 1
                yield row
                if max_samples is not None and count >= max_samples:
                    return
        finally:
            mixed.close()

    shuffled = _bounded_shuffle(selected(), shuffle_buffer, seed + epoch * 1_000_003)
    try:
        for row in shuffled:
            stats.emitted[row["dataset"]] += 1
            yield row
    finally:
        shuffled.close()
