"""Window caching must preserve exact labels and invalidate changed inputs."""
import copy
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import sqlite3
import zlib

import pytest

import encoder_detector
from encoder_cache import WindowCache


@pytest.fixture
def tokenizer():
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "what", "is", "city", "Paris", "İstanbul", "Türk", "lirası"]
    backend = tokenizers.Tokenizer(tokenizers.models.WordLevel(dict(zip(words, range(len(words)))), unk_token="[UNK]"))
    backend.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    backend.post_processor = tokenizers.processors.TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    return transformers.PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]",
        pad_token="[PAD]", cls_token="[CLS]", sep_token="[SEP]", model_max_length=64)


def row():
    return {"id": "unicode", "question": "what is city", "answer": "İstanbul Türk lirası " + "Paris " * 20,
            "answer_label": 1, "annotations_complete": False,
            "token_char_labels": [{"start": 0, "end": 8, "label": .75},
                                  {"start": 9, "end": 13, "label": .1}]}


def test_cache_roundtrip_matches_uncached_windows_and_independent_results(tmp_path, tokenizer):
    record = row()
    expected = encoder_detector.encode_record(tokenizer, record, max_length=16, stride=3)
    with WindowCache(tmp_path, tokenizer, max_length=16, stride=3, memory_entries=1) as cache:
        first = cache.get(record)
        assert first == expected
        first[0]["token_labels"][0] = 999
        second = cache.get(record)
        assert second == expected
        assert cache.stats == dict(hits=1, misses=1, writes=1, corruptions=0, memory_hits=1, oversized=0)
        assert all(isinstance(key, tuple) for window in second for key in window["token_keys"] if key is not None)
        assert all(isinstance(offset, tuple) for window in second for offset in window["offsets"])
        fingerprint = cache.fingerprint
    with WindowCache(tmp_path, tokenizer, max_length=16, stride=3) as reopened:
        assert reopened.fingerprint == fingerprint
        assert reopened.get(record) == expected
        assert reopened.stats["hits"] == 1 and reopened.stats["misses"] == 0


def test_changed_text_targets_identity_or_policy_cannot_reuse_old_windows(tmp_path, tokenizer):
    original = row()
    with WindowCache(tmp_path, tokenizer, max_length=16, stride=3) as cache:
        cache.get(original)
        for change in ({"answer": original["answer"] + "city"}, {"question": "city"}, {"answer_label": 0},
                       {"id": "other"}, {"annotations_complete": True},
                       {"token_char_labels": [{"start": 0, "end": 8, "label": .5}]}):
            cache.get({**original, **change})
        assert cache.stats["misses"] == 7
        cache.get({**original, "metadata": {"irrelevant": "change"}})
        assert cache.stats["hits"] == 1
        namespace = cache.fingerprint
    for settings in ({"max_length": 20, "stride": 3}, {"max_length": 16, "stride": 2},
                     {"max_length": 16, "stride": 3, "max_question_tokens": 1}):
        with WindowCache(tmp_path, tokenizer, **settings) as changed:
            assert changed.fingerprint != namespace
            changed.get(original)
            assert changed.stats["misses"] == 1


def test_tokenizer_changes_invalidate_namespace_but_backend_runtime_state_does_not(tmp_path, tokenizer):
    with WindowCache(tmp_path, tokenizer, max_length=16, stride=3) as before:
        namespace = before.fingerprint
        before.get(row())
    with WindowCache(tmp_path, tokenizer, max_length=16, stride=3) as after_encoding:
        assert after_encoding.fingerprint == namespace
    tokenizer.add_tokens(["new-token"])
    with WindowCache(tmp_path, tokenizer, max_length=16, stride=3) as changed:
        assert changed.fingerprint != namespace
    tokenizer.padding_side = "left"
    with WindowCache(tmp_path, tokenizer, max_length=16, stride=3) as padded:
        assert padded.fingerprint != changed.fingerprint


@pytest.mark.parametrize("damage", ["bytes", "json", "record_key", "arrays"])
def test_corrupt_entry_is_recomputed_instead_of_becoming_wrong_supervision(tmp_path, tokenizer, damage):
    record = row()
    with WindowCache(tmp_path, tokenizer, max_length=16, stride=3, commit_every=1) as cache:
        expected = cache.get(record)
        path, key = cache.database_path, cache.record_key(record)
    with sqlite3.connect(path) as connection:
        payload, = connection.execute("SELECT payload FROM windows WHERE record_key=?", (key,)).fetchone()
        if damage == "bytes":
            payload = b"broken-zlib"
        elif damage == "json":
            payload = zlib.compress(b"{bad json")
        else:
            envelope = json.loads(zlib.decompress(payload))
            if damage == "record_key":
                envelope["record_key"] = "wrong-record"
            else:
                envelope["windows"][0]["token_labels"] = []
            payload = zlib.compress(json.dumps(envelope).encode())
        checksum = "wrong" if damage == "bytes" else hashlib.sha256(payload).hexdigest()
        connection.execute("UPDATE windows SET payload=?,checksum=? WHERE record_key=?", (payload, checksum, key))
    with WindowCache(tmp_path, tokenizer, max_length=16, stride=3) as repaired:
        assert repaired.get(record) == expected
        assert repaired.stats["corruptions"] == repaired.stats["misses"] == repaired.stats["writes"] == 1


def test_prefetch_thread_uses_shared_cache_connection_and_main_thread_closes(tmp_path, tokenizer):
    cache = WindowCache(tmp_path, tokenizer, max_length=16, stride=3)
    with ThreadPoolExecutor(max_workers=1) as executor:
        first = executor.submit(cache.get, row()).result()
        again = executor.submit(cache.get, row()).result()
    assert again == first
    assert cache.stats["misses"] == 1 and cache.stats["hits"] == 1
    cache.close()
    cache.close()
    with pytest.raises(RuntimeError, match="closed"):
        cache.get(row())


def test_optional_memory_cache_is_bounded_and_oversized_payloads_are_not_retained(tmp_path, tokenizer):
    with WindowCache(tmp_path, tokenizer, max_length=16, stride=3, memory_entries=1) as cache:
        cache.get(row())
        cache.get({**row(), "id": "second"})
        assert len(cache._memory) == 1
        assert all(isinstance(payload, bytes) for payload, _ in cache._memory.values())
    with WindowCache(tmp_path, tokenizer, max_length=16, stride=3, max_record_bytes=8) as small:
        expected = encoder_detector.encode_record(tokenizer, row(), max_length=16, stride=3)
        assert small.get(row()) == expected
        assert small.stats["oversized"] == 1 and small.stats["writes"] == 0
