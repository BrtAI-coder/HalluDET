"""Offline regressions for lazy online selection and exact replay semantics."""
from collections import Counter
import io
from itertools import islice
import json
import sys
from types import SimpleNamespace

import pytest

from halludet import data
from halludet.adapters import psiloqa_record, ragtruth_tr_record, tokenhd_record


def record(dataset, index, group=None):
    return {"id": f"{dataset}-{index}", "dataset": dataset, "source_id": str(index if group is None else group),
            "question": f"{dataset} question {index}", "answer": "İstanbul doğru", "answer_label": index % 2,
            "char_spans": [{"start": 0, "end": 8, "label": 1}] if index % 2 else [],
            "annotations_complete": True, "language": "tr"}


def factories(size=100):
    return {name: (lambda name=name: (record(name, i, group=i // 3) for i in range(size)))
            for name in ("PsiloQA", "TokenHD-math", "TokenHD-code", "RAGTruth-TR")}


def test_stream_is_lazy_and_all_sources_are_mixed_before_first_n():
    calls = Counter()

    def source(name):
        for i in range(10000):
            calls[name] += 1
            yield record(name, i)

    source_factories = {name: (lambda name=name: source(name)) for name in ("p", "m", "c", "r")}
    stream = data.get_dataset_iterator("train", max_samples=100, shuffle_buffer=8,
                                       source_factories=source_factories)
    assert calls == {}
    rows = list(stream)
    assert len(rows) == 100 and {row["dataset"] for row in rows} == set(source_factories)
    # Split rejection needs some extra rows, never the entire fake corpus.
    assert sum(calls.values()) < 200


def test_full_epoch_consumes_every_matching_source_row_once_and_groups_never_cross_split():
    sources = factories()
    train = list(data.get_dataset_iterator("train", source_factories=sources, shuffle_buffer=7))
    test = list(data.get_dataset_iterator("test", source_factories=sources, shuffle_buffer=7))
    assert len(train) + len(test) == 400
    assert len({row["id"] for row in train + test}) == 400
    assert {row["group_id"] for row in train}.isdisjoint(row["group_id"] for row in test)
    assert all(row["split"] == "train" for row in train)
    assert all(row["split"] == "test" for row in test)


def test_first_n_membership_is_same_across_epochs_but_shuffle_changes():
    kwargs = dict(source_factories=factories(), max_samples=50, shuffle_buffer=11, seed=41)
    first = list(data.get_dataset_iterator("train", epoch=0, **kwargs))
    second = list(data.get_dataset_iterator("train", epoch=1, **kwargs))
    assert {row["id"] for row in first} == {row["id"] for row in second}
    assert [row["id"] for row in first] != [row["id"] for row in second]
    replay = list(data.get_dataset_iterator("train", epoch=1, **kwargs))
    assert replay == second
    assert list(islice(data.get_dataset_iterator("train", epoch=1, **kwargs), 17, None)) == second[17:]


def test_buffer_bounds_and_no_read_past_selected_n():
    seen = []

    def source():
        for i in range(10000):
            seen.append(i)
            yield record("only", i)

    # Empty test fraction is invalid, so choose groups known to land in train.
    rows = [record("only", i) for i in range(10000)
            if data.group_partition(record("only", i))[0] == "train"]
    consumed = []

    def filtered_source():
        for row in rows:
            consumed.append(row["id"])
            yield row

    stream = data.get_dataset_iterator("train", max_samples=20, shuffle_buffer=3,
                                       source_factories={"only": filtered_source})
    next(stream)
    assert len(consumed) <= 4
    rest = list(stream)
    assert len(rest) == 19 and len(consumed) == 20


def test_transport_failure_does_not_silently_remove_a_source():
    def failed():
        yield record("broken", 0)
        raise ConnectionError("network failed")

    with pytest.raises(ConnectionError, match="network failed"):
        list(data.get_dataset_iterator("train", source_factories={"broken": failed}, shuffle_buffer=1))


def test_adapter_rejections_are_counted_without_turning_them_into_clean_rows():
    stats = data.StreamStats()
    pairs = [({"id": "bad"}, None), ({"id": "good"}, None)]

    def adapter(raw, extra):
        if raw["id"] == "bad":
            raise ValueError("bad annotation")
        return record("source", 1)

    rows = list(data._converted("source", pairs, adapter, stats))
    assert len(rows) == 1 and rows[0]["answer_label"] == 1
    assert stats.snapshot()["rejected"] == {"source": 1}
    assert stats.snapshot()["seen"] == {"source": 2}


def test_psilo_unicode_offsets_and_rewritten_annotation_rejection():
    raw = {"id": "p", "annotated_span": "Başkent [HAL]İstanbul[/HAL].", "llm_answer": "Başkent İstanbul.",
           "question": "Başkent?", "labels": [[8, 16]], "lang": "tr", "wiki_url": "wiki:source",
           "llm_checkpoint": "generator", "wiki_title": "Source"}
    row = psiloqa_record(raw, "train")
    span = row["char_spans"][0]
    assert row["answer"][span["start"]:span["end"]] == "İstanbul"
    raw["annotated_span"] = "[HAL]Ankara[/HAL]"
    with pytest.raises(ValueError, match="rewrites"):
        psiloqa_record(raw, "train")


def test_tokenhd_soft_targets_keep_native_id_alignment():
    raw = {"domain": "math", "problem": "2+2?", "raw_answer": "abcd", "token_ids": [1, 2],
           "token_weights": [.25, .75], "correctness": 1}
    row = tokenhd_record(raw, {"input_ids": [1, 2], "offset_mapping": [(0, 2), (2, 4)]}, 0)
    assert row["answer_label"] == 1 and row["token_char_labels"][0]["label"] == .25
    with pytest.raises(ValueError, match="do not align"):
        tokenhd_record(raw, {"input_ids": [4, 3], "offset_mapping": [(0, 2), (2, 4)]}, 0)


def test_ragtruth_original_source_groups_survive_different_translations():
    raw = {"prompt": "Kaynak ve soru", "answer": "İstanbul.", "labels": [{"start": 0, "end": 8, "label": "Conflict"}],
           "language": "tr", "task_type": "QA", "split": "train", "dataset": "source",
           "_original_source_id": 42, "_original_span_count": 1}
    first = ragtruth_tr_record(raw, 0)
    second = ragtruth_tr_record(dict(raw, prompt="Başka çeviri"), 1)
    assert data.group_partition(first) == data.group_partition(second)
    with pytest.raises(ValueError, match="span count"):
        ragtruth_tr_record(dict(raw, labels=[]), 0)


def test_parquet_loading_is_streaming_and_uses_language_pushdown(monkeypatch):
    calls = []

    def load_dataset(*args, **kwargs):
        calls.append((args, kwargs))
        return iter([{"lang": "tr"}])

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load_dataset,
                                                                DownloadConfig=lambda **kwargs: kwargs))
    stream = data._parquet_rows("https://source/file.parquet", data.StreamStats(), [("lang", "=", "tr")])
    assert calls == []
    assert next(stream) == {"lang": "tr"}
    assert calls[0][1]["streaming"] is True
    assert calls[0][1]["filters"] == [("lang", "=", "tr")]
    stream.close()


def test_psilo_language_mix_does_not_consume_english_prefix(monkeypatch):
    touched = Counter()

    def parquet(url, stats, filters=None):
        language = filters[0][2]
        for i in range(20):
            touched[language] += 1
            yield {"lang": language, "id": f"{language}-{i}"}

    monkeypatch.setattr(data, "_parquet_rows", parquet)
    monkeypatch.setattr(data, "psiloqa_record", lambda raw, split:
                        dict(record("PsiloQA", int(raw["id"].rsplit("-", 1)[1])), id=raw["id"], language=raw["lang"]))
    rows = list(islice(data._psiloqa(data.StreamStats()), 60))
    assert len({row["language"] for row in rows}) >= 10
    assert sum(touched.values()) == 60


class Response(io.BytesIO):
    def __init__(self, payload, *, status=200, headers=None, fail_after_line=False):
        super().__init__(payload)
        self.status = status
        self.headers = headers or {"Content-Length": str(len(payload))}
        self.fail_after_line = fail_after_line
        self.lines = 0

    def readline(self, *args):
        if self.fail_after_line and self.lines:
            raise ConnectionError("connection reset")
        self.lines += 1
        return super().readline(*args)


def test_jsonl_network_retry_resumes_exact_byte_offset(monkeypatch):
    first = b'{"id":1}\n'
    second = b'{"id":2}\n'
    requests = []

    def open_url(request, timeout):
        requests.append(dict(request.header_items()))
        if len(requests) == 1:
            return Response(first + second, fail_after_line=True)
        assert request.get_header("Range") == f"bytes={len(first)}-"
        return Response(second, status=206, headers={"Content-Length": str(len(second)),
                                                     "Content-Range": f"bytes {len(first)}-{len(first+second)-1}/{len(first+second)}"})

    monkeypatch.setattr(data.urllib.request, "urlopen", open_url)
    monkeypatch.setattr(data.time, "sleep", lambda _: None)
    stats = data.StreamStats()
    assert list(data.iter_http_jsonl("https://source/file.jsonl", stats=stats)) == [{"id": 1}, {"id": 2}]
    assert stats.retries == 1


def test_jsonl_bad_json_is_fatal_and_no_retry(monkeypatch):
    calls = []
    monkeypatch.setattr(data.urllib.request, "urlopen", lambda *args, **kwargs:
                        calls.append(1) or Response(b'{broken}\n'))
    with pytest.raises(json.JSONDecodeError):
        list(data.iter_http_jsonl("https://source/file.jsonl"))
    assert len(calls) == 1


def test_jsonl_server_ignoring_resume_range_is_fatal(monkeypatch):
    payload = b'{"id":1}\n{"id":2}\n'
    calls = []

    def open_url(*args, **kwargs):
        calls.append(1)
        return Response(payload, fail_after_line=len(calls) == 1)

    monkeypatch.setattr(data.urllib.request, "urlopen", open_url)
    monkeypatch.setattr(data.time, "sleep", lambda _: None)
    with pytest.raises(RuntimeError, match="honor"):
        list(data.iter_http_jsonl("https://source/file.jsonl"))


@pytest.mark.parametrize("kwargs", [{"max_samples": 0}, {"max_samples": True}, {"epoch": -1},
                                    {"shuffle_buffer": 0}, {"test_fraction": 1}, {"split": "validation"}])
def test_invalid_stream_options_fail(kwargs):
    options = {"split": "train", "source_factories": factories(), **kwargs}
    with pytest.raises(ValueError):
        next(data.get_dataset_iterator(**options))


def test_stream_fingerprint_tracks_selection_and_adapter_policy():
    assert data.stream_fingerprint(max_samples=100) != data.stream_fingerprint(max_samples=101)
    assert data.stream_fingerprint(seed=3) != data.stream_fingerprint(seed=4)
    assert data.stream_fingerprint() == data.stream_fingerprint()


@pytest.fixture
def flat_upload(tmp_path):
    import hashlib
    root = tmp_path / "v3"
    root.mkdir()
    (root / "model.py").write_text("weight = 1\n", encoding="utf-8")
    notebook = {"nbformat": 4, "nbformat_minor": 5, "metadata": {}, "cells": [
        {"id": "settings", "cell_type": "code", "metadata": {}, "source": "MAX_TRAIN_SAMPLES = 1000\n",
         "execution_count": None, "outputs": []}]}
    (root / "Train.ipynb").write_text(json.dumps(notebook), encoding="utf-8")
    manifest = {"format": "halludet-flat-manifest-v1", "file_count": 3,
                "expected_names": ["Train.ipynb", "model.py", "package_manifest.json"],
                "files": {"model.py": hashlib.sha256((root / "model.py").read_bytes()).hexdigest()},
                "validation": {"Train.ipynb": "notebook-v4-structure",
                               "package_manifest.json": "embedded-manifest-equality"}}
    (root / "package_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root, manifest


def test_flat_upload_verifies_every_file_and_prints_actual_counts(flat_upload, capsys):
    from verify_files import verify_project
    root, manifest = flat_upload
    report = verify_project(root, expected_manifest=manifest)
    assert report["recognized"] == report["verified"] == report["total"] == 3
    assert "3/3 dosya tanındı" in capsys.readouterr().out


@pytest.mark.parametrize("damage", ["missing", "checksum", "manifest", "notebook_syntax", "notebook_json",
                                    "extra_file", "extra_directory"])
def test_flat_upload_reports_incomplete_corrupt_or_nested_sources(flat_upload, damage):
    from verify_files import VerificationError, verify_project
    root, manifest = flat_upload
    if damage == "missing":
        (root / "model.py").unlink()
    elif damage == "checksum":
        (root / "model.py").write_text("weight = 999\n", encoding="utf-8")
    elif damage == "manifest":
        changed = dict(manifest, file_count=9)
        (root / "package_manifest.json").write_text(json.dumps(changed), encoding="utf-8")
    elif damage == "notebook_syntax":
        notebook = json.loads((root / "Train.ipynb").read_text(encoding="utf-8"))
        notebook["cells"][0]["source"] = "def incomplete("
        (root / "Train.ipynb").write_text(json.dumps(notebook), encoding="utf-8")
    elif damage == "notebook_json":
        (root / "Train.ipynb").write_text("broken", encoding="utf-8")
    elif damage == "extra_file":
        (root / "old_model.py").write_text("old = True", encoding="utf-8")
    else:
        (root / "halludet").mkdir()
    with pytest.raises(VerificationError) as caught:
        verify_project(root, expected_manifest=manifest, verbose=False)
    report = caught.value.report
    if damage == "missing":
        assert report["missing"] == ["model.py"] and report["recognized"] == 2
    elif damage in ("checksum", "manifest", "notebook_syntax", "notebook_json"):
        assert report["verified"] == 2 and len(report["invalid"]) == 1
    elif damage == "extra_file":
        assert report["unexpected_files"] == ["old_model.py"]
    else:
        assert report["unexpected_dirs"] == ["halludet"]


def test_saved_notebook_parameter_changes_remain_valid(flat_upload):
    from verify_files import verify_project
    root, manifest = flat_upload
    notebook = json.loads((root / "Train.ipynb").read_text(encoding="utf-8"))
    notebook["cells"][0].update(source="MAX_TRAIN_SAMPLES = 2000\n", execution_count=5,
                                outputs=[{"output_type": "stream", "name": "stdout", "text": "finished"}])
    (root / "Train.ipynb").write_text(json.dumps(notebook), encoding="utf-8")
    assert verify_project(root, expected_manifest=manifest, verbose=False)["verified"] == 3


def test_explicit_model_folder_is_allowed_but_other_extra_folders_are_rejected(flat_upload):
    from verify_files import VerificationError, verify_project
    root, manifest = flat_upload
    (root / "model").mkdir()
    assert verify_project(root, expected_manifest=manifest, verbose=False,
                          allowed_extra_dirs=("model",))["verified"] == 3
    (root / "other").mkdir()
    with pytest.raises(VerificationError) as caught:
        verify_project(root, expected_manifest=manifest, verbose=False, allowed_extra_dirs=("model",))
    assert caught.value.report["unexpected_dirs"] == ["other"]
