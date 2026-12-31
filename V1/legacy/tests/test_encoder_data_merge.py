"""Merged data rebuilds preserve verified targets and do not duplicate sources."""
from collections import Counter
import json

import pytest

import prepare_encoder_data as preparation
import prepare_ragtruth_tr as ragtruth


def record(dataset, index, *, source=None):
    return {"format": preparation.FORMAT, "id": f"{dataset}-{index}", "dataset": dataset,
            "question": f"{dataset} source {source if source is not None else index}",
            "answer": "İstanbul doğru", "answer_label": index % 2,
            "char_spans": [{"start": 0, "end": 8, "label": 1}] if index % 2 else [],
            "annotations_complete": True, "source_id": f"{dataset}-{source if source is not None else index}",
            "source_split": "train", "domain": "qa", "language": "tr" if dataset == "RAGTruth-TR" else "en",
            "metadata": {"annotation_alignment": "exact"}, "split": "train"}


def base_files(folder):
    folder.mkdir()
    rows = [record(source, index) for source in ("PsiloQA", "TokenHD") for index in range(20)]
    (folder / "train.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    (folder / "test.jsonl").write_text("", encoding="utf-8")
    report = {"format": preparation.FORMAT, "accepted_by_dataset": {"PsiloQA": 20, "TokenHD": 20},
              "psiloqa": {"revision": "375c3321b8331a689d664f77eb2753c6cdb17159"},
              "tokenhd": {"revision": preparation.TOKENHD_REVISION,
                          "native_tokenizer_revision": preparation.QWEN_REVISION, "answer_label_threshold": .5},
              "annotation_alignment": {"PsiloQA:exact": 20, "TokenHD:exact": 20}}
    (folder / "dataset_report.json").write_text(json.dumps(report), encoding="utf-8")
    (folder / "rejects.json").write_text('[{"dataset":"PsiloQA","id":"bad","reason":"bad annotation"}]', encoding="utf-8")


def test_cached_merge_grouping_determinism_and_fresh_ragtruth_conversion(tmp_path, monkeypatch):
    output = tmp_path / "prepared"
    base_files(output)
    rows = [record("RAGTruth-TR", index, source=index // 6) for index in range(60)]
    monkeypatch.setattr(ragtruth, "iter_ragtruth_tr", lambda folder: ((row, i) for i, row in enumerate(rows)))
    monkeypatch.setattr(ragtruth, "ragtruth_tr_record", lambda raw, index: dict(raw))
    monkeypatch.setattr(preparation, "download_tokenhd", lambda *args: pytest.fail("Cached base must avoid download"))
    monkeypatch.setattr(preparation, "load_native_tokenizer", lambda *args: pytest.fail("Cached base must avoid tokenization"))
    first = preparation.prepare(output, reuse_prepared=True)
    before = {name: (output / f"{name}.jsonl").read_bytes() for name in ("train", "test")}
    assert first["total"] == 100 and first["accepted_by_dataset"]["RAGTruth-TR"] == 60
    assert first["rejected"] == 1 and first["source_group_overlap"] == 0
    assert first["test"]["rows"] == 10
    sources = {}
    for name in ("train", "test"):
        parsed = [json.loads(line) for line in before[name].splitlines()]
        for row in parsed:
            key = row["dataset"], row["source_id"]
            assert sources.setdefault(key, name) == name
    again = preparation.prepare(output, reuse_prepared=True)
    assert again["total"] == first["total"]
    assert all((output / f"{name}.jsonl").read_bytes() == before[name] for name in before)
    assert again["ragtruth_tr"]["repo"] == "newmindai/RAGTruth-TR"


def test_cached_base_requires_matching_versions_threshold_and_row_counts(tmp_path):
    output = tmp_path / "prepared"
    base_files(output)
    with pytest.raises(ValueError, match="versions/label policy"):
        preparation.prepared_base(output, .8)
    report, rejects = preparation.prepared_base(output, .5)
    assert len(rejects) == 1
    report["accepted_by_dataset"]["TokenHD"] += 1
    with pytest.raises(ValueError, match="count mismatch"):
        list(preparation.iter_prepared_base(output, report))


def test_cached_base_keeps_soft_targets_verbatim(tmp_path):
    output = tmp_path / "prepared"
    base_files(output)
    path = output / "train.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    rows[-1]["token_char_labels"] = [{"start": 0, "end": 8, "label": .375}]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    report, _ = preparation.prepared_base(output, .5)
    restored = list(preparation.iter_prepared_base(output, report))
    assert restored[-1]["token_char_labels"] == rows[-1]["token_char_labels"]
