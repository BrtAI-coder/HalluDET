import copy
import json
from pathlib import Path

import pytest

from rag.dataset import DatasetValidationError, load_jsonl, main, validate_dataset, validate_record


EXAMPLES = Path(__file__).resolve().parents[1] / "data" / "rag" / "examples.jsonl"


@pytest.fixture
def record():
    return copy.deepcopy(next(load_jsonl(EXAMPLES)))


def test_examples_cover_three_way_labels_and_four_splits():
    report = validate_dataset(EXAMPLES)
    assert report["valid"], report["errors"]
    assert report["record_count"] == 8
    assert report["claim_count"] == 9
    assert report["label_counts"] == {"support": 3, "contradiction": 3, "unknown": 3}
    assert set(report["split_counts"]) == {"train", "validation", "calibration", "test"}
    rows = list(load_jsonl(EXAMPLES))
    assert any(not row["evidence"] for row in rows)
    assert any(row.get("annotation_scope") == "partial_spans" for row in rows)
    assert any(claim.get("gold_evidence_sets") for row in rows for claim in row["claims"])


def test_unicode_offsets_are_characters_and_claims_are_verbatim(record):
    record["answer"] = "🪐 Örnek doğrudur."
    claim = record["claims"][0]
    claim.update(text="Örnek doğrudur.", start=2, end=len(record["answer"]))
    assert validate_record(record) is record
    claim["start"] = 5  # Byte offsets cannot be silently accepted.
    with pytest.raises(DatasetValidationError, match="text must equal"):
        validate_record(record)


@pytest.mark.parametrize("change,error", [
    (lambda row: row["claims"][0].update(evidence_ids=["missing"]), "missing evidence"),
    (lambda row: row["claims"][0].update(evidence_ids=[]), "requires evidence"),
    (lambda row: row["claims"][0].update(label=0), "label must be"),
    (lambda row: row["claims"][0].update(start=True), "integer offsets"),
    (lambda row: row["evidence"][0].update(retrieved_at="2026-12-06T19:00:00"), "ISO date/time"),
    (lambda row: row["evidence"][0].update(url="file:///etc/passwd"), "HTTP"),
    (lambda row: row["evidence"].append(copy.deepcopy(row["evidence"][0])), "duplicate evidence"),
])
def test_invalid_supervision_is_rejected(record, change, error):
    change(record)
    with pytest.raises(DatasetValidationError, match=error):
        validate_record(record)


def test_unknown_is_an_explicit_third_label_not_an_absent_annotation(record):
    record["claims"][0].update(label="unknown", evidence_ids=[])
    record["evidence"] = []
    assert validate_record(record)
    del record["claims"][0]["label"]
    with pytest.raises(DatasetValidationError, match="label must be"):
        validate_record(record)


def test_partial_annotations_do_not_claim_full_answer_coverage(record):
    record.update(annotation_scope="partial_spans", token_annotations=[{"start": 0, "end": 4, "label": "support"}])
    validate_record(record)
    record["annotation_scope"] = "full_spans"
    with pytest.raises(DatasetValidationError, match="every non-whitespace"):
        validate_record(record)
    record["token_annotations"][0]["end"] = len(record["answer"])
    validate_record(record)
    record["token_annotations"].append({"start": 1, "end": 2, "label": "support"})
    with pytest.raises(DatasetValidationError, match="overlap"):
        validate_record(record)


def independent(row):
    other = copy.deepcopy(row)
    other.update(id="independent", group_id="unrelated-group", split="test", question="Başka bir konu nedir?")
    other["evidence"][0].update(source_id="unrelated-document", url="https://arsiv.example/unrelated", text="Tamamen başka bir kaynak metni.")
    return other


def test_shared_domain_is_not_split_leakage(record):
    report = validate_dataset([record, independent(record)])
    assert report["valid"], report["errors"]


@pytest.mark.parametrize("identity", ["group", "question", "source", "url", "evidence_text"])
def test_related_records_cannot_cross_splits(record, identity):
    other = independent(record)
    if identity == "group":
        other["group_id"] = record["group_id"]
    elif identity == "question":
        other["question"] = "  " + record["question"].upper() + "  "
    elif identity == "source":
        other["evidence"][0]["source_id"] = record["evidence"][0]["source_id"]
    elif identity == "url":
        other["evidence"][0]["url"] = record["evidence"][0]["url"] + "#fragment"
    else:
        other["evidence"][0]["text"] = record["evidence"][0]["text"]
    report = validate_dataset([record, other])
    assert not report["valid"]
    assert any(f"split leakage ({identity})" in error for error in report["errors"])
    other["split"] = record["split"]
    assert validate_dataset([record, other])["valid"]


def test_jsonl_errors_identify_file_and_line(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('\n{"schema_version":\n', encoding="utf-8")
    report = validate_dataset(path)
    assert not report["valid"]
    assert f"{path}:2:" in report["errors"][0]


def test_cli_writes_report_and_rejects_empty_file(tmp_path):
    report_path = tmp_path / "report.json"
    assert main(["validate", str(EXAMPLES), "--report", str(report_path)]) == 0
    assert json.loads(report_path.read_text(encoding="utf-8"))["valid"]
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    assert main(["validate", str(empty)]) == 1


def test_duplicate_rows_and_unknown_gold_references_are_rejected(record):
    assert not validate_dataset([record, record])["valid"]
    record["claims"][0]["gold_evidence_sets"] = [["not-found"]]
    with pytest.raises(DatasetValidationError, match="gold_evidence_sets"):
        validate_record(record)
