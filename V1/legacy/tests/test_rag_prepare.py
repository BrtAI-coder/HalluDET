import json

import pytest

from rag.prepare import prepare
from rag.dataset import load_jsonl, validate_dataset


def record(index, source="atif", original_split="train"):
    label = ("support", "contradiction", "unknown")[index % 3]
    text = f"Example claim identity {index}."
    return {"schema_version": "halludet-rag-1", "id": f"{source}-{index}", "group_id": f"group-{index}",
            "split": original_split, "language": "tr", "question": f"Question identity {index}", "answer": text,
            "claims": [{"id": "c1", "text": text, "start": 0, "end": len(text), "label": label, "evidence_ids": ["e1"]}],
            "evidence": [{"id": "e1", "url": f"https://fixture.example/{index}", "title": "Test fixture",
                          "text": f"Evidence identity {index}", "source_id": f"doc-{index}", "published_at": None,
                          "retrieved_at": "2026-12-06T19:00:00Z"}],
            "metadata": {"source_dataset": source, "label_reviewed": True, "original_split": original_split}}


def write(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return str(path)


def config(tmp_path, names=("atif",), count=40):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"sources": [{"id": name, "requested": True} for name in names],
                               "test_fraction": .05, "validation_fraction": .05, "seed": 2026}), encoding="utf-8")
    return path


def test_final_requires_sources_and_minimum_and_never_fakes_rows(tmp_path):
    path = config(tmp_path, ("atif", "vitaminc"))
    source = write(tmp_path / "rows.jsonl", [record(i) for i in range(40)])
    report = prepare(path, {"atif": source}, tmp_path / "out", finalize=True, export_dataset=True)
    assert report["status"] == "blocked_finalization"
    assert "vitaminc" in " ".join(report["blockers"])
    assert report["selected_records"] == 40
    assert not (tmp_path / "out/final.jsonl").exists()


def test_final_five_percent_grouped_and_roundtrip(tmp_path):
    path = config(tmp_path)
    source = write(tmp_path / "rows.jsonl", [record(i) for i in range(40)])
    report = prepare(path, {"atif": source}, tmp_path / "out", finalize=True, export_dataset=True)
    assert report["final_ready"] is True
    assert len(list(load_jsonl(tmp_path / "out/test.jsonl"))) == 2
    assert len(list(load_jsonl(tmp_path / "out/validation.jsonl"))) == 2
    assert len(list(load_jsonl(tmp_path / "out/train.jsonl"))) == 36
    assert validate_dataset(tmp_path / "out/final.jsonl")["valid"]
    with pytest.raises(FileExistsError):
        prepare(path, {"atif": source}, tmp_path / "out", finalize=True, export_dataset=True)


def test_official_test_remains_external(tmp_path):
    path = config(tmp_path)
    rows = [record(i) for i in range(39)] + [record(39, original_split="test")]
    source = write(tmp_path / "rows.jsonl", rows)
    report = prepare(path, {"atif": source}, tmp_path / "out", finalize=True, export_dataset=True)
    assert report["sources"]["atif"]["external_benchmark"] == 1
    assert report["selected_records"] == 20 and report["final_ready"]
    assert report["input_selected_records"] == 39
    assert report["split"]["test_fraction_exact"]
    external = list(load_jsonl(tmp_path / "out/external_benchmark.jsonl"))
    assert external[0]["metadata"]["training_eligible"] is False
    assert all(row["id"] != "atif-39" for row in load_jsonl(tmp_path / "out/train.jsonl"))


def test_ambiguous_raw_labels_queued_for_review(tmp_path):
    path = config(tmp_path, ("ragtruth_tr",))
    source = write(tmp_path / "rows.jsonl", [{"prompt": "reference", "answer": "A claim", "labels": []}])
    report = prepare(path, {"ragtruth_tr": source}, tmp_path / "out", export_dataset=True)
    assert report["selected_records"] == 0
    assert report["sources"]["ragtruth_tr"]["review"] == 1
    review = json.loads((tmp_path / "out/review.jsonl").read_text(encoding="utf-8"))
    assert review["source"] == "ragtruth_tr" and review["reason"]


def test_source_sample_is_not_a_complete_release(tmp_path):
    path = config(tmp_path)
    source = write(tmp_path / "rows.jsonl", [record(i) for i in range(40)])
    (tmp_path / "rows.jsonl.source.json").write_text(json.dumps({"sample_only": True}), encoding="utf-8")
    report = prepare(path, {"atif": source}, tmp_path / "out", finalize=True, export_dataset=True)
    assert not report["final_ready"]
    assert "samples" in " ".join(report["blockers"])


def test_excluded_nli_input_rejected(tmp_path):
    path = config(tmp_path)
    with pytest.raises(ValueError, match="Excluded or unknown"):
        prepare(path, {"nli_tr": "never_read.jsonl"}, tmp_path / "out", export_dataset=True)


def test_conflicting_labels_for_identical_pair_are_both_quarantined(tmp_path):
    path = config(tmp_path, ("atif", "vitaminc"))
    first, second = record(0), record(0, source="vitaminc")
    second["claims"][0]["label"] = "contradiction"
    inputs = {"atif": write(tmp_path / "atif.jsonl", [first]),
              "vitaminc": write(tmp_path / "vitaminc.jsonl", [second])}
    report = prepare(path, inputs, tmp_path / "out", export_dataset=True)
    assert report["selected_records"] == 0
    review = [json.loads(line) for line in (tmp_path / "out/review.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(review) == 2
    assert all("Conflicting labels" in row["reason"] for row in review)


def test_raw_split_must_be_explicit(tmp_path):
    path = config(tmp_path)
    raw = {"id": "case-1", "claim": "An explicit claim", "evidence": "An explicit source", "label": "supported"}
    source = write(tmp_path / "raw.jsonl", [raw])
    report = prepare(path, {"atif": source}, tmp_path / "out", export_dataset=True)
    assert report["selected_records"] == 0
    assert "Original source split is missing" in (tmp_path / "out/review.jsonl").read_text(encoding="utf-8")
    explicit = prepare(path, {"atif": source}, tmp_path / "explicit", input_splits={"atif": "train"}, export_dataset=True)
    assert explicit["selected_records"] == 1


def test_benchmark_only_source_can_contribute_to_final_test_only(tmp_path):
    path = config(tmp_path, ("atif", "climate_fever"))
    settings = json.loads(path.read_text(encoding="utf-8"))
    settings["sources"][1]["source_splits"] = ["test"]
    path.write_text(json.dumps(settings), encoding="utf-8")
    train = write(tmp_path / "train.jsonl", [record(i) for i in range(38)])
    climate = write(tmp_path / "climate.jsonl", [record(i, "climate_fever", "test") for i in range(38, 40)])
    report = prepare(path, {"atif": train, "climate_fever": climate}, tmp_path / "out", finalize=True, export_dataset=True)
    assert report["final_ready"]
    test = list(load_jsonl(tmp_path / "out/test.jsonl"))
    assert len(test) == 2 and all(row["metadata"]["source_dataset"] == "climate_fever" for row in test)
    assert report["sources"]["climate_fever"]["selected"] == 2
    assert report["sources"]["climate_fever"]["final_test_only"] == 2
