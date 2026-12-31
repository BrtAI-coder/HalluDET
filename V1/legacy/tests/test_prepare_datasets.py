import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import prepare_datasets as data
from detector_support import training_partition
from token_calibrator import read_token_data
from training_configuration import load_model_bundle


def test_processed_ragtruth_scores_answer_without_showing_it_in_prompt():
    raw = {"query": "Summarize", "context": "source document", "output": "invented answer",
           "input_str": "judge this invented answer", "task_type": "Summary",
           "quality": "good", "hallucination_labels": "[]"}
    row, = data.adapt(raw, {"name": "RAGTruth", "adapter": "ragtruth_processed"}, {})
    assert row["question"] == "Summarize\n\nsource document"
    assert row["context"] == "" and row["answer"] == "invented answer"


def manifest(tmp, *sources):
    specs = []
    for i, (config, rows) in enumerate(sources):
        path = tmp / f"source{i}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        specs.append({**config, "path": path.name})
    m = tmp / "sources.json"
    m.write_text(json.dumps({"sources": specs}), encoding="utf-8")
    return m


class Tokenizer:
    name_or_path = "example-tokenizer"
    def __call__(self, answer, **kwargs):
        parts = answer.split()
        offsets, end = [], 0
        for part in parts:
            start = answer.index(part, end)
            end = start + len(part)
            offsets.append((start, end))
        return {"input_ids": list(range(len(parts))), "offset_mapping": offsets}

    def decode(self, ids, **kwargs):
        return str(ids[0])


def test_hf_list_to_sparse_answer_prediction(tmp_path, monkeypatch):
    import llm_hall_v1 as app

    layouts = {"example/A": ("a",), "example/BC": ("b", "c"), "newmindai/RAGTruth-TR": ("a", "b", "c")}
    calls = []

    def load_dataset(dataset, config, *, revision, streaming):
        assert config is None and revision is None and streaming is True
        calls.append(dataset)
        rows = []
        for i in range(10):
            y = i % 2
            row = {"question": f"{dataset} {i}", "answer": "test", "model_id": "42",
                   **dict.fromkeys(layouts[dataset], y)}
            if dataset == "example/A":
                row.update(label=y, top_k=0)
            elif dataset == "example/BC":
                row.update(label=y, top_p=0.9)
            else:
                row.update(labels=[{"start": 0, "end": 4}] if y else [], temperature=0.8)
            rows.append(row)
        return {"train": iter(rows)}

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load_dataset))
    path = tmp_path / "merged.csv"
    monkeypatch.setattr(sys, "argv", ["prepare_datasets.py", "--hf-datasets", *layouts, "--output", str(path)])
    data.main()
    assert calls == list(layouts)
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 30
    for row in rows:
        assert {k for k in "abc" if row[k] != ""} == set(layouts[row["dataset"]])
    assert [tuple(rows[i][k] for k in ("top_k", "top_p", "temperature")) for i in (0, 10, 20)] == [
        ("0", "", ""), ("", "0.9", ""), ("", "", "0.8")]

    monkeypatch.setattr(app, "TRAIN_CSV_PATH", str(path))
    monkeypatch.setattr(app, "CALIBRATOR_SAVE_PATH", str(tmp_path / "model.json"))
    monkeypatch.setattr(app, "TRAIN_FEATURES_EXPORT_PATH", None)
    monkeypatch.setattr(app, "SIGNAL_REPORT_PATH", None)
    monkeypatch.setattr(app, "CALIBRATOR_EPOCHS", 40)
    app.train_calibrator_from_csv()
    model = app.load_calibrator()
    names = model["features"]
    assert set(data.FIELDS).isdisjoint(names)
    for k in "abc":
        assert model["coverage"][names.index(k)] == pytest.approx(2 / 3)
    def predict(signals):
        return app.estimate_hallucination_percent(signals, 100, model)

    low = predict({"a": 0, "b": 0})
    assert low["available_features"] == 2
    assert low == predict({"a": 0, "b": 0, "c": None})
    assert low["probability"] < predict({"a": 1, "b": 1})["probability"]
    with pytest.raises(ValueError, match="ortak sinyal"):
        predict({"top_k": 20})


def test_source_metadata_is_preserved_and_excluded(tmp_path):
    src = manifest(tmp_path, ({"name": "custom", "metadata_fields": ["experiment"],
                               "columns": {"temperature": "temp"}},
                              [{"answer": "ok", "experiment": 45, "temp": 0, "x": 2,
                                "generation_config": {"top_k": 15}},
                               {"answer": "other", "x": 3}]))
    path = tmp_path / "merged.csv"
    data.merge(src, path)
    with path.open(newline="", encoding="utf-8") as f:
        row, other = csv.DictReader(f)
    assert row["temperature"] == "0" and row["x"] == "2.0"
    assert json.loads(row["metadata"]) == {"experiment": 45}
    assert row["top_k"] == "15"
    assert other["temperature"] == other["top_k"] == other["metadata"] == ""
    assert "temp" not in row and "experiment" not in row


def test_signal_only_rows_keep_missing_text_and_distinct_groups(tmp_path):
    src = manifest(tmp_path, ({"name": "numeric", "split": "train"}, [
        {"a": 0, "label": 0}, {"b": 1, "label": 1, "split": "test"}]))
    path = tmp_path / "merged.csv"
    report = data.merge(src, path)
    assert report["splits"] == {"train": 1, "test": 1}
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert all(r["question"] == r["answer"] == "" for r in rows)
    assert rows[0]["a"] == "0.0" and rows[0]["b"] == ""
    assert "text_word_count" not in rows[0]


def test_mixed_inputs_train_both_models_from_single_csv(tmp_path):
    raw = [{"question": f"rag{i}", "model": "A", "answer": "blue sky", "labels":
            [{"start": 0, "end": 4, "text": "blue"}] if i % 2 else [], "split": "train",
            "signals": {"retrieval": [0.5, None], "domain": "weather", "external": i / 10}} for i in range(8)]
    other = [{"query": f"quoted,\"\n{i}", "reply": "not sure", "verdict": "no" if i % 2 else "yes",
              "model_id": "993", "custom_number": i / 6} for i in range(6)]
    other.append(dict(other[0], query="rag0", split="test", custom_number=999))
    m = manifest(tmp_path, ({"adapter": "ragtruth", "name": "RAG"}, raw),
                 ({"name": "other", "split": "train", "columns": {"question": "query", "answer": "reply",
                    "label": "verdict"}, "label_map": {"no": 0, "yes": 1}}, other))
    path = tmp_path / "merged.csv"
    report = data.merge(m, path, Tokenizer())
    assert report["splits"] == {"train": 13, "test": 2}
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0])[:4] == ["model_id", "question", "answer", "label"]
    assert rows[0]["custom_number"] == "" and rows[-1]["external"] == ""
    assert rows[0]["retrieval/0"] == "0.5" and rows[0]["domain=weather"] == "1.0"
    assert all(r["question"] != "rag0" for r in training_partition(rows))
    assert {r["model_id"] for r in rows} == {"A", "993"}
    assert sum(len(seq["records"]) for seq in read_token_data(path)) == 14
    run = subprocess.run([sys.executable, str(Path(data.__file__).with_name("llm_hall_v1.py")),
        "--train-csv", str(path), "--epochs", "3", "--token-epochs", "3", "--output-dir", "."],
        cwd=tmp_path, capture_output=True, text=True, encoding="utf-8", timeout=90,
        env=dict(os.environ, PYTHONUTF8="1", OMP_NUM_THREADS="1"))
    assert run.returncode == 0, run.stderr
    files = load_model_bundle(tmp_path / "model_bundle.json")
    features = json.loads(Path(files["answer"]).read_text(encoding="utf-8"))["features"]
    assert {"custom_number", "external", "domain=weather"} <= set(features)
    assert {"model_id", "verdict", "split", "label"}.isdisjoint(features)


def test_partial_annotations_never_make_unchecked_answers_negative():
    rows = {"conversation": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "sky blue"}],
            "annotations": [{"index": 0, "span": "sky", "label": "Supported"},
                            {"index": 4, "span": "blue", "label": "Insufficient Information"}]}
    row, = data.adapt(rows, {"name": "lf", "adapter": "longfact"}, {})
    assert row["label"] is None and not row["annotations_complete"]
    assert row["char_spans"] == [{"start": 0, "end": 3, "label": 0}]


def test_reject_report_keeps_valid_rows_and_strict_mode_preserves_previous_file(tmp_path):
    rows = [{"prompt": "q", "response": "blue", "labels": [], "split": "train"},
            {"prompt": "q", "response": "blue", "labels": [{"text": "red", "start": 0, "end": 3}]}]
    src = manifest(tmp_path, ({"name": "r", "adapter": "ragtruth"}, rows))
    csv_path = tmp_path / "out.csv"
    csv_path.write_text("previous")
    with pytest.raises(ValueError, match="Span text"):
        data.merge(src, csv_path)
    assert csv_path.read_text() == "previous"
    report = data.merge(src, csv_path, rejects_path=tmp_path / "errors.json")
    assert report["rows"] == report["rejected"] == 1
    assert json.loads((tmp_path / "errors.json").read_text(encoding="utf-8"))[0]["record"] == 2


def test_fava_original_text_excludes_correction_and_unknown_background():
    raw = {"prompt": "evidence\nPlease identify all the errors in the following passage using the references provided and suggest edits:\nText: red sky today",
           "completion": "<entity><mark>blue</mark><delete>red</delete></entity> sky <subjective>today</subjective>"}
    row = data.fava_row(raw)
    assert row["answer"] == "red sky today"
    assert row["char_spans"] == [{"start": 0, "end": 3, "label": 1}]
    assert not row["annotations_complete"] and row["label"] == 1


def test_mixed_hidden_spaces_keep_target_model_and_preserve_raw_csv(tmp_path):
    rows = [{"question": f"q{i}", "answer": "abc", "model": model, "model_revision": "rev",
             "token_hidden_layer": 0, "token_records": [{"index": 0, "token_id": 4, "text": "abc",
             "label": i % 2, "features": {"nll": 1}, "hidden_state": [1.] * (i + 1)}]}
            for i, model in enumerate(["A", "B"])]
    m = manifest(tmp_path, ({"name": "logs", "split": "train"}, rows))
    path = tmp_path / "out.csv"
    data.merge(m, path)
    with pytest.warns(UserWarning, match="Mixed hidden"):
        seqs = read_token_data(path, pooled_target=("A", None))
    assert [s["records"][0]["hidden_state"] for s in seqs] == [[1.], None]
    assert read_token_data(path)[1]["records"][0]["hidden_state"] == [1., 1.]

