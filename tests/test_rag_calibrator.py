import json
import math

import pytest
import torch

from rag.calibrator import (EvidenceCalibrator, FEATURE_NAMES, LABELS, build_features,
                            load_calibrator, save_calibrator, validate_calibrator_provenance)
from rag.train_calibrator import train_calibrator, train_calibrator_rows


def test_features_masks_and_source_deduplication():
    missing = build_features()
    assert len(missing) == 16
    assert missing[7] == 1
    assert missing[-3:] == [0., 0., 0.]
    evidence = [{"url": "https://example.org/a", "retrieval_score": .6,
                 "source_id": "document-a",
                 "nli": dict(zip(LABELS, (.9, .05, .05)))},
                {"url": "https://example.org/b", "retrieval_score": .4,
                 "source_id": "document-b",
                 "nli": dict(zip(LABELS, (.8, .1, .1)))}]
    values = build_features([.1] * 5, {"support": .9, "contradiction": .05, "unknown": .05}, evidence)
    assert values[10] == .1  # One URL host, despite two chunks.
    assert values[12] == 1.
    assert values[-3:] == [1., 0., 1.]
    with pytest.raises(ValueError, match="sum to one"):
        build_features(nli_probabilities=dict(zip(LABELS, (.9, .9, .9))))


def test_untrained_model_cannot_predict_or_save(tmp_path):
    model = EvidenceCalibrator()
    assert sum(parameter.numel() for parameter in model.parameters()) == 10627
    with pytest.raises(ValueError, match="untrained"):
        model.predict(build_features())
    with pytest.raises(ValueError, match="untrained"):
        save_calibrator(model, tmp_path / "model.pt")


def _feature_rows(prefix, split):
    rows = []
    for index, label in enumerate(LABELS):
        scores = dict.fromkeys(LABELS, .05)
        scores[label] = .9
        rows.append({"id": f"{prefix}{index}", "group_id": f"group-{prefix}{index}",
                     "split": split, "label": label,
                     "features": build_features(nli_probabilities=scores)})
    return rows


def _write_features(path, prefix, split):
    rows = _feature_rows(prefix, split)
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    return rows


def test_training_updates_and_roundtrip(tmp_path):
    train_path, val_path = tmp_path / "train.jsonl", tmp_path / "validation.jsonl"
    rows = _write_features(train_path, "train", "train")
    validation = _write_features(val_path, "val", "validation")
    provenance = {"nli_model": "fixed-nli", "nli_resolved_revision": "fixed-commit",
                  "retriever": "LexicalRetriever", "retriever_model": None,
                  "reranker": None, "halludet_signature": "fixed-manifest"}
    for row in rows + validation:
        row["provenance"] = provenance
    train_path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    val_path.write_text("\n".join(json.dumps(row) for row in validation), encoding="utf-8")
    seed = 11
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        initial = EvidenceCalibrator().state_dict()
    output = tmp_path / "model.pt"
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        report = train_calibrator(train_path, val_path, output, epochs=4, seed=seed)
    finally:
        torch.set_num_threads(previous_threads)
    restored = load_calibrator(output)
    assert restored.metadata["upstream_provenance"] == provenance
    assert validate_calibrator_provenance(restored, provenance)
    assert any(not torch.equal(initial[name], value) for name, value in restored.state_dict().items())
    assert report["train_samples"] == 3
    assert report["validation"]["samples"] == 3
    probabilities = restored.predict(rows[0]["features"])
    assert sum(probabilities.values()) == pytest.approx(1.)
    second = tmp_path / "second.pt"
    save_calibrator(restored, second)
    assert load_calibrator(second).predict(rows[0]["features"]) == probabilities
    payload = torch.load(second, weights_only=True)
    payload["feature_names"] = list(reversed(FEATURE_NAMES))
    torch.save(payload, second)
    with pytest.raises(ValueError, match="incompatible"):
        load_calibrator(second)


def test_training_rejects_group_leakage(tmp_path):
    train_path, val_path = tmp_path / "train.jsonl", tmp_path / "validation.jsonl"
    train_rows = _write_features(train_path, "train", "train")
    val_rows = _write_features(val_path, "val", "validation")
    val_rows[0]["group_id"] = train_rows[0]["group_id"]
    val_path.write_text("\n".join(json.dumps(row) for row in val_rows), encoding="utf-8")
    with pytest.raises(ValueError, match="group_id overlap"):
        train_calibrator(train_path, val_path, tmp_path / "bad.pt", epochs=1)


def test_provenance_rejects_content_leakage_and_changed_models(tmp_path):
    train_path, val_path = tmp_path / "train.jsonl", tmp_path / "validation.jsonl"
    train_rows = _write_features(train_path, "train", "train")
    val_rows = _write_features(val_path, "val", "validation")
    for row in train_rows + val_rows:
        row["provenance"] = {"nli_model": "nli-one", "retriever": "LexicalRetriever"}
    train_rows[0]["provenance"]["question_sha256"] = "a" * 64
    val_rows[0]["provenance"]["question_sha256"] = "a" * 64
    def write():
        train_path.write_text("\n".join(json.dumps(row) for row in train_rows), encoding="utf-8")
        val_path.write_text("\n".join(json.dumps(row) for row in val_rows), encoding="utf-8")
    write()
    with pytest.raises(ValueError, match="question_sha256 overlap"):
        train_calibrator(train_path, val_path, tmp_path / "bad.pt", epochs=1)
    val_rows[0]["provenance"]["question_sha256"] = "b" * 64
    val_rows[0]["provenance"]["nli_model"] = "nli-two"
    write()
    with pytest.raises(ValueError, match="mismatched upstream"):
        train_calibrator(train_path, val_path, tmp_path / "bad.pt", epochs=1)
    model = EvidenceCalibrator()
    model.metadata = {"upstream_provenance": {"nli_model": "nli-one"}}
    assert validate_calibrator_provenance(model, {"nli_model": "nli-one", "answer_sha256": "a" * 64})
    with pytest.raises(ValueError, match="provenance mismatch"):
        validate_calibrator_provenance(model, {"nli_model": "nli-two"})


def test_runtime_iterables_train_without_dataset_files_or_implicit_cap(tmp_path):
    consumed = {"train": [], "validation": []}
    def rows(split, count):
        for repetition in range(count):
            for row in _feature_rows(f"{split}-{repetition}-", split):
                consumed[split].append(row["id"])
                # Arbitrary text cannot be copied into reports or checkpoints.
                yield {**row, "question": "DO_NOT_PERSIST_CORPUS_TEXT"}
    output = tmp_path / "model.pt"
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        report = train_calibrator_rows(rows("train", 7), rows("validation", 2), output, epochs=2)
    finally:
        torch.set_num_threads(previous_threads)
    assert report["train_samples"] == len(consumed["train"]) == 21
    assert report["validation"]["samples"] == len(consumed["validation"]) == 6
    assert len(set(consumed["train"])) == 21
    assert report["input_kind"] == "in_memory_stream"
    assert "train_sha256" not in report and "validation_sha256" not in report
    assert len(report["train_feature_sha256"]) == 64
    assert set(path.name for path in tmp_path.iterdir()) == {"model.pt", "model.pt.report.json"}
    assert "DO_NOT_PERSIST_CORPUS_TEXT" not in json.dumps(report)
    restored = load_calibrator(output)
    assert restored.metadata["input_kind"] == "in_memory_stream"
    assert "DO_NOT_PERSIST_CORPUS_TEXT" not in json.dumps(restored.metadata)


def test_runtime_iterables_preserve_validation_and_leakage_checks(tmp_path):
    train = _feature_rows("train", "train")
    validation = _feature_rows("validation", "validation")
    validation[0]["group_id"] = train[0]["group_id"]
    with pytest.raises(ValueError, match="group_id overlap"):
        train_calibrator_rows(iter(train), iter(validation), tmp_path / "bad.pt", epochs=1)
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match="No feature rows"):
        train_calibrator_rows(iter(()), iter(validation), tmp_path / "bad.pt", epochs=1)
    with pytest.raises(ValueError, match="Expected split train"):
        train_calibrator_rows(iter(validation), iter(train), tmp_path / "bad.pt", epochs=1)


def test_singleton_partial_loss_equals_cross_entropy_in_value_and_gradient():
    from torch.nn import functional as F
    from rag.train_calibrator import partial_label_loss
    values = [[1.4, .1, -.8], [-.3, 2.5, .7], [.2, -.6, 1.1]]
    logits = torch.tensor(values, dtype=torch.float64, requires_grad=True)
    reference = torch.tensor(values, dtype=torch.float64, requires_grad=True)
    targets = torch.tensor([0, 1, 2])
    allowed = F.one_hot(targets, 3).bool()
    actual, expected = partial_label_loss(logits, allowed), F.cross_entropy(reference, targets)
    assert actual.item() == pytest.approx(expected.item(), abs=1e-12)
    assert torch.allclose(torch.autograd.grad(actual, logits)[0], torch.autograd.grad(expected, reference)[0], atol=1e-12)
    weights = torch.tensor([1., .25, 0.], dtype=torch.float64)
    weighted = partial_label_loss(logits, allowed, weights)
    expected_weighted = (F.cross_entropy(reference, targets, reduction="none") * weights).sum() / weights.sum()
    assert weighted.item() == pytest.approx(expected_weighted.item(), abs=1e-12)


def test_partial_contradiction_unknown_target_uses_marginal_not_invented_subtype():
    from rag.train_calibrator import partial_label_loss
    allowed = torch.tensor([[False, True, True]])
    logits = torch.tensor([[.2, .3, .5]], dtype=torch.float64).log().requires_grad_()
    loss = partial_label_loss(logits, allowed)
    assert loss.item() == pytest.approx(-math.log(.8), abs=1e-12)
    assert torch.allclose(torch.autograd.grad(loss, logits)[0], torch.tensor([[.2, -.075, -.125]], dtype=torch.float64), atol=1e-12)
    swapped = torch.tensor([[.2, .7, .1]], dtype=torch.float64).log()
    assert partial_label_loss(swapped, allowed).item() == pytest.approx(loss.item(), abs=1e-12)
    zero_weight = partial_label_loss(logits, allowed, torch.zeros(1, dtype=torch.float64))
    assert zero_weight.item() == 0.


def test_partial_evaluation_primary_metrics_use_only_positive_weight_singletons():
    from rag.train_calibrator import _evaluate
    class FixedModel(torch.nn.Module):
        def forward(self, features):
            return torch.tensor([[3., 0., 0.], [0., 3., 0.], [0., 3., 0.], [0., 0., 3.]])
    targets = torch.tensor([0, 1, 2, 1])
    allowed = torch.tensor([[True, False, False], [False, True, False],
                            [False, False, True], [False, True, True]])
    report = _evaluate(FixedModel(), torch.zeros(4, 16), targets, allowed=allowed,
                       weights=torch.tensor([1., 1., 0., .5]))
    assert report["samples"] == 4 and report["fully_labeled_samples"] == 2
    assert report["partial_labeled_samples"] == 1
    assert report["accuracy"] == 1.
    assert report["allowed_set_accuracy"] == 1.  # Incorrect zero-weight row is not supervised.
    assert report["confusion_matrix"] == [[1, 0, 0], [0, 1, 0], [0, 0, 0]]
    assert report["macro_f1"] == pytest.approx(2 / 3)


def test_all_partial_validation_does_not_present_three_class_accuracy_as_known():
    from rag.train_calibrator import _evaluate
    class FixedModel(torch.nn.Module):
        def forward(self, features):
            return torch.tensor([[0., 3., 0.], [0., 0., 3.]])
    report = _evaluate(FixedModel(), torch.zeros(2, 16), torch.tensor([1, 1]),
                       allowed=torch.tensor([[False, True, True], [False, True, True]]))
    assert report["accuracy"] is None and report["macro_f1"] is None
    assert report["fully_labeled_samples"] == 0 and report["partial_labeled_samples"] == 2
    assert report["confusion_matrix"] == [[0, 0, 0], [0, 0, 0], [0, 0, 0]]


def test_zero_weight_only_evaluation_does_not_invent_allowed_set_accuracy():
    from rag.train_calibrator import _evaluate
    class FixedModel(torch.nn.Module):
        def forward(self, features):
            return torch.tensor([[3., 0., 0.]])
    report = _evaluate(FixedModel(), torch.zeros(1, 16), torch.tensor([1]),
                       allowed=torch.tensor([[False, True, True]]), weights=torch.zeros(1))
    assert report["fully_labeled_samples"] == report["partial_labeled_samples"] == 0
    assert report["accuracy"] is None and report["allowed_set_accuracy"] is None
