"""Checkpoint accuracy is bounded, isolated and does not perturb training."""
import random

import numpy as np
import pytest
import torch

from halludet.config import load_config
from halludet.data import group_partition
from halludet.evaluation import evaluate_live
from halludet.trainer import _question_key


def heldout_rows(count):
    rows = []
    for index in range(10000):
        row = {"id": str(index), "dataset": "fixture", "source_id": str(index), "question": f"q-{index}",
               "answer": "x", "answer_label": index % 2, "annotations_complete": True,
               "char_spans": [{"start": 0, "end": 1, "label": 1}] if index % 2 else []}
        if group_partition(row)[0] == "test":
            rows.append(row)
            if len(rows) == count:
                return rows
    raise AssertionError("Not enough fixture test groups")


@pytest.fixture
def live_fixture(monkeypatch):
    import halludet.evaluation as evaluation
    model = torch.nn.Sequential(torch.nn.Linear(1, 1), torch.nn.Dropout(.5))
    model.train()
    model[1].eval()
    model.register_buffer("counter", torch.tensor(0.))
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
    settings = load_config(overrides={"device": "cpu", "shuffle_buffer": 1, "max_length": 32, "stride": 4})
    calls = []

    def predict(model, tokenizer, question, answer, **kwargs):
        assert not any(module.training for module in model.modules())
        calls.append(question)
        random.random()
        np.random.rand()
        torch.rand(1)
        model.counter.add_(1.)
        model.register_buffer("temporary", torch.tensor(9.))
        index = int(question.split("-")[1])
        return {"answer_hallucination_score": .9 if index % 4 in (1, 2) else .1,
                "answer_confidence": .8, "question_truncated": False,
                "token_scores": [{"start": 0, "end": 1, "token_id": 7,
                                  "hallucination_score": .9 if index % 2 else .1, "confidence": .8}]}

    monkeypatch.setattr(evaluation, "predict_record", predict)
    monkeypatch.setattr(evaluation, "encode_record", lambda tokenizer, row, *args:
        [{"token_keys": [(0, 1, 7, 0)], "token_labels": [float(row["answer_label"])]}])
    monkeypatch.setattr(evaluation, "load_training_checkpoint", lambda *args, **kwargs:
                        pytest.fail("Live checkpoint evaluation must not reload a model"))
    return model, settings, calls


def test_exactly_100_rows_accuracy_and_state_preserved(live_fixture):
    model, settings, calls = live_fixture
    rows = heldout_rows(120)
    read = []

    def examples():
        for row in rows:
            read.append(row["id"])
            yield row

    modes = [module.training for module in model.modules()]
    state = {name: value.clone() for name, value in model.state_dict().items()}
    torch_rng, python_rng, numpy_rng = torch.get_rng_state(), random.getstate(), np.random.get_state()
    report = evaluate_live(model, None, settings, examples=examples(), max_samples=100)
    correct = sum(((int(row["id"]) % 4 in (1, 2)) == bool(row["answer_label"])) for row in rows[:100])
    assert report["documents"] == report["requested_documents"] == len(read) == len(calls) == 100
    assert report["shortfall"] == 0 and report["status"] == "complete"
    assert report["answer_accuracy"] == correct / 100
    assert report["answer_accuracy_percent"] == correct
    assert report["token_accuracy"] == 1. and report["token_accuracy_percent"] == 100.
    assert report["per_dataset"]["fixture"]["answer"]["samples"] == 100
    assert modes == [module.training for module in model.modules()]
    assert all(torch.equal(value, model.state_dict()[name]) for name, value in state.items())
    assert "temporary" not in model._buffers
    assert all(torch.equal(parameter.grad, torch.ones_like(parameter)) for parameter in model.parameters())
    assert torch.equal(torch_rng, torch.get_rng_state()) and python_rng == random.getstate()
    after_numpy = np.random.get_state()
    assert numpy_rng[0] == after_numpy[0] and np.array_equal(numpy_rng[1], after_numpy[1]) and numpy_rng[2:] == after_numpy[2:]


@pytest.mark.parametrize("count", [0, 1])
def test_short_or_empty_cohort_reports_actual_denominator(live_fixture, count):
    model, settings, _ = live_fixture
    rows = heldout_rows(1)[:count]
    report = evaluate_live(model, None, settings, examples=rows, max_samples=100)
    assert report["documents"] == count and report["shortfall"] == 100 - count
    assert report["status"] == ("empty" if count == 0 else "insufficient_samples")
    if count == 0:
        assert report["answer_accuracy"] is None and report["token_accuracy"] is None
    else:
        assert report["answer"]["samples"] == 1


def test_training_questions_and_repeated_examples_are_not_scored(live_fixture):
    model, settings, calls = live_fixture
    rows = heldout_rows(4)
    report = evaluate_live(model, None, settings, examples=[rows[0], rows[1], rows[1], rows[2], rows[3]],
        training_question_hashes={_question_key(rows[0])}, max_samples=3)
    assert report["documents"] == 3 and len(calls) == 3
    assert report["excluded_training_question_duplicates"] == 1
    assert report["excluded_repeated_examples"] == 1
    assert rows[0]["id"] not in {sample["id"] for sample in report["sample_ids"]}


def test_rows_outside_test_source_group_are_rejected(live_fixture):
    model, settings, calls = live_fixture
    row = dict(heldout_rows(1)[0])
    for index in range(100):
        row["source_id"] = str(index)
        if group_partition(row)[0] == "train":
            break
    with pytest.raises(ValueError, match="outside the held-out"):
        evaluate_live(model, None, settings, examples=[row], max_samples=1)
    assert not calls


def test_stop_before_first_row_does_not_open_stream(live_fixture):
    model, settings, calls = live_fixture

    def rows():
        pytest.fail("Cancelled evaluation must not read remote data")
        yield

    report = evaluate_live(model, None, settings, examples=rows(), stop_requested=lambda: True)
    assert report["status"] == "cancelled" and report["documents"] == 0 and not calls


def test_network_error_restores_rng_buffers_and_modes(live_fixture):
    model, settings, _ = live_fixture
    modes = [module.training for module in model.modules()]
    rng = torch.get_rng_state()

    def failing():
        yield heldout_rows(1)[0]
        torch.rand(5)
        raise ConnectionError("network fixture")

    with pytest.raises(ConnectionError, match="network fixture"):
        evaluate_live(model, None, settings, examples=failing())
    assert torch.equal(rng, torch.get_rng_state())
    assert modes == [module.training for module in model.modules()]
    assert model.counter.item() == 0 and "temporary" not in model._buffers


def test_live_source_factory_uses_test_partition_and_100_row_limit(live_fixture):
    model, settings, _ = live_fixture
    consumed = []

    def source():
        for index in range(5000):
            consumed.append(index)
            yield {"id": str(index), "dataset": "fixture", "source_id": str(index), "question": f"q-{index}",
                   "answer": "x", "answer_label": index % 2, "annotations_complete": True, "char_spans": []}

    report = evaluate_live(model, None, settings, source_factories={"fixture": source}, max_samples=100)
    assert report["documents"] == 100 and len(consumed) < 2000
    for row in report["sample_ids"]:
        assert group_partition({"dataset": row["dataset"], "source_id": row["id"]})[0] == "test"


def test_explicit_train_diagnostic_uses_only_train_partition(live_fixture):
    model, settings, _ = live_fixture

    def source():
        for index in range(100):
            yield {"id": str(index), "dataset": "fixture", "source_id": str(index), "question": f"q-{index}",
                   "answer": "x", "answer_label": index % 2, "annotations_complete": True, "char_spans": []}

    report = evaluate_live(model, None, settings, source_factories={"fixture": source},
                           split="train", max_samples=15, progress_every=5)
    assert report["documents"] == 15 and report["split"] == "train"
    assert all(group_partition({"dataset": row["dataset"], "source_id": row["id"]})[0] == "train"
               for row in report["sample_ids"])


def test_actual_tiny_encoder_and_token_offset_metrics_without_weight_changes():
    import tokenizers
    import transformers
    from halludet.model import SharedEncoderDetector
    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "Paris": 4, "is": 5, "city": 6}
    backend = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    backend.post_processor = tokenizers.processors.TemplateProcessing(single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1", special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]",
        cls_token="[CLS]", sep_token="[SEP]", model_max_length=64)
    model = SharedEncoderDetector(transformers.BertModel(transformers.BertConfig(vocab_size=7, hidden_size=8,
        intermediate_size=16, num_hidden_layers=1, num_attention_heads=2, max_position_embeddings=64)))
    row = dict(heldout_rows(1)[0], question="what city", answer="Paris is city", answer_label=1,
               char_spans=[{"start": 0, "end": 5, "label": 1}], annotations_complete=True)
    settings = load_config(overrides={"device": "cpu", "max_length": 32, "stride": 4})
    before = {name: value.clone() for name, value in model.state_dict().items()}
    report = evaluate_live(model, tokenizer, settings, examples=[row], max_samples=1)
    assert report["documents"] == 1 and report["token"]["samples"] == 3
    assert 0 <= report["token_accuracy"] <= 1 and 0 <= report["answer_accuracy"] <= 1
    assert all(torch.equal(value, model.state_dict()[name]) for name, value in before.items())
    assert all(parameter.grad is None for parameter in model.parameters())
