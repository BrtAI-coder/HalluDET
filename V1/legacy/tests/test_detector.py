import csv
import json
import math
import random
from types import SimpleNamespace

import pytest
import torch

import llm_hall_v1 as app
from detector_support import atomic_write_json, probability_metrics, read_training_csv, split_validation


@pytest.fixture(autouse=True)
def configuration(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "DEVICE", "cpu")
    monkeypatch.setattr(app, "CALIBRATOR_EPOCHS", 35)
    monkeypatch.setattr(app, "TRAIN_CSV_PATH", str(tmp_path / "data.csv"))
    monkeypatch.setattr(app, "CALIBRATOR_SAVE_PATH", str(tmp_path / "calibrator.json"))
    monkeypatch.setattr(app, "TRAIN_FEATURES_EXPORT_PATH", str(tmp_path / "features.csv"))
    monkeypatch.setattr(app, "SIGNAL_REPORT_PATH", str(tmp_path / "report.csv"))
    monkeypatch.setattr(app, "USE_LOG_PATH", str(tmp_path / "log.csv"))
    monkeypatch.setattr(app, "CSV_DELIMITER", None)
    monkeypatch.setattr(app, "max_positions", None)
    monkeypatch.setattr(app, "model_hidden_size", None)
    monkeypatch.setattr(app, "model_revision", None)
    monkeypatch.setattr(app, "loaded_model_name", None)
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def write_csv(rows, fields=None):
    with open(app.TRAIN_CSV_PATH, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fitted():
    return app.fit_calibrator([{"x": -2}, {"x": -1}, {"x": 1}, {"x": 2}], [0, 0, 1, 1], verbose=False)


def test_csv_train_save_load_predict_roundtrip():
    write_csv([{"question": f"q{i}", "label": i % 2, "custom": (-1)**(i+1) * (i+1),
                "NLL_avg": i % 2 + .1, "unused": ""} for i in range(24)])
    result = app.train_calibrator_from_csv()
    loaded = app.load_calibrator()
    assert loaded == result
    assert "unused" not in loaded["features"]
    assert result["validation"]["probability_metrics"]["brier_score"] >= 0
    low = app.estimate_hallucination_percent({"custom": -10, "NLL_avg": .1}, 100, loaded)
    high = app.estimate_hallucination_percent({"custom": 10, "NLL_avg": 1.1}, 100, loaded)
    assert high["probability"] > low["probability"]
    assert low["hidden_state_used"] is False


def test_custom_label_never_becomes_feature(monkeypatch):
    monkeypatch.setattr(app, "CSV_LABEL_COLUMN", "my_target")
    monkeypatch.setattr(app, "CSV_VOCAB_COLUMN", "dictionary")
    columns = ["my_target", "dictionary", "question", "x"]
    assert app.detect_numeric_feature_columns(columns, [{"my_target": 1, "dictionary": 123, "question": "123", "x": 2}]) == ["x"]


def test_numeric_discovery_ignores_unlabelled_rows():
    write_csv([{"label": 0, "x": 1, "orphan": ""}, {"label": 1, "x": 2, "orphan": ""},
               {"label": "", "x": 3, "orphan": 5}])
    assert "orphan" not in app.train_calibrator_from_csv()["features"]


@pytest.mark.parametrize("content", ["label,x,x\n0,1,2\n", "label,x\n0,1,2\n", "label,x\n0\n", "label,\n0,1\n"])
def test_csv_rejects_silent_data_corruption(tmp_path, content):
    path = tmp_path / "bad.csv"
    path.write_text(content)
    with pytest.raises(ValueError):
        read_training_csv(path, ",")


def test_group_split_no_question_leakage():
    labels = [0, 1] * 10
    keys = [f"question{i // 2}" for i in range(20)]
    train, val = split_validation(labels, keys, .2, 42)
    assert set(keys[i] for i in train).isdisjoint(keys[i] for i in val)
    assert {labels[i] for i in train} == {labels[i] for i in val} == {0, 1}
    assert (train, val) == split_validation(labels, keys, .2, 42)


def test_stratified_split_keeps_rare_class():
    labels = [0] * 98 + [1, 1]
    train, val = split_validation(labels, list(range(100)), .15, 42)
    assert sum(labels[i] for i in val) == sum(labels[i] for i in train) == 1
    assert split_validation([0, 1], ["same", "same"], .2, 42) is None


def test_masking_prevents_derived_signal_leak_and_keeps_hidden_block():
    names = ["avg_ent", "group:token_uncertainty", "hidden_state_proj:0", "hidden_state_proj:1"]
    base = torch.ones(10, 4)
    rng = random.Random(12)
    for _ in range(30):
        mask = app.random_availability_mask(base, names, rng)
        assert torch.all(mask[:, 2] == mask[:, 3])
        assert torch.all(mask[:, 1] <= mask[:, 0])
        assert torch.all(mask.sum(1) > 0)
        row = app.randomly_mask_feature_dict(dict.fromkeys(names, 1.0), names, 1, rng)
        assert row["group:token_uncertainty"] is None
        assert (row["hidden_state_proj:0"] is None) == (row["hidden_state_proj:1"] is None)


def test_mask_does_not_invent_missing_features():
    names = ["x", "hidden_state_proj:0", "hidden_state_proj:1"]
    base = torch.tensor([[1., 0, 0], [0, 1, 1]])
    mask = app.random_availability_mask(base, names, random.Random(1))
    assert torch.all(mask <= base)


def test_training_is_reproducible_and_missing_differs_from_zero():
    model = fitted()
    assert fitted() == model
    assert app.predict_calibrator({"x": 2}, model) > app.predict_calibrator({"x": -2}, model)
    model["mask_weights"] = [1.]
    _, _, availability = app.calibrator_terms({"x": 0}, model)
    assert availability["x"] is True
    assert app.predict_calibrator({"x": 0}, model) != app.predict_calibrator({}, model)


@pytest.mark.parametrize("labels", [[0, 2], [1, 1]])
def test_invalid_training_labels(labels):
    with pytest.raises(ValueError):
        app.fit_calibrator([{"x": 1}, {"x": 2}], labels)


def test_empty_training_row_and_overflow_rejected():
    with pytest.raises(ValueError):
        app.fit_calibrator([{"x": 1}, {}], [0, 1])
    with pytest.raises(ValueError):
        app.fit_calibrator([{"x": 1e308}, {"x": -1e308}], [0, 1])


@pytest.mark.parametrize("field,value", [("weights", [float("nan")]), ("means", [float("inf")]),
    ("stds", [0]), ("bias", "1"), ("clip", -2), ("features", [[]]), ("mask_weights", [True])])
def test_corrupt_calibrator_rejected(field, value):
    model = fitted()
    model[field] = value
    with open(app.CALIBRATOR_SAVE_PATH, "w") as handle:
        json.dump(model, handle)
    with pytest.raises(ValueError):
        app.load_calibrator()


def test_atomic_save_preserves_previous_on_bad_data(tmp_path):
    path = tmp_path / "model.json"
    atomic_write_json(path, {"previous": True})
    with pytest.raises(ValueError):
        atomic_write_json(path, {"bad": float("nan")})
    assert json.loads(path.read_text()) == {"previous": True}


def test_projection_is_reproducible_and_finite():
    a = app.create_hidden_projection(5, 3)
    assert torch.equal(a, app.create_hidden_projection(5, 3))
    with pytest.raises(ValueError):
        app.project_hidden_state([float("inf")] * 5, a)
    with pytest.raises(ValueError):
        app.create_hidden_projection(5, 0)


def test_hidden_csv_optional_rows_and_model_identity():
    write_csv([{"label": i % 2, "x": i, "model": "model-a", "model_revision": "abc",
                "hidden_state": json.dumps([float(i), 2.]) if i % 3 else ""} for i in range(12)])
    result = app.train_calibrator_from_csv()
    loaded = app.load_calibrator()
    assert result == loaded
    assert app.estimate_hallucination_percent({"x": 1}, 100, loaded)["hidden_state_used"] is False
    with pytest.raises(ValueError, match="model kimliği"):
        app.estimate_hallucination_percent({"x": 1}, 100, loaded, [1, 2], source_model="model-b", source_revision="abc")
    with pytest.raises(ValueError, match="revision"):
        app.estimate_hallucination_percent({"x": 1}, 100, loaded, [1, 2], source_model="model-a", source_revision="other")
    report = app.estimate_hallucination_percent({"x": 1}, 100, loaded, [1, 2], source_model="model-a", source_revision="abc")
    assert report["hidden_state_used"]


class TinyModel(torch.nn.Module):
    def __init__(self, dropout=0.):
        super().__init__()
        self.dropout = torch.nn.Dropout(dropout)
        self.norm = torch.nn.BatchNorm1d(4)
        self.generation_config = SimpleNamespace(eos_token_id=[7, 6])
        self.calls = []
        self.fail = False
    def forward(self, input_ids, **kwargs):
        self.calls.append((self.training, self.dropout.training, self.norm.training))
        if self.fail:
            raise RuntimeError("forward failure")
        length = input_ids.shape[1]
        logits = self.dropout(torch.arange(length * 8, dtype=torch.float32).reshape(1, length, 8) % 9)
        hidden = torch.arange(length * 4, dtype=torch.float32).reshape(1, length, 4)
        return SimpleNamespace(logits=logits, hidden_states=(hidden,) if kwargs.get("output_hidden_states") else None)
    def generate(self, input_ids, **kwargs):
        return torch.cat([input_ids, torch.tensor([[2, 3, 7]])], 1)


class TinyTokenizer:
    eos_token_id, pad_token_id = 7, 7
    chat_template = None
    def __call__(self, text, **kwargs):
        return {"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.ones(1, 2, dtype=torch.long)}
    def encode(self, text, **kwargs):
        return [1, 2]
    def decode(self, ids, **kwargs):
        return "answer"
    def convert_ids_to_tokens(self, ids):
        return [str(i) for i in ids]


@pytest.fixture
def tiny(monkeypatch):
    model = TinyModel()
    monkeypatch.setattr(app, "model", model)
    monkeypatch.setattr(app, "tokenizer", TinyTokenizer())
    return model


def test_answer_token_logits_and_hidden_alignment(tiny):
    result = app.score_answer([1, 2], [3, 4], include_hidden_state=True)
    output = tiny(torch.tensor([[1, 2, 3, 4]]))
    expected = -output.logits[0, 1:3].log_softmax(-1)[torch.arange(2), torch.tensor([3, 4])].mean().item()
    assert result["signals"]["NLL_avg"] == pytest.approx(expected)
    assert result["hidden_state_vector"] == [10., 11., 12., 13.]
    assert app.trim_generated_ids([2, 6, 3]) == [2]


def test_optional_hidden_and_zero_samples(tiny, monkeypatch):
    monkeypatch.setattr(app, "USE_HIDDEN_STATES", False)
    monkeypatch.setattr(app, "NUM_SAMPLES", 0)
    monkeypatch.setattr(app, "USE_SELF_EVALUATION", False)
    monkeypatch.setattr(app, "load_embedding_model", lambda: pytest.fail("No sample: no embedding model needed"))
    result = app.answer_with_signals("question")
    assert result["hidden_state_vector"] is None
    assert result["sample_answers"] == []
    assert result["signals"]["sample_mean_NLL_avg"] is None
    assert "greedy_sample_similarity" not in result["signals"]


def test_dropout_absent_is_missing_and_states_restored(tiny, monkeypatch):
    assert app.mc_dropout_signals([1], [2])["mutual_info_avg"] is None
    tiny.dropout.p = .5
    tiny.train()
    tiny.norm.eval()
    states = [module.training for module in tiny.modules()]
    result = app.mc_dropout_signals([1, 2], [3, 4])
    assert result["mutual_info_avg"] >= 0
    assert result["mc_prob_std_avg"] > 0
    assert all(call == (False, True, False) for call in tiny.calls)
    assert states == [module.training for module in tiny.modules()]
    tiny.fail = True
    with pytest.raises(RuntimeError):
        app.mc_dropout_signals([1], [2])
    assert states == [module.training for module in tiny.modules()]


def test_context_window_rejects_impossible_budget(tiny, monkeypatch):
    monkeypatch.setattr(app, "max_positions", 3)
    monkeypatch.setattr(app, "MAX_NEW_TOKENS", 3)
    with pytest.raises(ValueError):
        app.tokenize_prompt("hi")


def test_chat_template_no_duplicate_special_tokens(tiny, monkeypatch):
    class ChatTokenizer(TinyTokenizer):
        chat_template = "template"
        def apply_chat_template(self, messages, **kwargs):
            assert kwargs == {"tokenize": False, "add_generation_prompt": True}
            return "formatted"
        def __call__(self, text, **kwargs):
            assert text == "formatted"
            assert kwargs["add_special_tokens"] is False
            return super().__call__(text, **kwargs)
    monkeypatch.setattr(app, "tokenizer", ChatTokenizer())
    assert app.tokenize_prompt("hi")["input_ids"].shape == (1, 2)


def test_self_eval_compares_full_multitoken_labels(tiny, monkeypatch):
    class Labels(TinyTokenizer):
        def encode(self, text, **kwargs):
            if text.strip().lower() == "true":
                return [2, 3]
            if text.strip().lower() == "false":
                return [2, 4]
            return [1]
    monkeypatch.setattr(app, "tokenizer", Labels())
    value = app.self_evaluation("q", "a")
    assert value == pytest.approx(1 / (1 + math.e), rel=1e-5)


def test_text_only_csv_is_trainable(monkeypatch):
    monkeypatch.setattr(app, "semantic_signals", lambda samples, main: {"greedy_sample_similarity": .2 if main == "bad" else .9})
    write_csv([{"label": i % 2, "answer": "bad" if i % 2 else "good", "sample_answers": '["one", "two"]'} for i in range(8)])
    assert "greedy_sample_similarity" in app.train_calibrator_from_csv()["features"]


@pytest.mark.parametrize("value", ['[null]', '[2]', '["broken"'])
def test_bad_sample_json_rejected(value):
    with pytest.raises(ValueError):
        app.parse_sample_answers(value)


def test_auc_ties_and_probability_metrics():
    assert app.roc_auc([.5, .5], [0, 1]) == .5
    assert app.roc_auc([.1, .9], [0, 1]) == 1
    assert app.roc_auc([None, .9], [0, 1]) is None
    metrics = probability_metrics([0., 1.], [0, 1])
    assert metrics["brier_score"] == 0
    assert metrics["f1"] == 1
    with pytest.raises(ValueError):
        app.evaluate_calibrator(fitted(), [{"x": 1}], [0, 1])

def test_feature_report_cannot_be_retrained_silently(monkeypatch):
    app.write_train_features([{"perplexity": 2.}, {"perplexity": 3.}], [0, 1], ["perplexity"], app.TRAIN_FEATURES_EXPORT_PATH)
    monkeypatch.setattr(app, "TRAIN_CSV_PATH", app.TRAIN_FEATURES_EXPORT_PATH)
    monkeypatch.setattr(app, "TRAIN_FEATURES_EXPORT_PATH", None)
    with pytest.raises(ValueError, match="Dönüştürülmüş"):
        app.train_calibrator_from_csv()


def test_training_output_must_not_overwrite_input(monkeypatch):
    write_csv([{"label": 0, "x": 1}, {"label": 1, "x": 2}])
    monkeypatch.setattr(app, "CALIBRATOR_SAVE_PATH", app.TRAIN_CSV_PATH)
    original = open(app.TRAIN_CSV_PATH, encoding="utf-8-sig").read()
    with pytest.raises(ValueError, match="yolları"):
        app.train_calibrator_from_csv()
    assert open(app.TRAIN_CSV_PATH, encoding="utf-8-sig").read() == original


def test_rare_feature_only_in_validation_does_not_crash(monkeypatch):
    labels = [0, 1] * 10
    _, indices = split_validation(labels, [str(i) for i in range(20)], .15, app.SEED)
    write_csv([{"label": label, "question": str(i), "x": i, "rare": 1 if i in indices else ""}
               for i, label in enumerate(labels)])
    result = app.train_calibrator_from_csv()
    assert "rare" in result["features"]
    assert "rare" not in result["validation"]["features"]


def test_logging_provenance_and_existing_delimiter(monkeypatch):
    analysis = {"answer": "hi", "sample_answers": [], "signals": {"avg_ent": 2.}}
    report = app.estimate_hallucination_percent(analysis["signals"], 100)
    app.log_use_result("q1", analysis, report, "model", 100, "formula_collection_only")
    with open(app.USE_LOG_PATH, encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    with open(app.USE_LOG_PATH, "w", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle, delimiter=";").writerows(rows)
    app.log_use_result("q2", analysis, report, "model", 100, "formula_collection_only")
    names, rows = read_training_csv(app.USE_LOG_PATH, ";")
    assert len(rows) == 2
    assert rows[1]["question"] == "q2"
    assert json.loads(rows[0]["signal_pipeline"])["revision"] == 5
    assert app.parse_hidden_state(rows[0]["hidden_state"]) is None


def test_semantic_signals_permutation_and_single_sample(monkeypatch):
    class Embedder:
        def encode(self, texts, **kwargs):
            mapping = {"a": [1., 0.], "b": [.8, .6], "c": [0., 1.]}
            return torch.tensor([mapping[text] for text in texts])
    monkeypatch.setattr(app, "embedding_model", Embedder())
    assert app.semantic_signals(["a", "b", "c"], "a") == app.semantic_signals(["c", "a", "b"], "a")
    result = app.semantic_signals(["a"], "a")
    assert result["dominant_cluster_ratio"] is None
    assert result["semantic_entropy"] is None
    assert result["greedy_sample_similarity"] == 1.


def test_explicit_feature_allowlist(monkeypatch):
    monkeypatch.setattr(app, "CSV_FEATURE_COLUMNS", ["x"])
    assert app.detect_numeric_feature_columns(["label", "x", "y"], [{"label": 1, "x": 2, "y": 3}]) == ["x"]
    monkeypatch.setattr(app, "CSV_FEATURE_COLUMNS", ["label"])
    with pytest.raises(ValueError):
        app.detect_numeric_feature_columns(["label", "x"], [{"label": 1, "x": 2}])

def test_delimiter_handles_quoted_header_and_log_ignores_train_override(tmp_path, monkeypatch):
    path = tmp_path / "quoted.csv"
    path.write_text('label;"signal,with,several,commas"\n0;1\n', encoding="utf-8")
    assert app.detect_delimiter(path) == ";"
    analysis = {"answer": "hi", "sample_answers": [], "signals": {"avg_ent": 2.}}
    report = app.estimate_hallucination_percent(analysis["signals"], 100)
    app.log_use_result("q1", analysis, report, "model", 100, "F")
    monkeypatch.setattr(app, "CSV_DELIMITER", ";")
    app.log_use_result("q2", analysis, report, "model", 100, "F")
    assert len(read_training_csv(app.USE_LOG_PATH, ",")[1]) == 2


def test_mixed_source_profiles_preserved_with_warning():
    profile_a = app.signal_pipeline_config()
    profile_b = dict(profile_a, temperature=1.)
    write_csv([{"label": i % 2, "x": i, "signal_pipeline": json.dumps(profile_a if i % 2 else profile_b)}
               for i in range(8)])
    with pytest.warns(UserWarning, match="birden fazla"):
        result = app.train_calibrator_from_csv()
    assert len(result["signal_pipelines"]) == 2
    assert result["source_pipeline_verified"] is True
