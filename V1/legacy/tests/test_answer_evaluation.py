import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import answer_dataset as data
import llm_hall_v1 as app
from detector_support import UNIFIED_FORMAT
from training_configuration import load_run_config


@pytest.fixture(autouse=True)
def setup(monkeypatch, tmp_path):
    for name, value in {
        "TRAIN_CSV_PATH": str(tmp_path / "train.csv"), "CALIBRATOR_SAVE_PATH": str(tmp_path / "model.json"),
        "TRAIN_FEATURES_EXPORT_PATH": str(tmp_path / "features.csv"), "SIGNAL_REPORT_PATH": str(tmp_path / "signals.csv"),
        "CSV_FEATURE_COLUMNS": None, "CSV_DELIMITER": None, "CALIBRATOR_EPOCHS": 4, "USE_HIDDEN_STATES": False,
    }.items():
        monkeypatch.setattr(app, name, value)
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def write(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def example(i, split="train"):
    return {"__dataset_format": UNIFIED_FORMAT, "split": split, "question": f"{split}-q{i}",
            "answer": "fixed answer", "label": i % 2, "NLL_avg": .1 + i % 2,
            "language": "en" if i % 3 else "de", "group_id": f"{split}-g{i}"}


def test_training_limit_selects_only_training_rows_and_discovers_only_their_features():
    rows = [example(i, "test") for i in range(3)] + [example(i) for i in range(12)]
    rows[-1]["tail_only_feature"] = 999
    write(app.TRAIN_CSV_PATH, rows)
    fitted = app.train_calibrator_from_csv(max_samples=6)
    assert fitted["training_samples"] == 6 and fitted["available_training_samples"] == 12
    assert fitted["label_distribution"] == {"0": 3, "1": 3}
    assert "tail_only_feature" not in fitted["features"]
    assert not set(data.overlap_keys(example(0, "test"))) & set(fitted["training_overlap_keys"])


def test_limit_applied_before_forward(monkeypatch):
    write(app.TRAIN_CSV_PATH, [example(i) for i in range(12)])
    captured = []
    def fake_extract(rows, scorer, folder):
        captured.extend(rows)
        return rows
    monkeypatch.setattr(app, "extract_rows", fake_extract)
    app.train_calibrator_from_csv(max_samples=4, extract_signals=True)
    assert len(captured) == 4


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_invalid_limit_rejected(limit):
    with pytest.raises(ValueError, match="pozitif"):
        app.train_calibrator_from_csv(max_samples=limit)


def test_first_n_budget_counts_valid_labels():
    rows = [dict(example(0), label="unknown"), example(0), example(1), example(2)]
    assert [r["label"] for r in data.select_training_rows(rows, app, 2)] == [0, 1]


def test_heldout_evaluates_formula_and_calibrator_and_saves_language_metrics(tmp_path):
    write(app.TRAIN_CSV_PATH, [example(i) for i in range(12)])
    app.train_calibrator_from_csv()
    test = tmp_path / "test.csv"
    write(test, [example(i, "test") for i in range(10)])
    report_path = tmp_path / "evaluation.json"
    report = data.evaluate(app, test, limit=6, report_path=report_path)
    assert report["samples"] == 6 and report["available_test_samples"] == 10
    assert report["training_overlap_checked"]
    assert set(report["methods"]) == {"C", "F"}
    for method in report["methods"].values():
        assert 0 <= method["overall_score"] <= 100
        assert method["overall_score"] == round(100 * method["macro_f1"], 2)
        assert sum(method["confusion_matrix"].values()) == 6
        assert sum(group["samples"] for group in method["per_language"].values()) == 6
    assert json.loads(report_path.read_text(encoding="utf-8")) == report


def test_evaluation_refuses_training_question_even_with_a_different_source(tmp_path):
    write(app.TRAIN_CSV_PATH, [example(i) for i in range(12)])
    app.train_calibrator_from_csv()
    test = tmp_path / "test.csv"
    write(test, [dict(example(0, "test"), question="train-q0")])
    with pytest.raises(ValueError, match="sızıntısı"):
        data.evaluate(app, test, report_path=tmp_path / "result.json")


def test_evaluation_refuses_train_rows_and_report_input_collision(tmp_path):
    test = tmp_path / "test.csv"
    write(test, [{"split": "train", "label": 0, "NLL_avg": .1}])
    with pytest.raises(ValueError, match="yalnız test"):
        data.evaluate(app, test, scoring="F")
    write(test, [example(0, "test")])
    with pytest.raises(ValueError, match="üzerine"):
        data.evaluate(app, test, scoring="F", report_path=test)


def test_threshold_changes_classification_but_not_auc():
    low = data.metrics(app, [.2, .7, .8, .9], [0, 0, 1, 1], .5)
    high = data.metrics(app, [.2, .7, .8, .9], [0, 0, 1, 1], .75)
    assert low["accuracy"] == .75 and high["accuracy"] == 1
    assert low["auc"] == high["auc"] == 1
    assert high["overall_score"] == 100
    assert data.metrics(app, [.8, .9], [1, 1], .5)["auc"] is None


def test_forward_cache_reuses_answers_and_invalidates_changed_profile(tmp_path):
    calls = []
    def score(prompt, answer, include_hidden_state):
        calls.append((prompt, answer))
        return {"signals": {"NLL_avg": .7}, "hidden_state_vector": None}
    fake = SimpleNamespace(
        USE_MODEL_NAME="tiny", loaded_model_name="tiny", USE_MODEL_REVISION="revision", model_revision="revision",
        USE_HIDDEN_STATES=False, USE_CHAT_TEMPLATE=True, LOW_CONF_PROB=.2, HIDDEN_STATE_POOLING="mean", MAX_NEW_TOKENS=256,
        max_positions=None,
        CSV_QUESTION_COLUMN="question", CSV_ANSWER_COLUMN="answer", model=SimpleNamespace(config=SimpleNamespace(vocab_size=100)),
        tokenize_prompt=lambda prompt: {"input_ids": torch.tensor([[1, 2]])},
        tokenizer=lambda text, **kwargs: {"input_ids": [3, 4]}, score_answer=score, repetition_rate=lambda ids, n: 0.,
    )
    rows = [{"question": "q", "answer": "a", "label": 0}, {"question": "q", "answer": "a", "label": 1}]
    output = data.extract_rows(rows, fake, tmp_path)
    assert len(calls) == 1 and [row["label"] for row in output] == [0, 1]
    assert output[0]["NLL_avg"] == .7
    data.extract_rows(rows, fake, tmp_path)
    assert len(calls) == 1
    fake.LOW_CONF_PROB = .3
    data.extract_rows(rows, fake, tmp_path)
    assert len(calls) == 2


def test_learned_forward_groups_ignore_additional_live_signals():
    model = app.fit_calibrator([{"NLL_avg": .2}, {"NLL_avg": .4}, {"NLL_avg": 2.}, {"NLL_avg": 3.}], [0, 0, 1, 1], verbose=False)
    model.update(answer_signal_profile=data.PROFILE, signal_columns=["NLL_avg"])
    a = app.estimate_hallucination_percent({"NLL_avg": 1.}, 100, model)
    b = app.estimate_hallucination_percent({"NLL_avg": 1., "avg_ent": 999., "self_eval_p_true": .001}, 100, model)
    assert a == b


def test_new_config_fields_resolve_paths_and_validate_limits(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"mode": "E", "test_csv": "test.csv", "signal_cache": "cache", "extract_signals": True,
                                 "max_train_samples": 100, "evaluation_report": "report.json"}))
    parsed = load_run_config(config)
    assert parsed["test_csv"] == str(tmp_path / "test.csv")
    assert parsed["signal_cache"] == str(tmp_path / "cache")
    config.write_text('{"max_train_samples": 0}')
    with pytest.raises(ValueError, match="pozitif"):
        load_run_config(config)


@pytest.mark.parametrize("prompt_size,answer_size,hidden", [(1, 7, False), (3, 9, True), (10, 17, True)])
def test_chunked_forward_matches_full_causal_forward(monkeypatch, prompt_size, answer_size, hidden):
    transformers = pytest.importorskip("transformers")
    with torch.random.fork_rng():
        torch.manual_seed(17)
        model = transformers.GPT2LMHeadModel(transformers.GPT2Config(
            vocab_size=16, n_positions=32, n_embd=8, n_layer=1, n_head=2)).eval()
    monkeypatch.setattr(app, "model", model)
    monkeypatch.setattr(app, "max_positions", 32)
    monkeypatch.setattr(app, "DEVICE", "cpu")
    monkeypatch.setattr(app, "model_hidden_size", 8)
    monkeypatch.setattr(app, "USE_HIDDEN_STATES", hidden)
    monkeypatch.setattr(app, "tokenizer", SimpleNamespace(convert_ids_to_tokens=lambda ids: [str(i) for i in ids]))
    prompt = [1 + i % 14 for i in range(prompt_size)]
    answer = [1 + i % 14 for i in range(answer_size)]
    expected = app.score_answer(prompt, answer, include_hidden_state=hidden)
    actual = data.score_fixed_answer(app, prompt, answer, chunk_tokens=4, max_full_tokens=0)
    assert actual["signals"] == pytest.approx(expected["signals"], rel=1e-5, abs=1e-6)
    if hidden:
        assert actual["hidden_state_vector"] == pytest.approx(expected["hidden_state_vector"], abs=1e-6)
    else:
        assert actual["hidden_state_vector"] is None
