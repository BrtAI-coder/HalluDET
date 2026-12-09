import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

import llm_hall_v1 as app
import token_calibrator as tokens
from detector_support import assert_training_partition, source_group_key
from training_configuration import load_run_config, load_model_bundle, write_model_bundle


def test_config_resolves_paths_relative_to_its_directory(tmp_path):
    folder = tmp_path / "configs"
    folder.mkdir()
    path = folder / "train.json"
    path.write_text(json.dumps({"train_target": "both", "train_csv": "../data/train.csv", "token_epochs": 7}))
    config = load_run_config(path)
    assert config["train_csv"] == str((tmp_path / "data/train.csv").resolve())
    assert config["token_epochs"] == 7


@pytest.mark.parametrize("value", [{"train_targte": "both"}, {"train_target": "all"},
    {"token_epochs": True}, {"no_hidden_states": "false"}])
def test_invalid_run_config_rejected(tmp_path, value):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        load_run_config(path)


def test_bundle_detects_changed_models_and_keeps_relative_paths(tmp_path):
    answer, token, bundle = [tmp_path / name for name in ("answer.json", "token.json", "bundle.json")]
    answer.write_text('{}')
    token.write_text('{}')
    write_model_bundle(bundle, answer, token)
    assert json.loads(bundle.read_text())["models"]["answer"]["path"] == "answer.json"
    assert load_model_bundle(bundle) == {"answer": str(answer), "token": str(token)}
    token.write_text('{"changed":true}')
    with pytest.raises(ValueError, match="uyuşmuyor"):
        load_model_bundle(bundle)


@pytest.mark.parametrize("split", ["test", "validation", "evaluation", "dev"])
def test_training_partition_guard(split):
    with pytest.raises(ValueError, match="eğitim bölümü değil"):
        assert_training_partition([{"split": "train"}, {"split": split}])
    assert_training_partition([{}, {"split": "train"}, {"split": "training"}])


def test_shared_source_group_for_different_questions():
    a = {"dataset": "RAGTruth", "source_id": "42", "question": "first"}
    b = dict(a, question="second")
    assert source_group_key(a) == source_group_key(b)
    assert source_group_key({"group_id": "same_translation", "dataset": "en"}) == source_group_key({"group_id": "same_translation", "dataset": "tr"})


def test_token_reader_refuses_official_test_split(tmp_path):
    row = {"split": "test", "token_records": [{"index": 0, "token_id": 1, "features": {"nll": 1.}, "label": 1}]}
    path = tmp_path / "tokens.jsonl"
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="eğitim bölümü değil"):
        tokens.read_token_data(path)


def test_joint_training_config_cli_and_manifest(tmp_path):
    answers = tmp_path / "answers.csv"
    with answers.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=['question', 'label', 'NLL_avg', 'split', 'source_id'])
        writer.writeheader()
        writer.writerows({'question': f'q{i}', 'label': i % 2, 'NLL_avg': .1 + i % 2,
                          'split': 'train', 'source_id': i // 2} for i in range(12))
    example = tmp_path / 'tokens.jsonl'
    token_rows = [
        {"question": f"token-q{i}", "token_records": [
            {"index": j, "token_id": j + 1, "features": {"nll": .3 + 2.4 * j}, "label": j}
            for j in range(2)
        ], "entity_spans": [{"start": j, "end": j + 1, "label": j} for j in range(2)]}
        for i in range(12)
    ]
    example.write_text(''.join(json.dumps(row) + '\n' for row in token_rows), encoding='utf-8')
    config = tmp_path / "joint.json"
    config.write_text(json.dumps({"mode": "T", "train_target": "both", "train_csv": "answers.csv",
                                 "token_train_data": str(example), "calibrator": "output/answer.json",
                                 "token_calibrator": "output/token.json", "output_dir": "output",
                                 "model_bundle": "output/bundle.json", "epochs": 3, "token_epochs": 3}))
    run = subprocess.run([sys.executable, str(Path(app.__file__).resolve()), '--config', str(config)],
                         cwd=tmp_path, capture_output=True, text=True, encoding='utf-8',
                         env=dict(os.environ, PYTHONUTF8='1'), timeout=90)
    assert run.returncode == 0, run.stdout + run.stderr
    paths = load_model_bundle(tmp_path / "output/bundle.json")
    assert json.loads(Path(paths['answer']).read_text())["type"] == "logistic_regression"
    assert tokens.load_token_calibrator(paths['token'])["type"] == "token_linear_probe"
    assert "source_id" not in json.loads(Path(paths['answer']).read_text())["features"]


def test_use_bundle_requires_both_calibrators(monkeypatch, tmp_path):
    answer, token, bundle = [tmp_path / name for name in ("a.json", "t.json", "bundle.json")]
    answer.write_text('{}')
    token.write_text('{}')
    write_model_bundle(bundle, answer, token)
    for name in ('MODE', 'USE_SCORING', 'TRAIN_CSV_PATH', 'CALIBRATOR_SAVE_PATH', 'USE_MODEL_NAME',
                 'USE_MODEL_REVISION', 'CALIBRATOR_EPOCHS', 'TOKEN_CALIBRATOR_PATH', 'TOKEN_HIDDEN_LAYER'):
        monkeypatch.setattr(app, name, getattr(app, name))
    captured = []
    monkeypatch.setattr(app, 'use_mode', lambda require_token_calibrator: captured.append(require_token_calibrator))
    app.main(['--mode', 'U', '--scoring', 'F', '--model-bundle', str(bundle)])
    assert captured == [True]
    assert app.USE_SCORING == 'C'
    assert app.CALIBRATOR_SAVE_PATH == str(answer)
    assert app.TOKEN_CALIBRATOR_PATH == str(token)


def test_result_has_independent_answer_and_token_scores():
    analysis = {"answer": "example", "sample_answers": [], "signals": {}, "hidden_state_info": {},
                "token_scores": [{"index": 0, "hallucination_score": .1}, {"index": 1, "hallucination_score": .8}],
                "token_score_summary": {"mean": .45, "max": .8}}
    report = {"probability": .65, "hallucination_percent": 65., "risk_level": "yüksek"}
    result = app.build_result_output("q", analysis, report, "model", "calibrator", "a.json", "t.json")
    assert result["answer_hallucination_score"] == result["hallucination_probability"] == .65
    assert [token["hallucination_score"] for token in result["token_scores"]] == [.1, .8]
    assert result["calibrator"] == "a.json" and result["token_calibrator"] == "t.json"
