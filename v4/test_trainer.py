"""Offline notebook training, interruption and exact committed-step continuation."""
import json
from pathlib import Path

import pytest
import torch

from halludet.config import load_config
from halludet.checkpoints import load_training_checkpoint
from halludet.trainer import train, StopRequest
from halludet.evaluation import evaluate, score


def sources():
    def rows(name):
        for index in range(80):
            yield {"id": f"{name}-{index}", "dataset": name, "source_id": str(index // 2),
                   "question": f"what city {name} {index}", "answer": "Paris is city",
                   "answer_label": index % 2, "char_spans": [{"start": 0, "end": 5, "label": 1}] if index % 2 else [],
                   "annotations_complete": True, "language": "en"}
    return {name: (lambda name=name: rows(name)) for name in ("PsiloQA", "TokenHD", "RAGTruth-TR")}


@pytest.fixture
def settings(tmp_path):
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "what", "city", "Paris", "is"]
    backend = tokenizers.Tokenizer(tokenizers.models.WordLevel(dict(zip(words, range(len(words)))), unk_token="[UNK]"))
    backend.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    backend.post_processor = tokenizers.processors.TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1", special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]",
                                                   cls_token="[CLS]", sep_token="[SEP]", model_max_length=64)
    encoder = transformers.BertModel(transformers.BertConfig(vocab_size=len(words), hidden_size=8, intermediate_size=16,
        num_hidden_layers=1, num_attention_heads=2, max_position_embeddings=64))
    folder = tmp_path / "encoder"
    encoder.save_pretrained(folder, safe_serialization=True)
    tokenizer.save_pretrained(folder)
    return load_config(overrides={"encoder": str(folder), "output_dir": str(tmp_path / "run"),
        "cache_dir": str(tmp_path / "cache"), "hf_cache_dir": str(tmp_path / "hf"), "device": "cpu", "cpu_threads": 1,
        "epochs": 2, "max_train_samples": 24, "max_length": 32, "stride": 4, "weight_warmup_samples": 8,
        "shuffle_buffer": 7, "checkpoint_every_steps": 3, "log_every": 100})


def test_normal_stop_resume_matches_uninterrupted_weights_and_optimizer_steps(settings, monkeypatch):
    full = train(settings, source_factories=sources())
    assert full["status"] == "complete" and full["optimizer_steps"] == 12
    assert full["total_examples"] == 48 and full["training_samples"] == 24
    assert full["progress"]["class_weights"]["warmup_rows"] == 8
    resumed_settings = dict(settings, output_dir=str(Path(settings["output_dir"]).with_name("resumed")))
    stop = StopRequest()
    partial = train(resumed_settings, source_factories=sources(), stop_controller=stop,
                    on_step=lambda progress: setattr(stop, "requested", progress["total_optimizer_steps"] == 3))
    assert partial["status"] == "interrupted" and partial["progress"]["examples_in_epoch"] == 12
    resumed = train(resumed_settings, source_factories=sources())
    assert resumed["status"] == "complete" and resumed["optimizer_steps"] == 12
    a = load_training_checkpoint(full["checkpoint"])
    b = load_training_checkpoint(resumed["checkpoint"])
    for name, value in a["model"].state_dict().items():
        assert torch.equal(value, b["model"].state_dict()[name]), name
    assert len(list((Path(resumed_settings["output_dir"]) / "model_checkpoints").glob("checkpoint-*"))) == 2
    with pytest.raises(ValueError, match="Resume settings changed"):
        train(dict(resumed_settings, max_train_samples=30), source_factories=sources())
    with pytest.raises(ValueError, match="checkpoint var"):
        train(resumed_settings, resume="none", source_factories=sources())
    evaluation = evaluate(dict(resumed_settings, max_test_samples=8), source_factories=sources())
    assert evaluation["documents"] == 8 and evaluation["source_hash_split"]
    result = score(resumed_settings, "what city", "Paris is city")
    assert result["num_heads"] == 5 and result["token_scores"]
    assert 0 <= result["answer_confidence"] <= 1
    monkeypatch.setattr("halludet.evaluation.stream_fingerprint", lambda *args, **kwargs: "different-protocol")
    with pytest.raises(ValueError, match="checkpoint ile"):
        evaluate(resumed_settings, source_factories=sources())


def test_keyboard_interrupt_during_backward_rolls_back_rng_and_cursor(settings, monkeypatch):
    import halludet.trainer as trainer
    original = trainer.documents_backward
    calls = []

    def interrupt_after_backward(*args, **kwargs):
        result = original(*args, **kwargs)
        if not calls:
            calls.append(True)
            raise KeyboardInterrupt
        return result

    monkeypatch.setattr(trainer, "documents_backward", interrupt_after_backward)
    interrupted = train(settings, source_factories=sources())
    assert interrupted["status"] == "interrupted"
    assert interrupted["optimizer_steps"] == interrupted["total_examples"] == 0
    monkeypatch.setattr(trainer, "documents_backward", original)
    resumed = train(settings, source_factories=sources())
    assert resumed["status"] == "complete" and resumed["total_examples"] == 48


def test_calibrators_only_train_resume_and_drive_checkpoint_inference(settings):
    from halludet.calibrator_base import load_base_checkpoint
    from halludet.calibrator_training import train_calibrators
    from halludet.calibrators import Calibrators

    settings = dict(settings, epochs=1, max_train_samples=6, weight_warmup_samples=2,
                    checkpoint_test_samples=3, checkpoint_every_steps=1, gradient_accumulation=2)
    original = train(settings, source_factories=sources())
    base = load_base_checkpoint(original["checkpoint"], device="cpu")
    base_weights = {name: value.clone() for name, value in base["model"].state_dict().items()}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(settings["seed"])
        initial = Calibrators()

    output = Path(settings["output_dir"]).with_name("calibration")
    calibration_settings = dict(settings, output_dir=str(output), calibrator_learning_rate=.001)
    stop = StopRequest()
    partial = train_calibrators(calibration_settings, base=base, source_factories=sources(),
                                stop_controller=stop, on_step=lambda _: setattr(stop, "requested", True))
    assert partial["status"] == "interrupted" and partial["total_examples"] == 2
    assert all(parameter.grad is None and not parameter.requires_grad
               for module in (base["model"].encoder, base["model"].heads) for parameter in module.parameters())

    base = load_base_checkpoint(original["checkpoint"], device="cpu")
    result = train_calibrators(calibration_settings, base=base, source_factories=sources())
    assert result["status"] == "complete" and result["total_examples"] == 6
    assert result["optimizer_steps"] == 3
    assert result["trainable_parameters"] == {"token": 10000, "answer": 10000}
    assert result["last_checkpoint_test"]["documents"] == 3
    assert result["last_checkpoint_test"]["risk_combiner"] == "mlp_calibrator"

    saved = load_training_checkpoint(result["checkpoint"], inference_only=True)
    final = saved["model"].state_dict()
    assert all(torch.equal(value, final[name]) for name, value in base_weights.items())
    for branch in ("token", "answer"):
        assert any(not torch.equal(value, final[f"calibrators.{name}"])
                   for name, value in initial.state_dict().items() if name.startswith(branch + "."))
    prediction = score(calibration_settings, "what city", "Paris is city")
    assert prediction["risk_combiner"] == "mlp_calibrator"
    with torch.inference_mode():
        expected_answer = saved["model"].calibrators.answer(torch.tensor(prediction["answer_head_probabilities"]))
        expected_token = saved["model"].calibrators.token(torch.tensor(prediction["token_scores"][0]["head_probabilities"]))
    assert prediction["answer_hallucination_score"] == pytest.approx(expected_answer.sigmoid().item())
    assert prediction["token_scores"][0]["hallucination_score"] == pytest.approx(expected_token.sigmoid().item())


def test_network_failure_is_not_silently_skipped_and_leaves_resumable_checkpoint(settings):
    def broken():
        raise ConnectionError("offline fixture")
        yield
    with pytest.raises(ConnectionError, match="offline fixture"):
        train(settings, source_factories={"broken": broken})
    latest = Path(settings["output_dir"]) / "model_checkpoints/latest.json"
    assert latest.exists()
    saved = load_training_checkpoint(latest)
    assert saved["progress"]["total_examples"] == 0 and saved["progress"]["status"] == "error"
    evaluation = json.loads((saved["path"] / "evaluation.json").read_text(encoding="utf-8"))
    assert evaluation["status"] == "skipped" and evaluation["reason_code"] == "training_error"
    assert evaluation["answer_accuracy"] is None


def test_interrupt_in_rng_consuming_stream_between_steps_keeps_exact_resume(settings):
    """Network/tokenizer setup randomness must not become training randomness."""
    import random

    interrupt = {"next_read": False}

    def rows():
        for row in sources()["PsiloQA"]():
            torch.rand(3)
            random.random()
            if interrupt["next_read"]:
                interrupt["next_read"] = False
                raise KeyboardInterrupt
            yield row

    config = dict(settings, epochs=1, max_train_samples=12, shuffle_buffer=1,
                  weight_warmup_samples=1)
    full = train(config, source_factories={"PsiloQA": rows})
    resumed_config = dict(config, output_dir=str(Path(config["output_dir"]).with_name("io_interrupt")))
    partial = train(resumed_config, source_factories={"PsiloQA": rows},
                    on_step=lambda p: interrupt.update(next_read=p["total_optimizer_steps"] == 1))
    assert partial["status"] == "interrupted" and partial["total_examples"] == 4
    resumed = train(resumed_config, source_factories={"PsiloQA": rows})
    expected = load_training_checkpoint(full["checkpoint"])["model"].state_dict()
    actual = load_training_checkpoint(resumed["checkpoint"])["model"].state_dict()
    assert all(torch.equal(value, actual[name]) for name, value in expected.items())


def test_every_step_logs_correct_weighted_loss_and_each_checkpoint_has_100_row_report(settings, capsys):
    def wide_source():
        for index in range(1600):
            yield {"id": str(index), "dataset": "fixture", "source_id": str(index),
                   "question": f"what city {index}", "answer": "Paris is city", "answer_label": index % 2,
                   "char_spans": [{"start": 0, "end": 5, "label": 1}] if index % 2 else [],
                   "annotations_complete": True}

    config = dict(settings, epochs=1, max_train_samples=10, checkpoint_every_steps=2,
                  checkpoint_test_samples=100, keep_checkpoints=0, log_every=99,
                  token_loss_weight=2., answer_loss_weight=3.)
    report = train(config, source_factories={"fixture": wide_source})
    output = Path(config["output_dir"])
    losses = [json.loads(line) for line in (output / "loss_history.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["step"] for row in losses] == [1, 2, 3]
    assert [row["examples"] for row in losses] == [4, 4, 2]
    for row in losses:
        assert row["loss"] == pytest.approx(2 * row["token_loss"] + 3 * row["answer_loss"])
    console = capsys.readouterr().out
    assert len([line for line in console.splitlines() if line.startswith("[EĞİTİM]")]) == 3
    assert all(label + "=" in console for label in ("Accuracy", "Precision", "Recall", "Specificity", "F1 Score"))
    assert "cevap doğruluğu=%" not in console
    checkpoints = sorted((output / "model_checkpoints").glob("checkpoint-*"))
    assert len(checkpoints) == 3  # initial, periodic at step 2, final at step 3
    history = [json.loads(line) for line in (output / "checkpoint_history.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(history) == len(checkpoints)
    sample_sets = []
    for folder in checkpoints:
        assert (folder / "encoder" / "config.json").is_file()
        assert (folder / "training_metrics.json").is_file()
        evaluation = json.loads((folder / "evaluation.json").read_text(encoding="utf-8"))
        assert evaluation["documents"] == evaluation["requested_documents"] == 100
        assert evaluation["status"] == "complete" and 0 <= evaluation["answer_accuracy_percent"] <= 100
        assert evaluation["answer_accuracy_percent"] == pytest.approx(100 * evaluation["answer"]["accuracy"])
        expected_metrics = {"accuracy", "precision", "recall", "specificity", "f1"}
        assert expected_metrics <= evaluation["answer"].keys()
        assert expected_metrics <= evaluation["token"].keys()
        sample_sets.append(evaluation["sample_ids"])
        assert load_training_checkpoint(folder)["path"] == folder
    assert sample_sets[0] == sample_sets[1] == sample_sets[2]
    assert report["last_checkpoint_test"]["documents"] == 100


def test_cached_test_examples_are_refilled_if_their_question_appears_in_training(settings, monkeypatch):
    import torch
    from halludet.checkpoint_monitor import CheckpointMonitor, question_key
    from halludet.data import group_partition
    rows = []
    for index in range(100):
        row = {"id": str(index), "dataset": "fixture", "source_id": str(index),
               "question": f"q {index}", "answer": "Paris", "answer_label": 0,
               "char_spans": [], "annotations_complete": True}
        if group_partition(row)[0] == "test":
            rows.append(row)
    settings = dict(settings, checkpoint_test_samples=3, shuffle_buffer=1)
    calls = []

    def examples():
        for row in rows:
            calls.append(row["id"])
            torch.rand(1)
            yield row

    monitor = CheckpointMonitor(settings, source_factories={"fixture": examples})
    monitor._cohort(set(), lambda: False)
    first = list(monitor.examples)
    assert len(first) == 3
    count = len(calls)
    monitor._cohort(set(), lambda: False)
    assert len(calls) == count
    excluded = {question_key(first[0])}
    monitor._cohort(excluded, lambda: False)
    assert len(monitor.examples) == 3
    assert all(question_key(row) not in excluded for row in monitor.examples)
    restored = CheckpointMonitor(settings, source_factories={"fixture": examples})
    assert restored.examples == monitor.examples


def test_legacy_checkpoint_directory_resumes_after_lossless_directory_migration(settings):
    config = dict(settings, epochs=1, max_train_samples=8, checkpoint_test_samples=3, keep_checkpoints=0)
    stop = StopRequest()
    partial = train(config, source_factories=sources(), stop_controller=stop,
                    on_step=lambda p: setattr(stop, "requested", p["total_optimizer_steps"] == 1))
    assert partial["status"] == "interrupted"
    output = Path(config["output_dir"]).resolve()
    modern, legacy = output / "model_checkpoints", output / "checkpoints"
    assert modern.resolve().parent == output and legacy.resolve().parent == output
    modern.rename(legacy)
    old_pointer = (legacy / "latest.json").read_bytes()
    old_name = json.loads(old_pointer)["checkpoint"]
    old_manifest = (legacy / old_name / "manifest.json").read_bytes()
    complete = train(config, source_factories=sources())
    assert complete["status"] == "complete" and complete["total_examples"] == 8
    assert (modern / "latest.json").is_file()
    assert not legacy.exists()
    assert (modern / old_name / "manifest.json").read_bytes() == old_manifest
    assert Path(complete["checkpoint"]).parent == modern
    result = score(config, "what city", "Paris is city")
    assert result["num_heads"] == 5


def test_network_error_after_part_of_next_batch_resumes_without_loss_or_duplicate_training(settings, monkeypatch):
    import halludet.trainer as trainer
    config = dict(settings, epochs=1, max_train_samples=12, weight_warmup_samples=4,
                  shuffle_buffer=1, checkpoint_test_samples=3)
    uninterrupted = train(config, source_factories=sources())
    interrupted_config = dict(config, output_dir=str(Path(config["output_dir"]).with_name("network_resume")))
    original = trainer.get_dataset_iterator
    failed = []

    def flaky(*args, **kwargs):
        stream = original(*args, **kwargs)
        try:
            for index, row in enumerate(stream):
                if index == 6 and not failed:
                    failed.append(True)
                    raise ConnectionError("HTTP JSONL row was interrupted")
                yield row
        finally:
            stream.close()

    monkeypatch.setattr(trainer, "get_dataset_iterator", flaky)
    with pytest.raises(ConnectionError, match="row was interrupted"):
        train(interrupted_config, source_factories=sources())
    checkpoint = load_training_checkpoint(Path(interrupted_config["output_dir"]) / "model_checkpoints")
    assert checkpoint["progress"]["total_examples"] == checkpoint["progress"]["examples_in_epoch"] == 4
    assert checkpoint["progress"]["total_optimizer_steps"] == 1
    resumed = train(interrupted_config, source_factories=sources())
    assert resumed["total_examples"] == 12 and resumed["optimizer_steps"] == 3
    expected = load_training_checkpoint(uninterrupted["checkpoint"])["model"].state_dict()
    actual = load_training_checkpoint(resumed["checkpoint"])["model"].state_dict()
    assert all(torch.equal(value, actual[name]) for name, value in expected.items())
