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
    assert len(list((Path(resumed_settings["output_dir"]) / "checkpoints").glob("checkpoint-*"))) == 2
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


def test_network_failure_is_not_silently_skipped_and_leaves_resumable_checkpoint(settings):
    def broken():
        raise ConnectionError("offline fixture")
        yield
    with pytest.raises(ConnectionError, match="offline fixture"):
        train(settings, source_factories={"broken": broken})
    latest = Path(settings["output_dir"]) / "checkpoints/latest.json"
    assert latest.exists()
    saved = load_training_checkpoint(latest)
    assert saved["progress"]["total_examples"] == 0 and saved["progress"]["status"] == "error"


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
