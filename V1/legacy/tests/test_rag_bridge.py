from types import SimpleNamespace
from pathlib import Path

import pytest
import torch

from rag import halludet_bridge


def test_bridge_uses_frozen_existing_model_and_saved_window_settings(tmp_path, monkeypatch):
    model = torch.nn.Linear(2, 2)
    model.train()
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    settings = dict(max_length=512, stride=44, max_question_tokens=100,
                    windows_per_forward=2, threshold=.6)
    calls = []
    def load(path, **kwargs):
        calls.append((path, kwargs))
        return {"model": model, "tokenizer": "tokenizer", "settings": settings}
    def predict(loaded_model, tokenizer, question, answer, **kwargs):
        assert loaded_model is model and not model.training
        assert not any(parameter.requires_grad for parameter in model.parameters())
        assert tokenizer == "tokenizer"
        assert kwargs == dict(max_length=512, stride=44, max_question_tokens=100,
                              batch_size=2, device="cpu", threshold=.6)
        return {"answer_head_probabilities": [.1] * 5, "token_scores": [],
                "question": question, "answer": answer}
    monkeypatch.setattr(halludet_bridge, "_v4_modules", lambda: (
        SimpleNamespace(load_training_checkpoint=load), SimpleNamespace(predict_record=predict), SimpleNamespace()))
    bridge = halludet_bridge.HalluDETBridge(tmp_path, device="cpu")
    result = bridge.predict("Soru", "Cevap")
    assert result["answer_head_probabilities"] == [.1] * 5
    assert calls == [(tmp_path, {"device": "cpu", "inference_only": True})]


def test_bridge_uses_verified_hub_loader_only_for_explicit_repo_id(tmp_path, monkeypatch):
    model = torch.nn.Linear(2, 2)
    settings = dict(max_length=1024, stride=96, max_question_tokens=None,
                    windows_per_forward=4, threshold=.5)
    calls = []
    def hub_load(source, **kwargs):
        calls.append((source, kwargs))
        return {"model": model, "tokenizer": object(), "settings": settings, "path": tmp_path,
                "base_revision": "a" * 40}
    monkeypatch.setattr(halludet_bridge, "_v4_modules", lambda: (
        SimpleNamespace(load_training_checkpoint=lambda *a, **k: pytest.fail("Hub source used local loader")),
        SimpleNamespace(predict_record=lambda *a, **k: {"ok": True}),
        SimpleNamespace(load_base_checkpoint=hub_load)))
    bridge = halludet_bridge.HalluDETBridge("bertug1911/HalluDET", device="cpu",
        revision="a" * 40, cache_dir=str(tmp_path / "weights"))
    assert calls == [("bertug1911/HalluDET", {"revision": "a" * 40,
        "cache_dir": str(tmp_path / "weights"), "device": "cpu"})]
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    assert bridge.loaded["base_revision"] == "a" * 40


def test_missing_explicit_local_path_never_attempts_hub(monkeypatch, tmp_path):
    monkeypatch.setattr(halludet_bridge, "_v4_modules", lambda: pytest.fail("Missing local source must fail before loading"))
    with pytest.raises(FileNotFoundError, match="Local HalluDET"):
        halludet_bridge.HalluDETBridge(tmp_path / "missing", device="cpu")


def test_portable_v4_root_override_works_when_package_lives_in_zip(tmp_path, monkeypatch):
    source = tmp_path / "portable"
    source.mkdir()
    (source / "halludet.py").write_text("# portable source fixture\n", encoding="utf-8")
    monkeypatch.setenv("HALLUDET_V4_ROOT", str(source))
    monkeypatch.setattr(halludet_bridge, "__file__", str(tmp_path / "rag_runtime.zip" / "rag" / "halludet_bridge.py"))
    assert halludet_bridge._v4_source_path() == (source / "halludet.py").resolve()
    monkeypatch.setenv("HALLUDET_V4_ROOT", str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError, match="Existing V4 source"):
        halludet_bridge._v4_source_path()
