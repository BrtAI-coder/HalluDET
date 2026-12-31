"""Check every desktop provider choice without loading large models."""
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import worker
from service import CUSTOM_MODEL, DEFAULT_NLI, MODELS, NLI_MODELS
from web_verifier import ollama_runtime, onnx_nli, planner, providers


class FakeTransformer:
    def __init__(self, name, **kwargs):
        self.model_name = planner.MODELS.get(name, name)
        self.resolved_revision = kwargs.get("revision")
        self.options = kwargs


class FakeOllama:
    def __init__(self, name, **kwargs):
        self.model_name = name
        self.resolved_revision = None


class FakeJudge:
    def __init__(self, generator):
        self.generator = generator
        self.model_name = generator.model_name
        self.resolved_revision = generator.resolved_revision


class FakeOnnx:
    def __init__(self, model_dir, *, model_name):
        self.model_dir = model_dir
        self.model_name = model_name
        self.resolved_revision = "onnx-revision"


def test_every_model_choice_and_custom_ids(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=lambda _: None))
    monkeypatch.setattr(worker, "seed_hf_cache", lambda *_: "cached-revision")
    monkeypatch.setattr(worker, "ernie_cache", lambda cache: cache / "ernie")
    monkeypatch.setattr(planner, "TransformersGenerator", FakeTransformer)
    monkeypatch.setattr(providers, "TransformersNLI", FakeTransformer)
    monkeypatch.setattr(ollama_runtime, "OllamaGenerator", FakeOllama)
    monkeypatch.setattr(ollama_runtime, "GenerativeNLI", FakeJudge)
    monkeypatch.setattr(onnx_nli, "ONNXNLI", FakeOnnx)
    job = {"model": MODELS[0], "device": "auto", "cache_dir": str(tmp_path),
           "planner_ollama": "custom:planner", "nli_ollama": "custom:judge"}
    expected = ["transformers_nli"] * 3 + ["onnxruntime", "ollama"] + ["transformers_llm"] * 3 + ["ollama"]
    for choice, backend in zip(NLI_MODELS, expected, strict=True):
        verifier, meta = worker.build_verifier(dict(job, nli_model=choice))
        assert meta["nli_backend"] == backend
        expected_name = job["nli_ollama"] if choice == CUSTOM_MODEL else planner.MODELS.get(choice, choice)
        assert meta["nli"] == expected_name
        if choice == MODELS[0]:
            assert verifier.nli.generator is verifier.planner.generator

    for choice in MODELS:
        verifier, meta = worker.build_verifier(dict(job, model=choice, nli_model=DEFAULT_NLI))
        assert meta["planner_backend"] == ("ollama" if choice == CUSTOM_MODEL else "transformers")
        assert meta["planner"] == (job["planner_ollama"] if choice == CUSTOM_MODEL else planner.MODELS[choice])

    verifier, meta = worker.build_verifier(dict(job, model=CUSTOM_MODEL, nli_model=CUSTOM_MODEL,
                                                nli_ollama=job["planner_ollama"]))
    assert verifier.nli.generator is verifier.planner.generator
    assert meta["nli"] == job["planner_ollama"]


def test_cache_uses_complete_local_snapshot(monkeypatch, tmp_path):
    name = "example/model"
    folder = "models--example--model"
    incomplete = tmp_path / "incomplete" / folder / "snapshots" / "partial"
    complete = tmp_path / "complete" / folder / "snapshots" / "ready"
    for snapshot in (incomplete, complete):
        snapshot.mkdir(parents=True)
        (snapshot / "config.json").write_text("{}", encoding="utf-8")
    (complete / "model.safetensors").write_bytes(b"weights")
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setattr(worker, "known_caches", lambda: iter((incomplete.parents[2], complete.parents[2])))
    assert worker.seed_hf_cache(cache, name) == "ready"
    assert (cache / folder / "snapshots" / "ready" / "model.safetensors").read_bytes() == b"weights"
