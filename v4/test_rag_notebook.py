"""The portable notebook must gate RAG data readiness before install or training."""
import ast
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parent


def _notebook():
    return json.loads((ROOT / "Train.ipynb").read_text(encoding="utf-8-sig"))


def _source(identity):
    cells = [cell for cell in _notebook()["cells"] if cell.get("id") == identity]
    assert len(cells) == 1, f"Notebook must contain one {identity} cell"
    return "".join(cells[0]["source"])


def _assignment(identity, name):
    for node in ast.walk(ast.parse(_source(identity))):
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == name for target in node.targets):
            return node.value
    raise AssertionError(f"Missing {name} assignment in {identity}")


def _functions(identity, namespace):
    definitions = [node for node in ast.parse(_source(identity)).body if isinstance(node, ast.FunctionDef)]
    exec(compile(ast.Module(body=definitions, type_ignores=[]), f"notebook:{identity}", "exec"), namespace)
    return namespace


def test_rag_notebook_defaults_have_no_sample_cap_or_parent_config_dependency():
    assert ast.literal_eval(_assignment("rag-settings", "TRAINING_WORKFLOW")) == "rag"
    assert ast.literal_eval(_assignment("rag-settings", "FIRST_N")) is None
    assert ast.literal_eval(_assignment("rag-settings", "RAG_BASE_MODEL")) == "bertug1911/HalluDET"
    config = _assignment("rag-settings", "RAG_DATA_CONFIG")
    assert isinstance(config, ast.BinOp) and isinstance(config.op, ast.Div)
    assert isinstance(config.left, ast.Name) and config.left.id == "PROJECT_ROOT"
    assert ast.literal_eval(config.right) == "rag_sources.json"


def test_source_readiness_precedes_dependencies_and_model_imports():
    cells = _notebook()["cells"]
    positions = {cell.get("id"): index for index, cell in enumerate(cells)}
    installs = [index for index, cell in enumerate(cells)
                if cell["cell_type"] == "code" and "requirements-rag.txt" in "".join(cell["source"])
                and any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                        and node.func.attr == "check_call" for node in ast.walk(ast.parse("".join(cell["source"]))))]
    assert installs and positions["rag-settings"] < positions["rag-readiness"] < min(installs)
    assert positions["rag-readiness"] < positions["rag-training"]
    readiness = ast.parse(_source("rag-readiness"))
    imported = []
    for node in ast.walk(readiness):
        if isinstance(node, ast.Import):
            imported.extend(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module.split(".")[0])
    assert not {"torch", "transformers", "datasets", "sentence_transformers"} & set(imported)
    source = _source("rag-readiness")
    assert "rag_runtime.py" in source and "check" in source


def test_unready_sources_block_training_without_treating_config_as_a_final_dataset():
    namespace = _functions("rag-readiness", {"TRAINING_WORKFLOW": "rag", "RAG_READY": False,
        "RAG_READINESS": {"blockers": ["source conversion pending"], "pending_sources": {"ragtruth_tr": "review"},
                          "final_ready": False}})
    with pytest.raises((RuntimeError, ValueError)):
        namespace["ensure_rag_ready"]()
    namespace["RAG_READY"] = True
    namespace["RAG_READINESS"] = {"blockers": [], "pending_sources": {}, "final_ready": False}
    namespace["ensure_rag_ready"]()


@pytest.mark.parametrize("first_n", [None, 1000])
def test_rag_training_command_uses_bundled_runtime_and_optional_first_n(tmp_path, first_n):
    namespace = {"sys": sys, "Path": Path, "PROJECT_ROOT": tmp_path,
                 "TRAINING_WORKFLOW": "rag", "FIRST_N": first_n,
                 "RAG_DATA_CONFIG": tmp_path / "rag_sources.json",
                 "RAG_BASE_MODEL": "bertug1911/HalluDET", "RAG_BASE_REVISION": None,
                 "RAG_OUTPUT_MODEL": tmp_path / "runs/evidence_mlp.pt",
                 "RAG_EPOCHS": 3, "RAG_LEARNING_RATE": .001, "RAG_BATCH_SIZE": 64,
                 "RAG_DEVICE": "auto", "DEVICE": "cpu", "RAG_READY": True,
                 "RAG_NLI_MODEL": "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli", "RAG_NLI_REVISION": None,
                 "RAG_USE_DENSE": False, "RAG_USE_RERANKER": False, "RAG_MODEL_CACHE_DIR": tmp_path / "model-cache",
                 "SEED": 2026, "RAG_SEED": 2026}
    namespace = _functions("rag-training", namespace)
    command = namespace["build_rag_training_command"]()
    assert command[0] == sys.executable
    assert str(tmp_path / "rag_runtime.py") in command
    assert command[command.index("--action") + 1] == "train"
    assert command[command.index("--config") + 1] == str(tmp_path / "rag_sources.json")
    assert command[command.index("--halludet-checkpoint") + 1] == "bertug1911/HalluDET"
    assert command[command.index("--output") + 1] == str(tmp_path / "runs/evidence_mlp.pt")
    assert "--export-dataset" not in command
    if first_n is None:
        assert "--first-n" not in command
    else:
        assert command[command.index("--first-n") + 1] == str(first_n)


@pytest.mark.parametrize("pending", [False, True])
def test_readiness_uses_blockers_instead_of_final_ready(tmp_path, monkeypatch, pending):
    calls = []
    payload = {"requested_sources": 16, "test_fraction": .05, "validation_fraction": .05,
               "streaming": True, "persist_dataset": False, "final_ready": False,
               "pending_sources": {"ragtruth_tr": "review"} if pending else {},
               "blockers": ["review required"] if pending else []}

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(stdout=json.dumps(payload))

    monkeypatch.setattr("subprocess.run", fake_run)
    namespace = {"sys": sys, "PROJECT_ROOT": tmp_path, "TRAINING_WORKFLOW": "rag",
                 "FIRST_N": None, "RAG_DATA_CONFIG": tmp_path / "rag_sources.json"}
    exec(compile(_source("rag-readiness"), "notebook:readiness", "exec"), namespace)
    assert namespace["RAG_READY"] is (not pending)
    assert len(calls) == 1
    assert calls[0][0][calls[0][0].index("--action") + 1] == "check"
    assert calls[0][1]["capture_output"] and calls[0][1]["text"]


def test_pending_source_guard_runs_before_training_subprocess(monkeypatch):
    calls = []
    monkeypatch.setattr("subprocess.run", lambda *args, **kwargs: calls.append(args))

    def not_ready():
        raise RuntimeError("fixture readiness blocker")

    namespace = {"TRAINING_WORKFLOW": "rag", "ensure_rag_ready": not_ready}
    with pytest.raises(RuntimeError, match="fixture readiness blocker"):
        exec(compile(_source("rag-training"), "notebook:training", "exec"), namespace)
    assert not calls


@pytest.mark.parametrize("workflow", ["encoder", "legacy_calibrator"])
def test_legacy_selection_does_not_launch_rag_training(monkeypatch, workflow):
    calls = []
    monkeypatch.setattr("subprocess.run", lambda *args, **kwargs: calls.append(args))
    exec(compile(_source("rag-training"), "notebook:training", "exec"), {"TRAINING_WORKFLOW": workflow})
    assert not calls


def test_rag_requirements_reuse_compatible_base_runtime():
    text = (ROOT / "requirements-rag.txt").read_text(encoding="utf-8")
    assert "-r requirements.txt" in text
    assert all(name in text for name in ("sentence-transformers", "sentencepiece", "trafilatura"))
