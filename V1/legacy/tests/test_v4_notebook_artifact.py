import ast
import importlib.util
import json
from pathlib import Path
import sys
import zipfile


ROOT = Path(__file__).resolve().parents[1]


def notebook_generator():
    spec = importlib.util.spec_from_file_location("notebook_generator_checks", ROOT / "tools/update_v4_notebook.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_generated_v4_notebook_is_idempotent_and_preserves_legacy_resume(tmp_path):
    spec = importlib.util.spec_from_file_location("notebook_update_fixture", ROOT / "tools/update_v4_notebook.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    (tmp_path / "v4").mkdir()
    target = tmp_path / "v4/Train.ipynb"
    target.write_bytes((ROOT / "v4/Train.ipynb").read_bytes())
    tool.ROOT = tmp_path
    tool.update()
    first = target.read_bytes()
    tool.update()
    assert target.read_bytes() == first
    notebook = json.loads(first)
    source = next("".join(cell["source"]) for cell in notebook["cells"]
                  if cell.get("id") == "559d0dbe48db")
    assignments = [node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Assign)]
    value = next(node.value for node in assignments
                 if any(isinstance(name, ast.Name) and name.id == "CALIBRATOR_RESUME" for name in node.targets))
    assert ast.literal_eval(value) == "auto"


def test_generated_notebook_reports_heldout_test_and_supervision_roles(tmp_path):
    tool = notebook_generator()
    (tmp_path / "v4").mkdir()
    target = tmp_path / "v4/Train.ipynb"
    target.write_bytes((ROOT / "v4/Train.ipynb").read_bytes())
    tool.ROOT = tmp_path
    tool.update()
    notebook = json.loads(target.read_text(encoding="utf-8"))
    source = {cell.get("id"): "".join(cell["source"]) for cell in notebook["cells"]}
    assert "rag_report.get('test')" in source["rag-summary"]
    assert "supervision_counts" in source["rag-summary"] and "task_roles" in source["rag-summary"]
    assert "dataset_cohort_normalization" in source["rag-summary"]
    assert "marginal NLL" in source["rag-training-note"]
    assert "13 kayna" not in "\n".join(source.values())
    assert all(cell.get("execution_count") is None and not cell.get("outputs")
               for cell in notebook["cells"] if cell["cell_type"] == "code")


def test_generated_web_command_reuses_training_scoring_stack(tmp_path):
    tool = notebook_generator()
    settings = ast.parse(tool.SETTINGS)
    value = next(node.value for node in ast.walk(settings) if isinstance(node, ast.Assign)
                 and any(isinstance(name, ast.Name) and name.id == "RAG_RUN_WEB_EXAMPLE" for name in node.targets))
    assert ast.literal_eval(value) is False
    namespace = {"sys": sys, "PROJECT_ROOT": tmp_path, "RAG_WEB_SEARCH": "duckduckgo",
                 "RAG_WEB_QUESTION": "Question", "RAG_WEB_ANSWER": "Existing answer",
                 "RAG_BASE_MODEL": "same-base", "RAG_BASE_REVISION": "base-commit",
                 "RAG_OUTPUT_MODEL": tmp_path / "evidence_mlp.pt", "RAG_WEB_OUTPUT": tmp_path / "web.json",
                 "DEVICE": "cpu", "RAG_MODEL_CACHE_DIR": tmp_path / "model-cache",
                 "RAG_NLI_MODEL": "same-nli", "RAG_NLI_REVISION": "nli-commit",
                 "RAG_USE_DENSE": True, "RAG_USE_RERANKER": True, "RAG_SEARXNG_URL": None}
    functions = [node for node in ast.parse(tool.WEB_EXAMPLE).body if isinstance(node, ast.FunctionDef)]
    exec(compile(ast.Module(body=functions, type_ignores=[]), "generated:web", "exec"), namespace)
    command = namespace["build_rag_web_command"]()
    assert command[command.index("--action") + 1] == "verify"
    for option, expected in (("--search", "duckduckgo"), ("--halludet-checkpoint", "same-base"),
                             ("--base-revision", "base-commit"), ("--nli-model", "same-nli"),
                             ("--nli-revision", "nli-commit"), ("--calibrator", str(tmp_path / "evidence_mlp.pt"))):
        assert command[command.index(option) + 1] == expected
    assert "--dense" in command and "--rerank" in command


def test_generated_web_example_does_nothing_until_enabled(monkeypatch):
    tool = notebook_generator()
    calls = []
    monkeypatch.setattr("subprocess.run", lambda *args, **kwargs: calls.append(args))
    exec(compile(tool.WEB_EXAMPLE, "generated:web", "exec"),
         {"TRAINING_WORKFLOW": "rag", "RAG_RUN_WEB_EXAMPLE": False})
    assert not calls


def test_notebook_mirror_and_code_bundle_match_current_sources():
    assert (ROOT / "Train-v4.ipynb").read_bytes() == (ROOT / "v4/Train.ipynb").read_bytes()
    assert json.loads((ROOT / "configs/rag_sources.json").read_text(encoding="utf-8")) == json.loads(
        (ROOT / "v4/rag_sources.json").read_text(encoding="utf-8"))
    with zipfile.ZipFile(ROOT / "v4/rag_runtime.zip") as archive:
        assert {name for name in archive.namelist() if name.endswith(".py")} == {
            "rag/" + path.name for path in (ROOT / "rag").glob("*.py")}
        for path in (ROOT / "rag").glob("*.py"):
            assert archive.read("rag/" + path.name) == path.read_bytes()
