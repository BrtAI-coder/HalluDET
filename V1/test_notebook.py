"""V1 defaults to the preserved five-head model; V2 owns new web inference."""
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def test_v1_notebook_defaults_to_encoder_and_has_no_combined_rag_training():
    notebook = json.loads((ROOT / "Train.ipynb").read_text(encoding="utf-8"))
    settings = next(c for c in notebook["cells"] if c["id"] == "legacy-workflow")
    tree = ast.parse("".join(settings["source"]))
    assert ast.literal_eval(tree.body[0].value) == "encoder"
    text = "\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code")
    assert "build_rag_training_command" not in text
    # Archived compatibility files may be listed in the embedded manifest;
    # the notebook must never call their launcher.
    assert "str(PROJECT_ROOT / 'rag_runtime.py')" not in text
    assert "PROJECT_ROOT / 'outputs'" in text


def test_v1_manifest_verifies_without_scanning_legacy_archive():
    from verify_files import verify_project
    result = verify_project(ROOT, verbose=False)
    assert not result["unexpected_dirs"] and not result["invalid"]
