import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_inference_notebook_has_editable_model_and_no_training_path():
    notebook = json.loads((ROOT / "Verify.ipynb").read_text(encoding="utf-8"))
    codes = {c["id"]: "".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"}
    for code in codes.values(): ast.parse(code)
    settings = ast.parse(codes["settings"])
    assert ast.literal_eval(settings.body[0].value) == "qwen3.5-2b"
    assert all(name in codes["settings"] for name in ("qwen3.5-2b", "qwen3-1.7b", "qwen3.5-0.8b"))
    assert "make_verifier" in codes["load"] and "verifier.verify" in codes["verify"]
    assert not any("train.py" in code or "--calibrator" in code or "--halludet-checkpoint" in code for code in codes.values())


def test_v2_has_no_old_model_or_training_module():
    names = {p.name for p in (ROOT / "web_verifier").glob("*.py")}
    assert not names & {"halludet_bridge.py", "calibrator.py", "train_calibrator.py", "train_remote.py", "trainer.py"}
