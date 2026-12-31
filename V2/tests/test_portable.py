import json
from pathlib import Path
import shutil
import subprocess
import sys


def test_cli_is_portable_without_v1_or_repository_parent(tmp_path):
    root = Path(__file__).resolve().parents[1]
    upload = tmp_path / "upload"
    upload.mkdir()
    shutil.copyfile(root / "verify.py", upload / "verify.py")
    shutil.copytree(root / "web_verifier", upload / "web_verifier", ignore=shutil.ignore_patterns("__pycache__"))
    result = subprocess.run([sys.executable, str(upload / "verify.py"), "models"], cwd=tmp_path,
                             capture_output=True, text=True, check=True)
    assert len(json.loads(result.stdout)) == 3
    assert not (tmp_path / "V1").exists()
