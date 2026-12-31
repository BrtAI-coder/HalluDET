"""Portable RAG bundle checks; no corpus requests, model loads or training."""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import ModuleType, SimpleNamespace
import zipfile

import pytest


ROOT = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("_test_v4_rag_runtime", ROOT / "rag_runtime.py")
launcher = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(launcher)


def _archive(path, payloads=None):
    if payloads is None:
        source = ROOT.parent / "rag"
        if (ROOT / "rag_runtime.zip").is_file():
            shutil.copyfile(ROOT / "rag_runtime.zip", path)
            return
        payloads = {"rag/" + p.name: p.read_bytes() for p in source.glob("*.py")}
        assert "rag/__init__.py" in payloads, "Build the distribution's RAG archive first"
    manifest = {"format": launcher.BUNDLE_FORMAT,
                "files": {name: hashlib.sha256(body).hexdigest() for name, body in payloads.items()}}
    with zipfile.ZipFile(path, "w") as bundle:
        for name, body in payloads.items():
            bundle.writestr(name, body)
        bundle.writestr("rag/_bundle_manifest.json", json.dumps(manifest))


def test_check_runs_from_isolated_uploaded_folder_without_network_or_parent_repo(tmp_path):
    target = tmp_path / "upload"
    target.mkdir()
    shutil.copyfile(ROOT / "rag_runtime.py", target / "rag_runtime.py")
    _archive(target / "rag_runtime.zip")
    config_path = ROOT / "rag_sources.json"
    if not config_path.is_file():
        config_path = ROOT.parent / "configs" / "rag_sources.json"
    shutil.copyfile(config_path, target / "rag_sources.json")
    snippet = """
import importlib.util, socket, sys
def no_network(*args, **kwargs):
    raise AssertionError('Configuration check attempted a network connection')
socket.create_connection = no_network
spec = importlib.util.spec_from_file_location('launcher', sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
result = module.main(['--action','check','--first-n','1000'])
assert 'torch' not in sys.modules
assert 'transformers' not in sys.modules
assert 'datasets' not in sys.modules
assert result['first_n'] == 1000 and result['persist_dataset'] is False
assert result['test_fraction'] == .05
"""
    result = subprocess.run([sys.executable, "-I", "-B", "-c", snippet, str(target / "rag_runtime.py")],
                            cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["requested_sources"] == 16
    assert report["status"] == "configuration_only"
    assert sorted(p.name for p in target.iterdir()) == ["rag_runtime.py", "rag_runtime.zip", "rag_sources.json"]


def test_bundle_refuses_unrelated_preimported_package(tmp_path, monkeypatch):
    _archive(tmp_path / "rag_runtime.zip", {"rag/__init__.py": b""})
    foreign = ModuleType("rag")
    foreign.__file__ = str(tmp_path / "unrelated" / "rag" / "__init__.py")
    monkeypatch.setitem(sys.modules, "rag", foreign)
    with pytest.raises(RuntimeError, match="Restart the notebook kernel"):
        launcher.activate_bundle(tmp_path)


def test_bundle_rejects_corpus_files(tmp_path):
    path = tmp_path / "rag_runtime.zip"
    _archive(path, {"rag/__init__.py": b"", "rag/data.jsonl": b'{"text":"must not be bundled"}\n'})
    with pytest.raises(ValueError, match="only flat Python"):
        launcher._verify_archive(path)


def test_bundle_refuses_stale_notebook_modules_after_archive_update(tmp_path, monkeypatch):
    _archive(tmp_path / "rag_runtime.zip", {"rag/__init__.py": b""})
    stale = ModuleType("rag")
    stale.__file__ = str(tmp_path / "rag_runtime.zip" / "rag" / "__init__.py")
    stale._halludet_bundle_sha256 = "0" * 64
    monkeypatch.setitem(sys.modules, "rag", stale)
    with pytest.raises(RuntimeError, match="archive changed after import"):
        launcher.activate_bundle(tmp_path)


def test_bundle_rejects_tampered_source(tmp_path):
    path = tmp_path / "rag_runtime.zip"
    with zipfile.ZipFile(path, "w") as bundle:
        bundle.writestr("rag/__init__.py", b"changed source")
        bundle.writestr("rag/_bundle_manifest.json", json.dumps({"format": launcher.BUNDLE_FORMAT,
            "files": {"rag/__init__.py": "0" * 64}}))
    with pytest.raises(ValueError, match="checksum mismatch"):
        launcher._verify_archive(path)


def test_train_and_verify_forward_cli_without_dataset_output_flags(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(launcher, "activate_bundle", lambda root: tmp_path)
    monkeypatch.setattr(launcher, "_prepare_model_runtime", lambda root: calls.append(("runtime", root)))
    monkeypatch.setattr(launcher.importlib, "import_module", lambda name: SimpleNamespace(
        main=lambda argv: calls.append((name, argv)) or "done"))
    assert launcher.main(["--action", "train", "--first-n", "1000", "--output", "model.pt"]) == "done"
    assert calls[-1] == ("rag.train_remote", ["--config", str(tmp_path / "rag_sources.json"),
                                            "--first-n", "1000", "--output", "model.pt"])
    assert launcher.main(["--action", "verify", "--", "--search", "brave", "--answer", "Claim"]) == "done"
    assert calls[-1] == ("rag.__main__", ["verify", "--search", "brave", "--answer", "Claim"])


def test_builder_is_deterministic_and_never_packages_dataset_files(tmp_path):
    builder_path = ROOT.parent / "tools" / "build_v4_rag.py"
    if not builder_path.is_file():
        pytest.skip("Source repository builder is not part of the flat runtime upload")
    spec = importlib.util.spec_from_file_location("_test_bundle_builder", builder_path)
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    project = tmp_path / "project"
    (project / "rag").mkdir(parents=True)
    (project / "rag/__init__.py").write_bytes(b'__version__="test"\n')
    (project / "rag/runtime_data.py").write_bytes(b'pass\n')
    (project / "rag/private_dataset.jsonl").write_bytes(b'do not package')
    first, second = tmp_path / "a.zip", tmp_path / "b.zip"
    a, b = builder.build_bundle(project, first), builder.build_bundle(project, second)
    assert a["sha256"] == b["sha256"] and first.read_bytes() == second.read_bytes()
    with zipfile.ZipFile(first) as bundle:
        assert sorted(bundle.namelist()) == ["rag/__init__.py", "rag/_bundle_manifest.json", "rag/runtime_data.py"]
    launcher._verify_archive(first)
