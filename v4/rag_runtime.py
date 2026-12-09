"""Standalone flat-folder RAG launcher; corpus data is read only at runtime.

check validates the source configuration without network or model imports.
train and verify forward options to the bundled RAG package. The code archive
is imported directly; it is never extracted into a dataset/cache directory.
"""
import argparse
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import zipfile


sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
BUNDLE_FORMAT = "halludet-rag-code-bundle-v1"


def _origin_is_bundled(module, archive):
    origin = getattr(getattr(module, "__spec__", None), "origin", None) or getattr(module, "__file__", None)
    prefix = str(archive).replace("\\", "/").casefold() + "/"
    return isinstance(origin, str) and origin.replace("\\", "/").casefold().startswith(prefix)


def _verify_archive(archive):
    with zipfile.ZipFile(archive) as bundle:
        names = bundle.namelist()
        if len(names) != len(set(names)) or "rag/__init__.py" not in names:
            raise ValueError("RAG code archive has duplicate files or no package entry point")
        if any(name != "rag/_bundle_manifest.json" and
               re.fullmatch(r"rag/[A-Za-z_][A-Za-z_0-9]*\.py", name) is None for name in names):
            raise ValueError("RAG archive must contain only flat Python package source and its manifest")
        if any((item.external_attr >> 16) & 0o170000 == 0o120000 for item in bundle.infolist()):
            raise ValueError("RAG code archive must not contain symbolic links")
        manifest = json.loads(bundle.read("rag/_bundle_manifest.json").decode("utf-8"))
        files = manifest.get("files")
        if (manifest.get("format") != BUNDLE_FORMAT or not isinstance(files, dict)
                or set(files) != set(names) - {"rag/_bundle_manifest.json"}):
            raise ValueError("RAG code archive manifest is incompatible")
        for name, digest in files.items():
            if not isinstance(digest, str) or hashlib.sha256(bundle.read(name)).hexdigest() != digest:
                raise ValueError(f"RAG source checksum mismatch: {name}")


def activate_bundle(root=None):
    """Select this uploaded bundle and reject stale notebook module state."""
    root = Path(root or ROOT).expanduser().resolve()
    archive = root / "rag_runtime.zip"
    if not archive.is_file():
        raise FileNotFoundError(f"Upload the complete V4 package; missing code archive: {archive}")
    _verify_archive(archive)
    archive_sha256 = hashlib.sha256(archive.read_bytes()).hexdigest()
    conflicts = [name for name, module in sys.modules.items() if
                 (name == "rag" or name.startswith("rag.")) and module is not None
                 and not _origin_is_bundled(module, archive)]
    if conflicts:
        raise RuntimeError("Another RAG package is already imported. Restart the notebook kernel before using the V4 bundle. "
                           + ", ".join(sorted(conflicts)[:4]))
    previous = sys.modules.get("rag")
    if previous is not None and getattr(previous, "_halludet_bundle_sha256", None) != archive_sha256:
        raise RuntimeError("The RAG archive changed after import. Restart the notebook kernel before using the updated V4 bundle.")
    archive_path = str(archive)
    if archive_path in sys.path:
        sys.path.remove(archive_path)
    sys.path.insert(0, archive_path)
    # The bridge uses the uploaded flat V4 sources beside this launcher.
    os.environ["HALLUDET_V4_ROOT"] = str(root)
    importlib.invalidate_caches()
    package = importlib.import_module("rag")
    if not _origin_is_bundled(package, archive):
        raise RuntimeError("The uploaded RAG code archive was not selected")
    package._halludet_bundle_sha256 = archive_sha256
    return root


def _prepare_model_runtime(root):
    path = root / "runtime.py"
    if not path.is_file():
        raise FileNotFoundError(f"Upload the complete V4 package; missing runtime policy: {path}")
    name = "_halludet_v4_rag_launch_runtime"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.prepare_environment()
    return module.configure_runtime()


def main(argv=None, *, root=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action", choices=("check", "train", "verify"), default="check")
    args, forwarded = parser.parse_known_args(argv)
    if forwarded[:1] == ["--"]:
        forwarded = forwarded[1:]
    selected_root = activate_bundle(root)
    if args.action == "check":
        options = argparse.ArgumentParser(description="Check RAG sources without downloading data")
        options.add_argument("--config", default=str(selected_root / "rag_sources.json"))
        options.add_argument("--first-n", type=int, default=None)
        settings = options.parse_args(forwarded)
        report = importlib.import_module("rag.runtime_data").check_config(settings.config, settings.first_n)
        print(json.dumps(report, ensure_ascii=True, indent=2))
        return report
    _prepare_model_runtime(selected_root)
    if args.action == "train":
        if not any(value == "--config" or value.startswith("--config=") for value in forwarded):
            forwarded = ["--config", str(selected_root / "rag_sources.json"), *forwarded]
        return importlib.import_module("rag.train_remote").main(forwarded)
    return importlib.import_module("rag.__main__").main(["verify", *forwarded])


if __name__ == "__main__":
    main()
