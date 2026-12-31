"""Check the complete flat v4 upload using only Python's standard library."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re


FORMAT = "halludet-flat-manifest-v1"
SPECIAL_VALIDATION = {"Train.ipynb": "notebook-v4-structure", "testv1.ipynb": "notebook-v4-structure",
                      "package_manifest.json": "embedded-manifest-equality"}


class VerificationError(ValueError):
    def __init__(self, report):
        self.report = report
        details = []
        if report["missing"]:
            details.append("Eksik dosyalar: " + ", ".join(report["missing"]))
        details.extend(f"Geçersiz dosya {name}: {reason}" for name, reason in report["invalid"].items())
        if report["unexpected_files"]:
            details.append("Beklenmeyen dosyalar: " + ", ".join(report["unexpected_files"]))
        if report["unexpected_dirs"]:
            details.append("Alt klasör bulunmamalı: " + ", ".join(report["unexpected_dirs"]))
        super().__init__("Dosya doğrulaması başarısız.\n" + "\n".join(details))


def _validate_manifest(manifest):
    if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
        raise ValueError("Paket manifestosu desteklenmiyor.")
    names, digests = manifest.get("expected_names"), manifest.get("files")
    if (not isinstance(names, list) or not names or not all(isinstance(name, str) for name in names)
            or len(names) != len(set(names))
            or manifest.get("file_count") != len(names) or not isinstance(digests, dict)):
        raise ValueError("Manifestodaki dosya listesi/sayısı geçersiz.")
    if any(not isinstance(name, str) or not name or name in (".", "..")
           or any(char in name for char in "/\\:") for name in names):
        raise ValueError("Manifesto yalnız düz dosya adları içermeli.")
    special = {name: rule for name, rule in SPECIAL_VALIDATION.items() if name in names}
    if manifest.get("validation") != special or set(digests) != set(names) - special.keys():
        raise ValueError("Manifestoda her dosya için doğrulama yöntemi gerekli.")
    if any(not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None
           for value in digests.values()):
        raise ValueError("Manifestodaki SHA256 değeri geçersiz.")
    return names, digests


def _notebook_structure(path):
    notebook = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(notebook, dict) or notebook.get("nbformat") != 4:
        raise ValueError("Geçerli bir sürüm 4 notebook değil.")
    cells = notebook.get("cells")
    if not isinstance(cells, list) or not cells or not isinstance(notebook.get("metadata"), dict):
        raise ValueError("Notebook hücreleri veya metadata eksik.")
    ids = []
    for number, cell in enumerate(cells, 1):
        if not isinstance(cell, dict) or cell.get("cell_type") not in ("code", "markdown", "raw"):
            raise ValueError(f"Geçersiz notebook hücresi: {number}")
        source = cell.get("source")
        if isinstance(source, list) and all(isinstance(line, str) for line in source):
            source = "".join(source)
        if not isinstance(source, str):
            raise ValueError(f"Hücre metni eksik: {number}")
        if cell.get("id"):
            ids.append(cell["id"])
        if cell["cell_type"] == "code":
            # The shipped notebook has a %pip line. Parse Python without
            # executing cells; saved parameter edits and outputs remain valid.
            source = "\n".join("pass" if line.lstrip().startswith(("%", "!")) else line
                               for line in source.splitlines())
            ast.parse(source, filename=f"{path.name}:hücre-{number}")
    if len(ids) != len(set(ids)):
        raise ValueError("Notebook hücre kimlikleri yineleniyor.")


def verify_project(root, expected_manifest=None, *, verbose=True, allowed_extra_dirs=()):
    """Verify every expected file; raise with names of missing/corrupt files.

    The notebook passes its embedded manifest as the trust reference. Direct
    CLI use reads the local manifest. Payload files use SHA256; the editable
    notebook uses JSON/Python structure and the manifest uses exact equality.
    """
    root = Path(root).expanduser().resolve()
    manifest_path = root / "package_manifest.json"
    if expected_manifest is None:
        expected_manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    names, digests = _validate_manifest(expected_manifest)
    report = {"root": str(root), "total": len(names), "recognized": 0, "verified": 0,
              "missing": [], "invalid": {}, "unexpected_files": [], "unexpected_dirs": []}
    for name in names:
        path = root / name
        if not path.is_file():
            report["missing"].append(name)
            continue
        report["recognized"] += 1
        try:
            if path.is_symlink() or path.resolve().parent != root:
                raise ValueError("Dosya proje dışına yönleniyor.")
            if not path.stat().st_size:
                raise ValueError("Dosya boş.")
            if name in digests:
                if hashlib.sha256(path.read_bytes()).hexdigest() != digests[name]:
                    raise ValueError("SHA256 uyuşmuyor; doğru dosyayı tekrar yükleyin.")
            elif name in ("Train.ipynb", "testv1.ipynb"):
                _notebook_structure(path)
            elif json.loads(path.read_text(encoding="utf-8-sig")) != expected_manifest:
                raise ValueError("Paket manifestosu notebook'taki beklenen listeyle uyuşmuyor.")
        except (OSError, ValueError, TypeError, SyntaxError) as exc:
            report["invalid"][name] = str(exc)
        else:
            report["verified"] += 1
    if root.is_dir():
        # Jupyter may create hidden editor bookkeeping automatically. It is
        # outside the source distribution and never used as a project module.
        for path in root.iterdir():
            if path.name.startswith("."):
                continue
            # Python/pytest can leave generated bytecode after local checks.
            # It is not a payload directory and is never bundled for upload.
            if path.is_dir() and path.name == "__pycache__":
                continue
            if path.is_dir():
                if path.name not in ("legacy", "outputs") and path.name not in allowed_extra_dirs:
                    report["unexpected_dirs"].append(path.name)
            elif path.name not in names:
                report["unexpected_files"].append(path.name)
    report["unexpected_files"].sort()
    report["unexpected_dirs"].sort()
    if verbose:
        print(f"[DOSYALAR] {report['recognized']}/{report['total']} dosya tanındı.", flush=True)
        print(f"[DOĞRULAMA] {report['verified']}/{report['total']} dosya doğrulandı.", flush=True)
    if (report["missing"] or report["invalid"] or report["unexpected_files"] or report["unexpected_dirs"]):
        raise VerificationError(report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", default=str(Path(__file__).resolve().parent))
    arguments = parser.parse_args(argv)
    try:
        verify_project(arguments.directory)
    except (OSError, ValueError) as exc:
        parser.exit(1, str(exc) + "\n")


if __name__ == "__main__":
    main()
