"""Build the flat V4 distribution's deterministic, code-only RAG archive."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


FORMAT = "halludet-rag-code-bundle-v1"


def build_bundle(project_root, output=None):
    project_root = Path(project_root).expanduser().resolve()
    source_root = project_root / "rag"
    files = sorted(source_root.glob("*.py"))
    if not files or not (source_root / "__init__.py").is_file():
        raise FileNotFoundError(f"RAG package source is missing: {source_root}")
    output = Path(output).expanduser().resolve() if output else project_root / "v4" / "rag_runtime.zip"
    output.parent.mkdir(parents=True, exist_ok=True)
    payloads = {"rag/" + path.name: path.read_bytes() for path in files}
    manifest = {"format": FORMAT, "files": {name: hashlib.sha256(data).hexdigest()
                for name, data in payloads.items()}}
    payloads["rag/_bundle_manifest.json"] = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode("utf-8")
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, data in sorted(payloads.items()):
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    return {"archive": str(output), "python_files": len(files), "bytes": output.stat().st_size,
            "sha256": hashlib.sha256(output.read_bytes()).hexdigest()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    result = build_bundle(args.project_root, args.output)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
