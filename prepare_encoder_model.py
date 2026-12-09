"""Download the pinned multilingual mmBERT encoder for offline long-context training."""
import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

from detector_support import atomic_write_json

MODEL_ID = "jhu-clsp/mmBERT-small"
REVISION = "abc32620dd4f6ab06f5fbe905dc25f310618e09f"
DEFAULT_DESTINATION = "models/multilingual-mmbert-small"
# Published LFS hashes plus hashes of the small files from this immutable release.
FILES = {
    "config.json": (1187, "3b0eea47c4734682370b66dbd73d655f1100387f683d7c69015f33aa1bac1be9"),
    "tokenizer.json": (17525329, "197d4cc5406ee12cc50c8b5511f2393cc32d9db321545979ce041c1199178356"),
    "tokenizer_config.json": (46440, "ea349495764b24570b4560fe2e4a557e5c0a47e6bce782c2409b1d6445cf8633"),
    "special_tokens_map.json": (636, "baec30ea10906f16adb8c18af7a34023002c1746542612b8b41c9f09e1351351"),
    "pytorch_model.bin": (563633326, "be7c9ce2af947fb5bb17a3bc919552f898c5ef4164bf0a7190cf25a0f98f85b6"),
    "README.md": (29646, "a56c26f251c188a1c0b783fcddb461e78f754b61ee948975fafbb2b77c863353"),
}


def _sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _validate_destination(folder):
    """Never replace another encoder/checkpoint when a destination is reused."""
    provenance = folder / "source.json"
    if provenance.exists():
        source = json.loads(provenance.read_text(encoding="utf-8"))
        if source.get("model_id") != MODEL_ID or source.get("revision") != REVISION:
            raise ValueError("Output folder belongs to a different encoder; choose a new --output-dir")
    elif (folder / "config.json").exists() and _sha256(folder / "config.json") != FILES["config.json"][1]:
        raise ValueError("Output folder contains a different encoder config; choose a new --output-dir")


def _download(name, target, expected_size, expected_hash):
    if target.exists() and target.stat().st_size == expected_size and _sha256(target) == expected_hash:
        return
    url = f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{name}"
    temporary = target.with_suffix(target.suffix + ".partial")
    print(f"[ENCODER] Downloading {name}", flush=True)
    digest, count = hashlib.sha256(), 0
    with urllib.request.urlopen(url, timeout=60) as response, temporary.open("wb") as handle:
        while chunk := response.read(4 * 1024 * 1024):
            handle.write(chunk)
            digest.update(chunk)
            previous = count
            count += len(chunk)
            if count // (128 * 1024 * 1024) != previous // (128 * 1024 * 1024):
                print(f"[ENCODER] {name}: {count / 1024**2:.0f} MiB", flush=True)
    if count != expected_size or digest.hexdigest() != expected_hash:
        raise ValueError(f"Downloaded encoder file failed size/SHA256 verification: {name}")
    temporary.replace(target)


def prepare(destination=DEFAULT_DESTINATION):
    folder = Path(destination)
    folder.mkdir(parents=True, exist_ok=True)
    _validate_destination(folder)
    files = {}
    for name, (size, checksum) in FILES.items():
        _download(name, folder / name, size, checksum)
        files[name] = {"sha256": checksum, "bytes": size}
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "modernbert" or config.get("max_position_embeddings", 0) < 1024:
        raise ValueError("Downloaded encoder does not provide the required native 1024-token context")
    report = {"model_id": MODEL_ID, "revision": REVISION, "license": "MIT",
              "native_max_position_embeddings": config["max_position_embeddings"], "files": files}
    atomic_write_json(folder / "source.json", report)
    print(f"[ENCODER] Ready: {folder.resolve()}", flush=True)
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=DEFAULT_DESTINATION)
    prepare(parser.parse_args().output_dir)
