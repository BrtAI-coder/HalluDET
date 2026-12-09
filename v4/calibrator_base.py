"""Load the frozen encoder and heads from a V4 checkpoint or the Hub."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

from .checkpoints import FORMAT, checkpoint_directory, load_training_checkpoint


DEFAULT_BASE_MODEL = "bertug1911/HalluDET"
_MODEL_FILES = {"heads.safetensors", "encoder/config.json", "tokenizer/tokenizer_config.json"}


def _hub_checkpoint(repo_id, revision, cache_dir):
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.constants import HF_HUB_CACHE

    info = HfApi().model_info(repo_id, revision=revision)
    commit = info.sha
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError(f"Hugging Face model sürümü doğrulanamadı: {repo_id}")
    names = {item.rfilename for item in info.siblings or ()}
    manifests = sorted(name for name in names if PurePosixPath(name).name == "manifest.json")
    if "manifest.json" in manifests:
        manifest_name = "manifest.json"
    else:
        complete = [name for name in manifests if all(
            (PurePosixPath(name).parent / required).as_posix() in names for required in _MODEL_FILES)]
        if len(complete) != 1:
            scope = f"{repo_id}@{revision or 'main'} ({commit})"
            if len(complete) > 1:
                raise ValueError(f"{scope} birden fazla checkpoint içeriyor. Tek bir checkpoint klasörünü yerel yol olarak seçin.")
            visible = ", ".join(sorted(names)[:8]) or "dosya yok"
            raise FileNotFoundError(f"{scope} içinde V4 model checkpoint'i bulunamadı. "
                                    "manifest.json, heads.safetensors, encoder/ ve tokenizer/ aynı klasörde olmalı. "
                                    f"Görünen dosyalar: {visible}")
        manifest_name = complete[0]

    # A regular snapshot may use symlinks to the Hub blob store. local_dir
    # materializes regular files so the checkpoint verifier can enforce that
    # model files reside within the checkpoint directory on Windows and Linux.
    repo_key = hashlib.sha256(repo_id.encode()).hexdigest()[:20]
    snapshot = Path(cache_dir or HF_HUB_CACHE).expanduser().resolve() / "halludet-checkpoints" / repo_key / commit
    manifest_path = Path(hf_hub_download(repo_id, manifest_name, revision=commit, local_dir=snapshot))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != FORMAT or manifest.get("complete") is not True:
        raise ValueError(f"Hugging Face checkpoint manifesti geçersiz: {manifest_name}")
    files = manifest.get("files")
    if not isinstance(files, dict) or not _MODEL_FILES <= files.keys():
        raise ValueError(f"Hugging Face checkpoint dosya listesi eksik: {manifest_name}")
    folder = PurePosixPath(manifest_name).parent
    downloads = []
    for name in files:
        if name == "training_state.pt":
            continue
        path = PurePosixPath(name)
        allowed = (name in {"heads.safetensors", "calibrators.safetensors"}
                   or (len(path.parts) >= 2 and path.parts[0] in {"encoder", "tokenizer"}))
        if not allowed or ".." in path.parts or "\\" in name or ":" in name or path.as_posix() != name:
            raise ValueError(f"Hugging Face checkpoint dosya yolu geçersiz: {name}")
        downloads.append((folder / path).as_posix())
    missing = sorted(set(downloads) - names)
    if missing:
        raise FileNotFoundError(f"{repo_id}@{commit} içinde checkpoint dosyaları eksik: {', '.join(missing)}")
    for hub_name in downloads:
        hf_hub_download(repo_id, hub_name, revision=commit, local_dir=snapshot)
    return manifest_path.parent, commit


def load_base_checkpoint(source=DEFAULT_BASE_MODEL, *, revision=None, cache_dir=None, device="cpu"):
    """Return inference weights, saved settings and a verified base identity."""
    source = str(source)
    path = Path(source).expanduser()
    if path.exists():
        path = path.resolve()
        source = str(path)
        revision = None
        if path.is_dir() and not (path / "manifest.json").is_file() and not (path / "latest.json").is_file():
            path = checkpoint_directory(path)
    elif path.is_absolute() or source.startswith((".", "~")) or "\\" in source or source.endswith(".json"):
        raise FileNotFoundError(f"Yerel model yolu bulunamadı: {source}")
    else:
        path, revision = _hub_checkpoint(source, revision, cache_dir)

    loaded = load_training_checkpoint(path, device=device, inference_only=True)
    manifest_path = loaded["path"] / "manifest.json"
    loaded.update(base_id=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                  base_source=source, base_revision=revision)
    return loaded
