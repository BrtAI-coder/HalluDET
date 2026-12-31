"""Committed-step checkpoints for portable streaming training.

Model files use safetensors. Optimizer and RNG state are a restricted torch
payload loaded with ``weights_only=True``; only load checkpoints you own. A
versioned directory becomes current only after every file has been written and
hashed. This protects the preceding checkpoint if an upload/save is interrupted.
"""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import random
import re
import shutil
import uuid
import warnings

import numpy as np
import torch


FORMAT = "halludet-checkpoint-v1"
CHECKPOINT_DIRECTORY = "model_checkpoints"
LEGACY_CHECKPOINT_DIRECTORY = "checkpoints"


def checkpoint_directory(output_dir, *, for_write=False):
    """Choose a browser-safe save folder, retaining read access to old runs.

    Jupyter reserves API routes ending in ``checkpoints``. New writes always
    use ``model_checkpoints``; an existing legacy latest pointer can still be
    selected for resume. Pointer validity is checked only by resolve_checkpoint.
    This selection never creates, moves, deletes, or hashes checkpoint files.
    """
    output = Path(output_dir).expanduser()
    preferred = output / CHECKPOINT_DIRECTORY
    if for_write or (preferred / "latest.json").is_file():
        return preferred
    legacy = output / LEGACY_CHECKPOINT_DIRECTORY
    if (legacy / "latest.json").is_file():
        return legacy
    return preferred


def migrate_legacy_checkpoint_directory(output_dir):
    """Rename a stopped run's legacy folder without copying or overwriting.

    Call only after training has stopped: an older running process would keep
    writing to its original folder name. Existing preferred folders are never
    merged/replaced. Only the small pointer/manifest is read for validation;
    model tensors are neither loaded nor hashed.
    """
    output = Path(output_dir).expanduser().resolve()
    legacy = output / LEGACY_CHECKPOINT_DIRECTORY
    preferred = output / CHECKPOINT_DIRECTORY
    report = {"old_directory": str(legacy), "new_directory": str(preferred), "path": str(preferred)}
    if preferred.exists() or preferred.is_symlink():
        return {**report, "status": "existing_preferred", "reason": "Preferred directory already exists; no files moved"}
    if legacy.is_symlink():
        raise ValueError("Refusing to migrate a symbolic legacy checkpoint directory")
    if not legacy.exists():
        return {**report, "status": "not_needed"}
    if not legacy.is_dir():
        raise ValueError("Legacy checkpoint path must be a directory")
    if legacy.resolve().parent != output or preferred.resolve().parent != output:
        raise ValueError("Checkpoint migration must stay within direct children of the output directory")
    if not (legacy / "latest.json").is_file():
        raise ValueError("Legacy checkpoint directory has no completed latest.json pointer")
    resolve_checkpoint(legacy, verify=False)
    # Recheck immediately before the same-parent rename. Training must already
    # be stopped; no existing model_checkpoints directory is ever replaced.
    if preferred.exists() or preferred.is_symlink():
        return {**report, "status": "existing_preferred", "reason": "Preferred directory appeared; no files moved"}
    legacy.rename(preferred)
    return {**report, "status": "migrated"}


_NAME = re.compile(r"checkpoint-\d{12}-[0-9a-f]{12}")
# These affect execution/storage, not the selected training examples or target.
# Changing them may change floating-point/dropout behavior, so cross-device
# resume is supported but is not promised to be bit-identical.
RUNTIME_SETTINGS = frozenset({
    "output_dir", "cache_dir", "checkpoint_dir", "checkpoint", "resume",
    "save_every_steps", "save_every_seconds", "checkpoint_steps", "checkpoint_seconds",
    "checkpoint_interval", "keep_last", "keep_checkpoints", "log_every", "log_interval",
    "progress_every", "device", "precision", "cpu_threads", "num_workers", "prefetch",
    "token_cache", "fused_optimizer", "windows_per_forward", "document_batch_size",
    "mode", "report", "max_test_samples", "input_json", "output_json", "question", "answer",
    "checkpoint_every_steps", "checkpoint_test_samples", "hf_cache_dir",
})


def _json_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                      allow_nan=False).encode("utf-8")


def _sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("wb") as handle:
            handle.write(_json_bytes(value))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def capture_rng_state():
    """Use only primitive objects and tensors accepted by weights_only loading."""
    numpy = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": {"algorithm": str(numpy[0]), "keys": numpy[1].tolist(),
                  "position": int(numpy[2]), "has_gauss": int(numpy[3]),
                  "cached_gaussian": float(numpy[4])},
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None,
    }


def restore_rng_state(state):
    """Call after model/optimizer construction and deterministic stream replay."""
    if not isinstance(state, dict) or not {"python", "numpy", "torch_cpu", "torch_cuda"} <= state.keys():
        raise ValueError("Checkpoint RNG state is missing required fields")
    numpy = state["numpy"]
    random.setstate(state["python"])
    np.random.set_state((numpy["algorithm"], np.asarray(numpy["keys"], dtype=np.uint32),
                         numpy["position"], numpy["has_gauss"], numpy["cached_gaussian"]))
    torch.set_rng_state(state["torch_cpu"].cpu())
    saved_cuda = state["torch_cuda"]
    if saved_cuda is not None and torch.cuda.is_initialized():
        if len(saved_cuda) != torch.cuda.device_count():
            raise ValueError("CUDA device count differs from saved RNG state; exact RNG restore is unavailable")
        torch.cuda.set_rng_state_all([value.cpu() for value in saved_cuda])


def validate_resume_settings(saved, expected, allow_changes=()):
    """Reject changed data/optimization settings; execution settings may differ."""
    if expected is None:
        return
    ignored = RUNTIME_SETTINGS | frozenset(allow_changes)
    missing = object()
    changed = sorted(key for key in set(saved) | set(expected)
                     if key not in ignored and saved.get(key, missing) != expected.get(key, missing))
    if changed:
        raise ValueError("Resume settings changed: " + ", ".join(changed)
                         + ". Use the original settings or an explicit weights-only fork.")


def _safe_remove_child(path, root):
    path, root = Path(path), Path(root).resolve()
    if path.is_symlink() or path.parent.resolve() != root or path.resolve().parent != root:
        raise ValueError("Refusing to remove a checkpoint outside its checkpoint directory")
    shutil.rmtree(path)


def _manifest(path, *, verify=True, allow_missing_training_state=False):
    path = Path(path).resolve()
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format") != FORMAT or manifest.get("complete") is not True:
        raise ValueError("Checkpoint is incomplete or has an unsupported format")
    files = manifest.get("files")
    required = {"heads.safetensors", "training_state.pt", "encoder/config.json", "tokenizer/tokenizer_config.json"}
    if "calibrator_architecture" in manifest.get("model", {}):
        required.add("calibrators.safetensors")
    if not isinstance(files, dict) or not required <= files.keys():
        raise ValueError("Checkpoint file manifest is incomplete")
    for name, info in files.items():
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts or "\\" in name:
            raise ValueError("Checkpoint contains an unsafe file path")
        target = path / Path(*relative.parts)
        if allow_missing_training_state and name == "training_state.pt" and not target.exists():
            continue
        if target.is_symlink() or not target.resolve().is_relative_to(path) or not target.is_file():
            raise ValueError(f"Missing or unsafe checkpoint file: {name}")
        if verify and (target.stat().st_size != info["bytes"] or _sha256(target) != info["sha256"]):
            raise ValueError(f"Checkpoint size/SHA256 verification failed: {name}")
    return manifest


def resolve_checkpoint(path, *, verify=True, allow_missing_training_state=False):
    """Accept an explicit checkpoint, its parent directory, or latest.json."""
    path = Path(path).expanduser().resolve()
    if path.is_file():
        if path.name != "latest.json":
            raise ValueError("Checkpoint path must be a directory or latest.json")
        path = path.parent
    if (path / "manifest.json").is_file():
        _manifest(path, verify=verify, allow_missing_training_state=allow_missing_training_state)
        return path
    pointer = json.loads((path / "latest.json").read_text(encoding="utf-8"))
    name = pointer.get("checkpoint")
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise ValueError("Invalid latest checkpoint pointer")
    candidate = path / name
    if candidate.is_symlink() or candidate.resolve().parent != path:
        raise ValueError("Latest checkpoint points outside its checkpoint directory")
    _manifest(candidate, verify=verify, allow_missing_training_state=allow_missing_training_state)
    if pointer.get("manifest_sha256") != _sha256(candidate / "manifest.json"):
        raise ValueError("Latest checkpoint manifest does not match its committed pointer")
    return candidate


def _prune(root, current, keep_last):
    if keep_last == 0:
        return
    owned = []
    for path in root.iterdir():
        if (not path.is_dir() or path.is_symlink() or path.resolve().parent != root
                or not _NAME.fullmatch(path.name)):
            continue
        try:
            manifest = _manifest(path, verify=False)
        except (OSError, ValueError, KeyError, TypeError):
            continue
        owned.append((manifest.get("created_at_utc", ""), path.name, path))
    retained = {value[2] for value in sorted(owned, reverse=True)[:keep_last]} | {current}
    for _, _, path in owned:
        if path not in retained:
            try:
                _safe_remove_child(path, root)
            except OSError as exc:
                warnings.warn(f"Checkpoint saved, but old checkpoint cleanup failed: {exc}")


def save_training_checkpoint(rootdir, model, tokenizer, optimizer, scaler, progress,
                             settings, stream_state=None, *, keep_last=2):
    """Save a fully committed optimizer boundary; caller must not be mid-backward.

    ``progress`` should identify the next unread sample/epoch and the completed
    optimizer steps. Prefetched but untrained samples must not advance it.
    """
    from safetensors.torch import save_file
    if type(keep_last) is not int or keep_last < 0:
        raise ValueError("keep_last must be nonnegative; 0 keeps all checkpoints")
    if not isinstance(progress, dict) or not isinstance(settings, dict):
        raise ValueError("Checkpoint progress and settings must be dictionaries")
    step = progress.get("total_optimizer_steps", progress.get("optimizer_steps", 0))
    if type(step) is not int or step < 0:
        raise ValueError("Checkpoint optimizer step must be a nonnegative integer")
    # Validate JSON metadata before writing large weight/optimizer files.
    _json_bytes({"progress": progress, "settings": settings, "stream_state": stream_state})
    root = Path(rootdir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    identity = uuid.uuid4().hex[:12]
    name = f"checkpoint-{step:012d}-{identity}"
    staging = root / ("." + name + ".partial")
    destination = root / name
    staging.mkdir()
    rng = capture_rng_state()
    try:
        model.encoder.save_pretrained(staging / "encoder", safe_serialization=True)
        tokenizer.save_pretrained(staging / "tokenizer")
        save_file({key: tensor.detach().cpu().contiguous() for key, tensor in model.heads.state_dict().items()},
                  str(staging / "heads.safetensors"))
        model_spec = {"hidden_size": model.hidden_size, "num_heads": model.num_heads,
                      "dropout": model.dropout_rate}
        calibrators = getattr(model, "calibrators", None)
        if calibrators is not None:
            from .calibrators import CALIBRATOR_ARCHITECTURE
            model_spec["calibrator_architecture"] = CALIBRATOR_ARCHITECTURE
            save_file({key: tensor.detach().cpu().contiguous() for key, tensor in calibrators.state_dict().items()},
                      str(staging / "calibrators.safetensors"))
        state = {"format": FORMAT, "optimizer": optimizer.state_dict() if optimizer is not None else None,
                 "scaler": scaler.state_dict() if scaler is not None else None, "rng": rng}
        torch.save(state, staging / "training_state.pt")
        files = {}
        for path in sorted(staging.rglob("*")):
            if path.is_file():
                if path.is_symlink() or not path.resolve().is_relative_to(staging.resolve()):
                    raise ValueError("Encoder/tokenizer saved an unsafe checkpoint file")
                files[path.relative_to(staging).as_posix()] = {"bytes": path.stat().st_size,
                                                              "sha256": _sha256(path)}
        manifest = {"format": FORMAT, "complete": True,
                    "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
                    "model": model_spec,
                    "progress": progress, "settings": settings, "stream_state": stream_state,
                    "files": files}
        _atomic_json(staging / "manifest.json", manifest)
        os.replace(staging, destination)
        _atomic_json(root / "latest.json", {"checkpoint": name, "optimizer_steps": step,
                                            "manifest_sha256": _sha256(destination / "manifest.json")})
        _prune(root, destination, keep_last)
        return destination
    finally:
        # Saving itself must not consume the training random sequence.
        restore_rng_state(rng)
        if staging.exists():
            _safe_remove_child(staging, root)


def load_training_checkpoint(path, *, model=None, tokenizer=None, optimizer=None,
                             scaler=None, device="cpu", expected_settings=None,
                             allow_changes=(), restore_rng=False, inference_only=False):
    """Load weights and state, deferring RNG restoration by default.

    A caller that creates the optimizer afterward can pass the returned object
    to ``restore_training_state``. Stream replay must finish before restoring RNG.
    """
    from safetensors.torch import load_file
    if inference_only and (optimizer is not None or scaler is not None or restore_rng):
        raise ValueError("inference_only cannot restore optimizer, scaler or RNG")
    folder = resolve_checkpoint(path, allow_missing_training_state=inference_only)
    manifest = _manifest(folder, verify=False, allow_missing_training_state=inference_only)
    validate_resume_settings(manifest["settings"], expected_settings, allow_changes)
    if model is None:
        from .backbone import load_encoder
        from .model import SharedEncoderDetector
        encoder = load_encoder(folder / "encoder", local_files_only=True)
        config = manifest["model"]
        model = SharedEncoderDetector(encoder, hidden_size=config["hidden_size"],
                                      num_heads=config["num_heads"], dropout=config["dropout"])
    else:
        encoder_files = manifest["files"]
        if not any(key.startswith("encoder/") for key in encoder_files):
            raise ValueError("Checkpoint is missing encoder files")
        # save_pretrained supports sharded safetensors for larger encoders.
        from safetensors.torch import load_model
        weights = folder / "encoder" / "model.safetensors"
        if weights.exists():
            load_model(model.encoder, str(weights), strict=True)
        else:
            from .backbone import load_encoder
            restored_encoder = load_encoder(folder / "encoder", local_files_only=True)
            model.encoder.load_state_dict(restored_encoder.state_dict(), strict=True)
    model.heads.load_state_dict(load_file(str(folder / "heads.safetensors")), strict=True)
    calibrator_architecture = manifest["model"].get("calibrator_architecture")
    if calibrator_architecture is not None:
        from .calibrators import CALIBRATOR_ARCHITECTURE, Calibrators
        if calibrator_architecture != CALIBRATOR_ARCHITECTURE:
            raise ValueError(f"Desteklenmeyen calibrator mimarisi: {calibrator_architecture}")
        if getattr(model, "calibrators", None) is None:
            model.calibrators = Calibrators()
        model.calibrators.load_state_dict(load_file(str(folder / "calibrators.safetensors")), strict=True)
    elif getattr(model, "calibrators", None) is not None:
        raise ValueError("Checkpoint calibrator ağırlıklarını içermiyor.")
    model.to(device)
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(folder / "tokenizer", use_fast=True, local_files_only=True)
    state = {} if inference_only else torch.load(folder / "training_state.pt", map_location="cpu", weights_only=True)
    if not inference_only and (not isinstance(state, dict) or state.get("format") != FORMAT or "rng" not in state):
        raise ValueError("Checkpoint training state is incomplete")
    loaded = {"model": model, "tokenizer": tokenizer, "training_state": state,
              "progress": manifest["progress"], "settings": manifest["settings"],
              "stream_state": manifest.get("stream_state"), "path": folder}
    if optimizer is not None:
        restore_training_state(loaded, optimizer, scaler, restore_rng=restore_rng)
    elif restore_rng:
        restore_rng_state(state["rng"])
    return loaded


def restore_training_state(loaded, optimizer, scaler=None, *, restore_rng=True):
    """Restore optimizer/scaler and then RNG, without duplicating large tensors."""
    state = loaded["training_state"]
    if state.get("optimizer") is None:
        raise ValueError("Checkpoint has no optimizer state; use an explicit weights-only fork")
    payload = {**state["optimizer"],
               "param_groups": [dict(group) for group in state["optimizer"]["param_groups"]]}
    if len(payload["param_groups"]) != len(optimizer.param_groups):
        raise ValueError("Optimizer parameter groups differ from the checkpoint")
    for saved, current in zip(payload["param_groups"], optimizer.param_groups):
        for key in ("fused", "capturable", "foreach", "differentiable"):
            if key in current:
                saved[key] = current[key]
    optimizer.load_state_dict(payload)
    if scaler is not None:
        if state.get("scaler") is None:
            # BF16/FP32 -> FP16 begins a fresh dynamic loss scale while retaining
            # weights, optimizer moments and stream position.
            pass
        else:
            scaler.load_state_dict(state["scaler"])
    if restore_rng:
        restore_rng_state(state["rng"])
    return loaded
