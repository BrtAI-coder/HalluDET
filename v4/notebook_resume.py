"""Recover a stopped notebook run's training configuration from its checkpoint."""
import copy
import json
from pathlib import Path

from .checkpoints import RUNTIME_SETTINGS, checkpoint_directory, resolve_checkpoint
from .config import DEFAULTS, load_config


def prepare_resume_settings(output_dir, base_settings=None, *, config_path=None, resume="auto"):
    """Merge saved training settings with the current execution settings.

    Only recognized, non-runtime configuration fields are restored. Paths,
    device/precision, evaluation, logging and retention remain under current
    notebook control. No model tensors or dataset records are loaded here.
    ``data_fingerprint`` is deliberately omitted: the trainer recomputes and
    validates it against the checkpoint when training actually starts.
    """
    if base_settings is not None and config_path is not None:
        raise ValueError("Supply base_settings or config_path, not both")
    current = load_config(config_path) if base_settings is None else load_config(overrides=dict(base_settings))
    output = Path(output_dir).expanduser().resolve()
    current["output_dir"] = str(output)
    result = {"settings": current, "progress": None, "checkpoint": None,
              "restored": False, "restored_fields": [], "already_complete": False}
    if resume != "auto":
        return result
    folder = checkpoint_directory(output)
    if not (folder / "latest.json").is_file():
        return result
    checkpoint = resolve_checkpoint(folder, verify=False)
    manifest = json.loads((checkpoint / "manifest.json").read_text(encoding="utf-8"))
    saved, progress = manifest.get("settings"), manifest.get("progress")
    if not isinstance(saved, dict) or not isinstance(progress, dict):
        raise ValueError("Checkpoint training settings/progress metadata is missing")
    merged = dict(current)
    restored_fields = sorted(key for key in saved if key in DEFAULTS and key not in RUNTIME_SETTINGS)
    for key in restored_fields:
        merged[key] = copy.deepcopy(saved[key])
    merged = load_config(overrides=merged)
    summary = {key: copy.deepcopy(progress.get(key, 0)) for key in
               ("epoch", "examples_in_epoch", "total_examples", "total_optimizer_steps", "skipped_optimizer_steps")}
    summary["status"] = progress.get("status", "unknown")
    summary["completed_epoch_count"] = len(progress.get("completed_epochs", []))
    result.update(settings=merged, progress=summary, checkpoint=str(checkpoint), restored=True,
                  restored_fields=restored_fields,
                  already_complete=summary["epoch"] >= merged["epochs"])
    return result
