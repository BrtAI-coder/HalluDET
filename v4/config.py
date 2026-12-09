"""Portable, explicit training settings; paths never refer to the parent project."""
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULTS = {
    "encoder": "jhu-clsp/mmBERT-small", "encoder_revision": "abc32620dd4f6ab06f5fbe905dc25f310618e09f",
    "output_dir": str(ROOT.parent / "halludet_v4_runs/default"), "cache_dir": str(ROOT.parent / "halludet_v4_cache/windows"),
    "hf_cache_dir": str(ROOT.parent / "halludet_v4_cache/huggingface"), "epochs": 3, "max_train_samples": None,
    "max_test_samples": 100, "max_length": 1024, "max_question_tokens": None, "stride": 96,
    "windows_per_forward": 4, "document_batch_size": 4, "gradient_accumulation": 4,
    "learning_rate": 2e-5, "head_learning_rate": 1e-4, "weight_decay": .01,
    "dropout": .15, "bootstrap_probability": .8, "token_loss_weight": 1., "answer_loss_weight": 1.,
    "seed": 2026, "test_fraction": .1, "shuffle_buffer": 256, "weight_warmup_samples": 256,
    "device": "auto", "precision": "auto", "cpu_threads": 4, "freeze_encoder": False,
    "token_cache": True, "fused_optimizer": True, "fast_path": True,
    "checkpoint_every_steps": 250, "checkpoint_test_samples": 100, "keep_checkpoints": 2, "log_every": 1, "threshold": .5,
}
PATHS = {"output_dir", "cache_dir", "hf_cache_dir"}


def load_config(path=None, overrides=None):
    settings = dict(DEFAULTS)
    if path:
        config_path = Path(path).expanduser().resolve()
        values = json.loads(config_path.read_text(encoding="utf-8-sig"))
        if not isinstance(values, dict) or set(values) - settings.keys():
            raise ValueError("Unknown configuration fields")
        for key in PATHS & values.keys():
            values[key] = str((config_path.parent / values[key]).expanduser().resolve())
        if values.get("encoder", "").startswith(("./", "../")):
            values["encoder"] = str((config_path.parent / values["encoder"]).resolve())
        settings.update(values)
    settings.update({key: value for key, value in (overrides or {}).items() if value is not None})
    if set(settings) - DEFAULTS.keys():
        raise ValueError("Unknown configuration override")
    for key in PATHS:
        settings[key] = str(Path(settings[key]).expanduser().resolve())
    for key in ("epochs", "max_test_samples", "max_length", "windows_per_forward", "document_batch_size",
                "gradient_accumulation", "cpu_threads", "shuffle_buffer", "weight_warmup_samples",
                "checkpoint_every_steps", "checkpoint_test_samples", "log_every"):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if type(settings["keep_checkpoints"]) is not int or settings["keep_checkpoints"] < 0:
        raise ValueError("keep_checkpoints must be nonnegative; 0 keeps all checkpoints")
    for key in ("max_train_samples", "max_question_tokens"):
        if settings[key] is not None and (type(settings[key]) is not int or settings[key] < 1):
            raise ValueError(f"{key} must be positive or null")
    if type(settings["seed"]) is not int or type(settings["stride"]) is not int or settings["stride"] < 0 or settings["max_length"] < 8:
        raise ValueError("Invalid seed/window settings")
    for key in ("learning_rate", "head_learning_rate", "weight_decay", "dropout", "bootstrap_probability",
                "token_loss_weight", "answer_loss_weight", "test_fraction", "threshold"):
        value = settings[key]
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"{key} must be finite")
    for key in ("learning_rate", "head_learning_rate", "token_loss_weight", "answer_loss_weight"):
        if settings[key] <= 0:
            raise ValueError(f"{key} must be positive")
    if (settings["weight_decay"] < 0 or not 0 <= settings["dropout"] < 1
            or not 0 < settings["bootstrap_probability"] <= 1 or not 0 < settings["test_fraction"] < 1
            or not 0 <= settings["threshold"] <= 1):
        raise ValueError("Invalid probability/weight setting")
    for key in ("freeze_encoder", "token_cache", "fused_optimizer", "fast_path"):
        if type(settings[key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    if settings["device"] not in ("auto", "cpu", "cuda") or settings["precision"] not in ("auto", "fp32", "bf16", "fp16"):
        raise ValueError("Invalid device/precision")
    if not isinstance(settings["encoder"], str) or not settings["encoder"]:
        raise ValueError("encoder is required")
    return settings
