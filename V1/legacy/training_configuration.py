"""Reproducible joint training configuration and paired model manifests."""
import hashlib
import json
from pathlib import Path

from detector_support import atomic_write_json

CHOICES = {"mode": {"T", "U", "E"}, "scoring": {"C", "F"}, "eval_scoring": {"C", "F", "both"}, "train_target": {"answer", "token", "both"},
           "token_feature_mode": {"signals", "hidden", "hybrid"}, "token_loss": {"bce", "bce_span"}}
PATH_FIELDS = {"train_csv", "test_csv", "token_train_data", "calibrator", "token_calibrator", "output_dir", "model_bundle",
               "signal_cache", "evaluation_report"}
STRING_FIELDS = PATH_FIELDS | {"model", "revision", "features"}
INTEGER_FIELDS = {"epochs", "token_epochs", "token_hidden_layer", "max_train_samples", "max_test_samples"}
NUMBER_FIELDS = {"token_span_weight", "token_entity_weight", "threshold"}
BOOL_FIELDS = {"no_hidden_states", "raw_prompt", "no_token_log", "extract_signals"}


def load_run_config(path):
    source = Path(path).resolve()
    with source.open(encoding="utf-8-sig") as handle:
        config = json.load(handle)
    if not isinstance(config, dict):
        raise ValueError("Eğitim ayar dosyası JSON nesnesi olmalı.")
    allowed = set(CHOICES) | STRING_FIELDS | INTEGER_FIELDS | NUMBER_FIELDS | BOOL_FIELDS
    if set(config) - allowed:
        raise ValueError(f"Bilinmeyen eğitim ayarları: {sorted(set(config) - allowed)}")
    for name, value in config.items():
        if name in CHOICES and (not isinstance(value, str) or value not in CHOICES[name]):
            raise ValueError(f"Geçersiz ayar: {name}")
        if name in STRING_FIELDS and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"Ayar metin olmalı: {name}")
        if name in INTEGER_FIELDS and type(value) is not int:
            raise ValueError(f"Ayar tamsayı olmalı: {name}")
        if name in {"max_train_samples", "max_test_samples"} and value < 1:
            raise ValueError(f"Örnek sınırı pozitif olmalı: {name}")
        if name in NUMBER_FIELDS and type(value) not in (int, float):
            raise ValueError(f"Ayar sayı olmalı: {name}")
        if name in BOOL_FIELDS and type(value) is not bool:
            raise ValueError(f"Ayar boolean olmalı: {name}")
        if name in PATH_FIELDS:
            config[name] = str((source.parent / value).resolve())
    return config


def file_digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_model_bundle(path, answer_path, token_path):
    destination = Path(path).resolve()
    paths = [Path(answer_path).resolve(), Path(token_path).resolve()]
    if destination in paths or paths[0] == paths[1]:
        raise ValueError("Model paketi ve model dosyaları farklı yollar olmalı.")
    entries = {}
    for name, source in zip(("answer", "token"), paths):
        try:
            stored = str(source.relative_to(destination.parent))
        except ValueError:
            stored = str(source)
        entries[name] = {"path": stored, "sha256": file_digest(source)}
    atomic_write_json(destination, {"type": "dual_hallucination_calibrators", "version": 1,
                                    "label_semantics": {"0": "supported", "1": "hallucination"},
                                    "models": entries})


def load_model_bundle(path):
    source = Path(path).resolve()
    with source.open(encoding="utf-8-sig") as handle:
        bundle = json.load(handle)
    if (not isinstance(bundle, dict) or bundle.get("type") != "dual_hallucination_calibrators"
            or bundle.get("version") != 1 or not isinstance(bundle.get("models"), dict)):
        raise ValueError("Geçersiz model paketi.")
    result = {}
    for name in ("answer", "token"):
        entry = bundle["models"].get(name)
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str) or not entry["path"]:
            raise ValueError(f"Model paketinde eksik yol: {name}")
        resolved = (source.parent / entry["path"]).resolve()
        if file_digest(resolved) != entry.get("sha256"):
            raise ValueError(f"Model paketi dosyası değişmiş/uyuşmuyor: {name}")
        result[name] = str(resolved)
    return result
