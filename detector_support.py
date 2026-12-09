"""Model indirmeden kullanılabilen veri, doğrulama ve dosya yardımcıları."""
import csv
import json
import math
import os
import random
import tempfile
import warnings
from collections import defaultdict
from pathlib import Path


# Generation settings describe how the answer was sampled, even when numeric.
GENERATION_FIELDS = ("top_k", "top_p", "temperature", "do_sample", "max_new_tokens",
                     "max_length", "num_beams", "num_return_sequences", "seed",
                     "repetition_penalty", "frequency_penalty", "presence_penalty",
                     "min_p", "typical_p", "generation_config", "signal_pipeline")


def read_training_csv(path, delimiter):
    with open(path, encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        names = [name.strip() for name in (reader.fieldnames or [])]
        if not names or any(not name for name in names):
            raise ValueError("CSV başlıkları boş olamaz.")
        if len(set(names)) != len(names):
            raise ValueError("CSV başlıklarında tekrar eden sütunlar var.")
        reader.fieldnames = names
        rows = []
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"CSV satır {reader.line_num}: sütun sayısı başlıkla uyuşmuyor.")
            rows.append(row)
    return names, rows


def atomic_write_json(path, value):
    """Başarısız yazma mevcut modeli bozmasın; JSON NaN/Infinity içermesin."""
    destination = Path(path).resolve()
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent,
                                         prefix=destination.name + ".", suffix=".tmp", delete=False) as handle:
            temporary = handle.name
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)


def split_validation(labels, group_keys, fraction, seed):
    """Tekil kayıtlarda stratification; tekrarlarda ayrık soru grupları kullanır."""
    if not 0 <= fraction < 1:
        raise ValueError("VALIDATION_FRACTION [0, 1) aralığında olmalı.")
    if not fraction:
        return None
    if len(labels) != len(group_keys) or set(labels) != {0, 1}:
        raise ValueError("Doğrulama verisi/etiketleri geçersiz.")
    groups = defaultdict(list)
    for index, key in enumerate(group_keys):
        groups[key].append(index)
    if min(labels.count(0), labels.count(1)) < 2 or len(groups) < 2:
        return None
    rng = random.Random(seed)
    if len(groups) == len(labels):
        validation = []
        for label in (0, 1):
            indices = [i for i, value in enumerate(labels) if value == label]
            rng.shuffle(indices)
            count = min(len(indices) - 1, max(1, round(len(indices) * fraction)))
            validation.extend(indices[:count])
    else:
        keys = list(groups)
        target = max(2, round(len(labels) * fraction))
        totals = [labels.count(0), labels.count(1)]
        group_counts = {key: [sum(labels[i] == label for i in groups[key]) for label in (0, 1)]
                        for key in keys}
        best = None
        for _ in range(256):
            rng.shuffle(keys)
            candidate, counts = [], [0, 0]
            for key in keys[:-1]:
                candidate.extend(groups[key])
                counts = [counts[c] + group_counts[key][c] for c in (0, 1)]
                if all(0 < counts[c] < totals[c] for c in (0, 1)):
                    error = sum(abs(counts[c] / totals[c] - fraction) for c in (0, 1))
                    if best is None or error < best[0]:
                        best = (error, list(candidate))
                if len(candidate) >= target and all(counts):
                    break
        if best is None:
            return None
        validation = best[1]
    held_out = set(validation)
    return [i for i in range(len(labels)) if i not in held_out], sorted(validation)


def probability_metrics(probabilities, labels, threshold=.5):
    if not labels or len(probabilities) != len(labels) or not set(labels) <= {0, 1}:
        raise ValueError("Metrikler için eşit uzunlukta, boş olmayan veri gerekli.")
    if any(not math.isfinite(p) or not 0 <= p <= 1 for p in probabilities):
        raise ValueError("Olasılıklar sonlu ve [0, 1] aralığında olmalı.")
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Karar eşiği 0–1 aralığında olmalı.")
    n = len(labels)
    tp = sum(p >= threshold and y == 1 for p, y in zip(probabilities, labels))
    tn = sum(p < threshold and y == 0 for p, y in zip(probabilities, labels))
    fp = sum(p >= threshold and y == 0 for p, y in zip(probabilities, labels))
    fn = n - tp - tn - fp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    clipped = [min(1 - 1e-15, max(1e-15, p)) for p in probabilities]
    return {
        "accuracy": (tp + tn) / n, "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "brier_score": sum((p-y)**2 for p, y in zip(probabilities, labels)) / n,
        "log_loss": -sum(y*math.log(p) + (1-y)*math.log1p(-p)
                         for p, y in zip(clipped, labels)) / n,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def validate_calibrator_numbers(calibrator):
    if not isinstance(calibrator, dict):
        raise ValueError("Calibrator JSON nesnesi olmalı.")
    names = calibrator.get("features")
    if (not isinstance(names, list) or not names
            or any(not isinstance(name, str) or not name.strip() for name in names)
            or len(set(names)) != len(names)):
        raise ValueError("Calibrator özellik isimleri boş olmayan benzersiz metinler olmalı.")
    def finite(value):
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    for field in ("weights", "mask_weights", "means", "stds"):
        values = calibrator.get(field)
        if not isinstance(values, list) or len(values) != len(names) or not all(map(finite, values)):
            raise ValueError(f"Calibrator '{field}' sonlu sayılar içermeli ve boyutu uyuşmalı.")
    if any(value <= 0 for value in calibrator["stds"]):
        raise ValueError("Calibrator std değerleri pozitif olmalı.")
    if not finite(calibrator.get("bias")):
        raise ValueError("Calibrator bias sonlu olmalı.")
    if not finite(calibrator.get("clip")) or calibrator["clip"] <= 0:
        raise ValueError("Calibrator clip pozitif ve sonlu olmalı.")
    for field in ("hidden_state_dim", "hidden_state_projection_dim"):
        value = calibrator.get(field, 0)
        if type(value) is not int or value < 0:
            raise ValueError(f"Calibrator '{field}' negatif olmayan tamsayı olmalı.")
    matrix = calibrator.get("hidden_state_projection", [])
    if not isinstance(matrix, list):
        raise ValueError("Hidden-state projeksiyonu liste olmalı.")
    for row in matrix:
        if not isinstance(row, list) or not all(map(finite, row)):
            raise ValueError("Hidden-state projeksiyonu sonlu sayılar içermeli.")


def assert_training_partition(rows):
    """Açık split bilgisi varsa yalnız eğitim bölümünü kabul et."""
    for index, row in enumerate(rows, 1):
        split = row.get("split")
        if split is not None and str(split).strip() and str(split).strip().lower() not in ("train", "training"):
            raise ValueError(f"Kayıt {index}: split={split!r} eğitim bölümü değil; test/validation verisini ayırın.")


def source_group_key(row):
    """Aynı kaynak/çeviri/çoklu cevabı kullanıcı tanımlı grupta tut."""
    group = row.get("group_id")
    if group is not None and str(group).strip():
        return "group:" + str(group).strip()
    source = row.get("source_id")
    if source is not None and str(source).strip():
        dataset = str(row.get("dataset") or row.get("source_ds") or "").strip()
        return "source:" + json.dumps([dataset, str(source).strip()], ensure_ascii=False)
    return None


UNIFIED_FORMAT = "hallucination-csv-v1"


def training_partition(rows):
    if any("__dataset_format" in row for row in rows):
        if any(row.get("__dataset_format") != UNIFIED_FORMAT for row in rows):
            raise ValueError("Inconsistent unified CSV version.")
        selected = [row for row in rows if row.get("split") == "train"]
        if not selected:
            raise ValueError("Unified CSV contains no train rows.")
        return selected
    assert_training_partition(rows)
    return rows

def pooled_hidden_space(identities, target_model, target_revision):
    """Choose at most one coordinate system for a merged corpus."""
    if len(identities) == 1:
        return next(iter(identities))
    candidates = [space for space in identities if space[0] == target_model
                  and (not target_revision or space[1] == target_revision)]
    chosen = candidates[0] if len(candidates) == 1 else None
    if identities:
        warnings.warn(f"Mixed hidden spaces in unified data. Using {chosen!r}. "
                      "Other spaces contribute scalar signals only.")
    return chosen
