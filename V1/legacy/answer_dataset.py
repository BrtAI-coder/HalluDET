"""Shared fixed-answer feature extraction and held-out evaluation support."""
import csv
import hashlib
import json
import math
import sqlite3
import time
from pathlib import Path

import torch

from dataset_features import text_signals
from detector_support import source_group_key

PROFILE = "fixed_answer_forward_v1"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def overlap_keys(row):
    result = []
    group = source_group_key(row)
    if group:
        result.append(digest(["source_group", group]))
    question = " ".join((row.get("question") or row.get("prompt") or "").casefold().split())
    if question:
        result.append(digest(["question", question]))
    return result


def positive_limit(value):
    if value is not None and (type(value) is not int or value < 1):
        raise ValueError("Örnek sınırı pozitif tamsayı olmalı; tüm veri için sınırı belirtmeyin.")
    return value


def select_training_rows(rows, app, limit=None):
    positive_limit(limit)
    # Unlabelled/invalid rows never consume the first-N labelled-example budget.
    labelled = [row for row in rows if app.parse_label(row.get(app.CSV_LABEL_COLUMN)) is not None]
    return labelled if limit is None else labelled[:limit]


@torch.inference_mode()
def score_fixed_answer(app, prompt_ids, answer_ids, *, chunk_tokens=256, max_full_tokens=1024):
    """Bound long-answer logit memory while preserving full causal context with KV cache."""
    if not prompt_ids or not answer_ids:
        raise ValueError("Prompt ve cevap boş olamaz.")
    full = prompt_ids + answer_ids
    if app.max_positions is not None and len(full) > app.max_positions:
        raise ValueError("Prompt ve cevap model bağlam sınırını aşıyor.")
    if len(full) <= max_full_tokens:
        return app.score_answer(prompt_ids, answer_ids, include_hidden_state=app.USE_HIDDEN_STATES)
    cache, prompt_sum, prompt_count = None, 0., 0
    collected = {key: [] for key in ("nll", "entropy", "probability", "top1", "margin", "gini")}
    hidden_sum = None
    for start in range(0, len(full), chunk_tokens):
        end = min(start + chunk_tokens, len(full))
        outputs = app.model(input_ids=torch.tensor([full[start:end]], dtype=torch.long, device=app.DEVICE),
                            past_key_values=cache, use_cache=True, output_hidden_states=app.USE_HIDDEN_STATES,
                            return_dict=True)
        cache = getattr(outputs, "past_key_values", None)
        if cache is None and end < len(full):
            raise ValueError("Uzun cevap sinyalleri için model KV cache sağlamalı.")
        if app.USE_HIDDEN_STATES:
            a = max(start, len(prompt_ids)) - start
            if a < end - start:
                states = outputs.hidden_states[-1][0, a:, :].float().sum(dim=0).cpu()
                hidden_sum = states if hidden_sum is None else hidden_sum + states
        usable = min(end, len(full) - 1) - start
        if usable <= 0:
            continue
        logits = outputs.logits[0, :usable, :].float()
        if not torch.isfinite(logits).all():
            raise ValueError("Model sonlu olmayan logitler üretti.")
        targets = torch.tensor(full[start + 1:start + usable + 1], dtype=torch.long, device=app.DEVICE)
        logs = torch.log_softmax(logits, dim=-1)
        selected = logs.gather(-1, targets[:, None]).squeeze(-1)
        first_answer = max(0, len(prompt_ids) - 1 - start)
        prompt_sum += (-selected[:first_answer]).sum().item()
        prompt_count += len(selected[:first_answer])
        logs, selected = logs[first_answer:], selected[first_answer:]
        if not len(selected):
            continue
        probabilities = logs.exp()
        top2 = probabilities.topk(2, dim=-1).values
        values = {"nll": -selected, "entropy": -(probabilities * logs).sum(dim=-1),
                  "probability": selected.exp(), "top1": top2[:, 0], "margin": top2[:, 0] - top2[:, 1],
                  "gini": 1 - probabilities.square().sum(dim=-1)}
        for key, value in values.items():
            collected[key].extend(value.cpu().tolist())
    nll, entropy, probability = (collected[key] for key in ("nll", "entropy", "probability"))
    assert len(nll) == len(answer_ids)
    critical = [nll[i] for i, token in enumerate(app.tokenizer.convert_ids_to_tokens(answer_ids))
                if token and (any(c.isdigit() for c in token) or token[0].isupper())]
    avg = app.mean(nll)
    signals = {"NLL_avg": avg, "NLL_max": max(nll), "NLL_min": min(nll),
               "avg_ent": app.mean(entropy), "max_ent": max(entropy),
               "NLL_std": torch.tensor(nll).std(unbiased=False).item(), "perplexity": math.exp(min(avg, 50)),
               "geo_mean_prob": math.exp(-avg), "min_token_prob": min(probability),
               "low_conf_token_ratio": app.mean([float(p < app.LOW_CONF_PROB) for p in probability]),
               "avg_top1_prob": app.mean(collected["top1"]), "avg_margin": app.mean(collected["margin"]),
               "avg_gini": app.mean(collected["gini"]), "first_token_entropy": entropy[0], "first_token_nll": nll[0],
               "surprise_excess": avg - app.mean(entropy), "critical_token_nll_avg": app.mean(critical) if critical else None,
               "critical_token_ratio": len(critical) / len(answer_ids),
               "prompt_nll_avg": prompt_sum / prompt_count if prompt_count else None, "token_count": len(answer_ids)}
    return {"signals": signals, "hidden_state_vector": (hidden_sum / len(answer_ids)).tolist() if hidden_sum is not None else None}


def extract_rows(rows, app, cache_dir):
    """Forward existing answers, never generate, and resume from an SQLite feature cache."""
    if not rows:
        raise ValueError("Sinyal çıkarılacak kayıt yok.")
    if app.loaded_model_name != app.USE_MODEL_NAME or app.model is None:
        app.load_test_model(app.USE_MODEL_NAME)
    elif app.USE_MODEL_REVISION and app.model_revision != app.USE_MODEL_REVISION:
        app.load_test_model(app.USE_MODEL_NAME)
    profile = {"extraction_profile": PROFILE, "model": app.loaded_model_name,
               "model_revision": app.model_revision, "hidden": app.USE_HIDDEN_STATES,
               "chat_template": app.USE_CHAT_TEMPLATE, "low_conf_prob": app.LOW_CONF_PROB,
               "hidden_pooling": app.HIDDEN_STATE_POOLING, "max_new_tokens": app.MAX_NEW_TOKENS}
    folder = Path(cache_dir)
    folder.mkdir(parents=True, exist_ok=True)
    cache = folder / "answer_signals.sqlite3"
    result, hits, start = [], 0, time.monotonic()
    with sqlite3.connect(cache) as connection:
        connection.execute("CREATE TABLE IF NOT EXISTS features (key TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        for index, row in enumerate(rows, 1):
            question = row.get(app.CSV_QUESTION_COLUMN) or row.get("prompt") or ""
            answer = row.get(app.CSV_ANSWER_COLUMN) or ""
            prompt = "\n\n".join(value for value in (row.get("context"), question) if value)
            if not prompt.strip() or not answer.strip():
                raise ValueError(f"Kayıt {index}: sinyal çıkarmak için soru ve mevcut cevap gerekli.")
            key = digest([profile, prompt, answer])
            cached = connection.execute("SELECT payload FROM features WHERE key=?", (key,)).fetchone()
            if cached:
                payload = json.loads(cached[0])
                hits += 1
            else:
                prompt_ids = app.tokenize_prompt(prompt)["input_ids"][0].tolist()
                answer_ids = app.tokenizer(answer, add_special_tokens=False)["input_ids"]
                try:
                    score = score_fixed_answer(app, prompt_ids, answer_ids)
                except (ValueError, RuntimeError) as exc:
                    raise ValueError(f"Kayıt {index} ({row.get('id', '')}): {exc}") from exc
                signals = dict(score["signals"])
                signals.update(text_signals(prompt, answer))
                signals["repetition_rate_bigram"] = app.repetition_rate(answer_ids, 2)
                signals["repetition_rate_trigram"] = app.repetition_rate(answer_ids, 3)
                payload = {**signals, "model": app.loaded_model_name, "model_revision": app.model_revision,
                           "vocab_size": app.model.config.vocab_size,
                           "hidden_state": json.dumps(score["hidden_state_vector"]) if score["hidden_state_vector"] is not None else "",
                           "signal_pipeline": json.dumps(profile, sort_keys=True)}
                connection.execute("INSERT OR REPLACE INTO features VALUES (?, ?)",
                                   (key, json.dumps(payload, allow_nan=False)))
            # Labels, reference answers and annotation spans never enter the model or cache key.
            result.append({**row, **payload})
            if index % 25 == 0 or index == len(rows):
                connection.commit()
                elapsed = time.monotonic() - start
                eta = elapsed / index * (len(rows) - index)
                print(f"[SİNYAL] {index}/{len(rows)} | önbellek={hits} | kalan ~{eta / 60:.1f} dk", flush=True)
    return result


def metrics(app, probabilities, labels, threshold):
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Karar eşiği 0–1 aralığında olmalı.")
    result = app.probability_metrics(probabilities, labels, threshold=threshold)
    c = result["confusion_matrix"]
    recalls = ([c["tp"] / (c["tp"] + c["fn"])] if c["tp"] + c["fn"] else [])
    if c["tn"] + c["fp"]:
        recalls.append(c["tn"] / (c["tn"] + c["fp"]))
    negative_f1 = 2 * c["tn"] / (2 * c["tn"] + c["fp"] + c["fn"]) if 2 * c["tn"] + c["fp"] + c["fn"] else 0.
    result.update(auc=app.roc_auc(probabilities, labels), balanced_accuracy=sum(recalls) / len(recalls),
                  macro_f1=(result["f1"] + negative_f1) / 2)
    result["overall_score"] = round(100 * result["macro_f1"], 2)
    return result


def evaluate(app, test_csv, *, scoring="both", limit=None, extract_signals=False,
             cache_dir="artifacts/signals", report_path="artifacts/evaluation.json", threshold=.5):
    from collections import Counter, defaultdict
    from detector_support import UNIFIED_FORMAT, atomic_write_json, read_training_csv
    positive_limit(limit)
    if scoring not in {"C", "F", "both"}:
        raise ValueError("Test yöntemi C, F veya both olmalı.")
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Karar eşiği 0–1 aralığında olmalı.")
    csv.field_size_limit(100_000_000)
    columns, rows = read_training_csv(test_csv, app.detect_delimiter(test_csv, use_config=False))
    if "__feature_space" in columns or any(name.startswith("hidden_state_proj:") for name in columns):
        raise ValueError("Dönüştürülmüş özellik raporu test girdisi değildir; ham sinyal CSV kullanın.")
    if any("__dataset_format" in row for row in rows):
        if any(row.get("__dataset_format") != UNIFIED_FORMAT for row in rows):
            raise ValueError("Test CSV şeması tutarsız.")
        rows = [row for row in rows if row.get("split") == "test"]
    elif any(str(row.get("split") or "").lower() not in ("", "test", "evaluation") for row in rows):
        raise ValueError("Test moduna yalnız test kayıtları verilmeli.")
    if not rows or any(app.parse_label(row.get(app.CSV_LABEL_COLUMN)) is None for row in rows):
        raise ValueError("Test verisi boş veya geçersiz/eksik cevap etiketi içeriyor.")
    total_available = len(rows)
    rows = rows if limit is None else rows[:limit]
    paths = {Path(test_csv).resolve(), Path(app.TRAIN_CSV_PATH).resolve(), Path(app.CALIBRATOR_SAVE_PATH).resolve()}
    if Path(report_path).resolve() in paths:
        raise ValueError("Test raporu veri veya model dosyasının üzerine yazılamaz.")
    calibrator = app.load_calibrator() if scoring in {"C", "both"} else None
    if calibrator:
        known = set(calibrator.get("training_overlap_keys", []))
        overlapping = sum(bool(known.intersection(overlap_keys(row))) for row in rows)
        if overlapping:
            raise ValueError(f"Veri sızıntısı: {overlapping} test kaydı eğitim sorusu/kaynağı ile örtüşüyor.")
    if extract_signals:
        rows = extract_rows(rows, app, cache_dir)
    if calibrator and calibrator.get("signal_source_model"):
        if any(row.get("model") != calibrator["signal_source_model"] for row in rows):
            raise ValueError("Test sinyallerinin hedef modeli eğitim modeliyle eşleşmiyor.")
        expected_revision = calibrator.get("signal_source_revision")
        if expected_revision and expected_revision != "unknown" and any(row.get("model_revision") != expected_revision for row in rows):
            raise ValueError("Test sinyallerinin checkpoint'i eğitim modeliyle eşleşmiyor.")
    columns = list(dict.fromkeys(key for row in rows for key in row))
    signal_columns = app.detect_numeric_feature_columns(columns, rows)
    labels = [app.parse_label(row[app.CSV_LABEL_COLUMN]) for row in rows]
    languages = defaultdict(list)
    for index, row in enumerate(rows):
        languages[row.get("language") or "unknown"].append(index)
    methods = {}
    for name in ("C", "F"):
        if scoring != "both" and scoring != name:
            continue
        predictions = []
        for index, row in enumerate(rows, 1):
            signals = app.signals_from_csv_row(row, signal_columns)
            vocab = app.parse_float(row.get(app.CSV_VOCAB_COLUMN)) or app.CSV_DEFAULT_VOCAB_SIZE
            hidden = app.parse_hidden_state(row.get(app.HIDDEN_STATE_COLUMN)) if app.USE_HIDDEN_STATES else None
            score = app.estimate_hallucination_percent(signals, int(vocab), calibrator=calibrator if name == "C" else None,
                hidden_state_vector=hidden, source_model=row.get("model"), source_revision=row.get("model_revision"))
            predictions.append(score["probability"])
        methods[name] = {"name": "calibrator" if name == "C" else "formula", **metrics(app, predictions, labels, threshold),
                         "per_language": {language: {"samples": len(indices), **metrics(app, [predictions[i] for i in indices],
                                               [labels[i] for i in indices], threshold)} for language, indices in sorted(languages.items())}}
    report = {"type": "answer_heldout_evaluation", "test_csv": str(Path(test_csv).resolve()),
              "samples": len(rows), "available_test_samples": total_available, "max_test_samples": limit,
              "label_distribution": dict(Counter(str(y) for y in labels)), "threshold": threshold,
              "overall_score_definition": "100 * macro F1 of supported and hallucinated classes",
              "majority_baseline_accuracy": max(labels.count(0), labels.count(1)) / len(labels),
              "signal_profile": PROFILE if extract_signals else "provided_csv_features",
              "calibrator": str(Path(app.CALIBRATOR_SAVE_PATH).resolve()) if calibrator else None,
              "training_overlap_checked": bool(calibrator and "training_overlap_keys" in calibrator),
              "methods": methods}
    atomic_write_json(report_path, report)
    print("\n========== TEST KÜMESİ SONUÇLARI ==========", flush=True)
    print(f"Örnek: {len(rows)}/{total_available}; eşik: {threshold}; genel skor: Macro-F1 × 100")
    for name, value in methods.items():
        auc = "n/a" if value["auc"] is None else f"{value['auc']:.4f}"
        print(f"{name} ({value['name']}): genel skor={value['overall_score']:.2f}/100 | "
              f"accuracy={value['accuracy']:.4f} | F1(halüsinasyon)={value['f1']:.4f} | "
              f"balanced_accuracy={value['balanced_accuracy']:.4f} | AUC={auc}")
    print(f"[TEST RAPORU] {report_path}")
    return report
