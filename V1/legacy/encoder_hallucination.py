"""Train, evaluate and use a shared multilingual encoder with five prediction heads."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

from detector_support import atomic_write_json, split_validation
from encoder_detector import SharedEncoderDetector, collate_windows, encode_record, predict_record
from encoder_training import document_backward, documents_backward
from encoder_execution import execute_epochs

DEFAULTS = dict(mode="T", encoder="models/multilingual-mmbert-small", train_data="data/encoder/train.jsonl",
                test_data="data/encoder/test.jsonl", output_dir="artifacts/encoder-fast", epochs=3,
                learning_rate=2e-5, head_learning_rate=1e-4, weight_decay=.01, dropout=.15,
                max_length=1024, max_question_tokens=None, stride=96, windows_per_forward=4, gradient_accumulation=4,
                bootstrap_probability=.8, token_loss_weight=1., answer_loss_weight=1.,
                validation_fraction=0., seed=2026, threshold=.5, freeze_encoder=False,
                cpu_threads=4, device="auto", precision="auto", document_batch_size=4,
                fast_path=True, token_cache=True, cache_dir="artifacts/token_cache", prefetch=True,
                fused_optimizer=True)
PATH_FIELDS = {"encoder", "train_data", "test_data", "output_dir", "checkpoint", "report", "input_json", "output_json", "cache_dir"}


class JsonlDataset:
    """Store byte offsets and small metadata only; never retain all answer/token arrays."""
    def __init__(self, path, limit=None, expected_split=None):
        self.path = Path(path).resolve()
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError("Örnek sınırı pozitif tamsayı olmalı.")
        self.offsets, self.info = [], []
        self.positive_chars = self.negative_chars = 0.
        with self.path.open("rb") as handle:
            while limit is None or len(self.offsets) < limit:
                offset, line = handle.tell(), handle.readline()
                if not line:
                    break
                if not line.strip():
                    continue
                row = json.loads(line)
                if expected_split and row.get("split") != expected_split:
                    raise ValueError(f"{self.path}: beklenen bölüm {expected_split}, gelen {row.get('split')!r}.")
                if row.get("answer_label") not in (0, 1) or not row.get("question", "").strip() or not row.get("answer", "").strip():
                    raise ValueError(f"Geçersiz birleşik kayıt: {row.get('id')}")
                question_key = hashlib.sha256(" ".join(row["question"].casefold().split()).encode("utf-8")).hexdigest()
                self.offsets.append(offset)
                self.info.append(dict(group=row.get("group_id") or question_key, question_key=question_key,
                                      label=row["answer_label"], dataset=row.get("dataset", "unknown")))
                if "token_char_labels" in row and row["token_char_labels"] is not None:
                    for span in row["token_char_labels"]:
                        length = span["end"] - span["start"]
                        self.positive_chars += length * span["label"]
                        self.negative_chars += length * (1 - span["label"])
                else:
                    positives = sum(s["end"] - s["start"] for s in row.get("char_spans", []) if s.get("label", 1) == 1)
                    self.positive_chars += positives
                    if row.get("annotations_complete"):
                        self.negative_chars += max(0, len(row["answer"]) - positives)
        if not self.offsets:
            raise ValueError(f"Veri dosyası boş: {self.path}")

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, index):
        with self.path.open("rb") as handle:
            handle.seek(self.offsets[index])
            return json.loads(handle.readline())


def model_input(batch):
    return {key: value for key, value in batch.items() if key not in ("token_labels", "token_weights")}


def load_tokenizer(path, local_files_only=False):
    from transformers import AutoConfig, AutoTokenizer
    config = AutoConfig.from_pretrained(path, local_files_only=local_files_only)
    # Transformers 5 can misidentify old local WordPiece configs as Mistral.
    # BertPreTokenizer has no Mistral regex to repair; preserve its tokenizer.
    options = {"fix_mistral_regex": False} if config.model_type in {"bert", "distilbert"} else {}
    return AutoTokenizer.from_pretrained(path, use_fast=True, local_files_only=local_files_only, **options)


def validate_context_length(encoder, tokenizer, max_length):
    """Reject unsupported lengths before a position-embedding indexing failure."""
    limits = []
    for value in (getattr(encoder.config, "max_position_embeddings", None),
                  getattr(encoder.config, "n_positions", None), getattr(tokenizer, "model_max_length", None)):
        if isinstance(value, int) and not isinstance(value, bool) and 0 < value < 10**9:
            limits.append(value)
    if limits and max_length > min(limits):
        raise ValueError(f"İstenen {max_length} token, encoder/tokenizer sınırı {min(limits)} değerini aşıyor. "
                         "Uzun bağlamı destekleyen encoder kullanın veya max_length değerini azaltın.")


def checkpoint_question_budget(info):
    """Old checkpoints keep their original one-third source truncation policy."""
    settings = info["settings"]
    return settings.get("max_question_tokens", max(1, settings["max_length"] // 3))


def save_checkpoint(model, tokenizer, folder, settings, training_keys):
    from safetensors.torch import save_file
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    model.encoder.save_pretrained(folder / "encoder", safe_serialization=True)
    tokenizer.save_pretrained(folder / "tokenizer")
    save_file({key: tensor.detach().cpu().contiguous() for key, tensor in model.heads.state_dict().items()}, str(folder / "heads.safetensors"))
    checkpoint_settings = {**settings}
    checkpoint_settings.setdefault("max_question_tokens", None)
    atomic_write_json(folder / "detector.json", {"type": "shared_encoder_five_heads", "version": 2,
        "num_heads": 5, "hidden_size": model.hidden_size, "dropout": model.dropout_rate,
        "settings": checkpoint_settings, "training_keys": sorted(training_keys),
        "confidence_kind": "uncalibrated_entropy_and_head_agreement"})


def load_checkpoint(folder, device):
    from transformers import AutoModel, AutoTokenizer
    from safetensors.torch import load_file
    folder = Path(folder)
    info = json.loads((folder / "detector.json").read_text(encoding="utf-8"))
    if info.get("type") != "shared_encoder_five_heads" or info.get("num_heads") != 5:
        raise ValueError("Beklenen beş başlıklı encoder checkpoint'i değil.")
    encoder = AutoModel.from_pretrained(folder / "encoder", local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(folder / "tokenizer", use_fast=True, local_files_only=True)
    validate_context_length(encoder, tokenizer, info["settings"]["max_length"])
    model = SharedEncoderDetector(encoder, info["hidden_size"], dropout=info["dropout"])
    model.heads.load_state_dict(load_file(str(folder / "heads.safetensors")))
    return model.to(device).eval(), tokenizer, info


def train(settings):
    from transformers import AutoModel, AutoTokenizer
    dataset = JsonlDataset(settings["train_data"], settings.get("max_train_samples"), "train")
    indices, validation = list(range(len(dataset))), []
    if settings["validation_fraction"]:
        split = split_validation([r["label"] for r in dataset.info], [r["group"] for r in dataset.info], settings["validation_fraction"], settings["seed"])
        if split is None:
            raise ValueError("İki sınıfı koruyan bağımsız iç doğrulama oluşturulamadı; validation_fraction=0 kullanın veya N artırın.")
        indices, validation = split
    print(f"[VERİ] İlk {len(dataset)} birleşik örnek; eğitim={len(indices)}, iç doğrulama={len(validation)}", flush=True)
    tokenizer = load_tokenizer(settings["encoder"])
    encoder = AutoModel.from_pretrained(settings["encoder"])
    validate_context_length(encoder, tokenizer, settings["max_length"])
    model = SharedEncoderDetector(encoder, dropout=settings["dropout"]).to(settings["device"])
    if settings["freeze_encoder"]:
        model.encoder.requires_grad_(False)
    groups = [{"params": [p for p in model.encoder.parameters() if p.requires_grad], "lr": settings["learning_rate"]},
              {"params": model.heads.parameters(), "lr": settings["head_learning_rate"]}]
    optimizer = torch.optim.AdamW(groups, weight_decay=settings["weight_decay"],
                                 fused=bool(settings.get("fused_optimizer", True) and settings["device"] == "cuda"))
    label_counts = Counter(dataset.info[i]["label"] for i in indices)
    answer_pos_weight = min(20., max(.05, label_counts[0] / max(label_counts[1], 1)))
    # Counts from the selected training rows only; never estimate weights from test/validation.
    pos_chars = neg_chars = 0.
    for i in indices:
        row = dataset[i]
        if row.get("token_char_labels") is not None:
            for span in row["token_char_labels"]:
                length = span["end"] - span["start"]
                pos_chars += length * span["label"]
                neg_chars += length * (1 - span["label"])
        else:
            positives = sum(s["end"] - s["start"] for s in row.get("char_spans", []) if s.get("label", 1) == 1)
            pos_chars += positives
            if row.get("annotations_complete"):
                neg_chars += max(0, len(row["answer"]) - positives)
    token_pos_weight = min(20., max(.05, neg_chars / max(pos_chars, 1.)))
    output = Path(settings["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    training_state = execute_epochs(model, tokenizer, dataset, indices, settings, optimizer,
                                    token_pos_weight, answer_pos_weight)
    training_keys = {key for i in indices for key in ("group:" + str(dataset.info[i]["group"]), "question:" + dataset.info[i]["question_key"])}
    save_checkpoint(model, tokenizer, output / "model", settings, training_keys)
    report = {"training_samples": len(indices), "selected_first_n": len(dataset), "validation_samples": len(validation),
              "test_samples_used_for_training": 0, "source_counts": dict(Counter(dataset.info[i]["dataset"] for i in indices)),
              "answer_label_counts": dict(label_counts), "token_pos_weight": token_pos_weight,
              "answer_pos_weight": answer_pos_weight, "weight_basis": "selected training character labels, capped [0.05,20]",
              "encoder_trained": not settings["freeze_encoder"], "heads": 5, **training_state, "settings": settings}
    atomic_write_json(output / "training_report.json", report)
    if validation:
        report["validation"] = evaluate_dataset(model, tokenizer, dataset, settings, indices=validation)
        atomic_write_json(output / "training_report.json", report)
    print(f"[TAMAMLANDI] Encoder + beş başlık: {(output / 'model').resolve()}", flush=True)
    return report


class Metrics:
    """Bounded-memory probability metrics, with explicitly histogram-approximated AUC."""
    def __init__(self, threshold=.5, bins=4096):
        self.threshold, self.bins = threshold, bins
        self.confusion = np.zeros(4, dtype=np.int64)  # tn,fp,fn,tp
        self.hist_positive = np.zeros(bins, dtype=np.int64)
        self.hist_negative = np.zeros(bins, dtype=np.int64)
        self.count = 0
        self.brier = self.log_loss = self.confidence_sum = 0.
        self.confidence_bins = np.zeros((20, 3), dtype=np.float64)

    def update(self, probabilities, targets, confidence):
        p, y, c = (np.asarray(value, dtype=np.float64) for value in (probabilities, targets, confidence))
        if not len(p):
            return
        if p.shape != y.shape or p.shape != c.shape or any(not np.isfinite(v).all() for v in (p, y, c)):
            raise ValueError("Metrik girdileri sonlu ve aynı boyutta olmalı.")
        if any(((v < 0) | (v > 1)).any() for v in (p, y, c)):
            raise ValueError("Skorlar/etiketler 0–1 aralığında olmalı.")
        hard, predicted = y >= .5, p >= self.threshold
        self.confusion += np.bincount(2 * hard.astype(int) + predicted.astype(int), minlength=4)
        bucket = np.minimum((p * self.bins).astype(int), self.bins - 1)
        self.hist_positive += np.bincount(bucket[hard], minlength=self.bins)
        self.hist_negative += np.bincount(bucket[~hard], minlength=self.bins)
        self.count += len(p)
        self.brier += np.square(p - y).sum()
        clipped = p.clip(1e-7, 1 - 1e-7)
        self.log_loss += (-y * np.log(clipped) - (1 - y) * np.log1p(-clipped)).sum()
        self.confidence_sum += c.sum()
        cb = np.minimum((c * 20).astype(int), 19)
        for i in range(20):
            selected = cb == i
            self.confidence_bins[i] += [selected.sum(), c[selected].sum(), (hard[selected] == predicted[selected]).sum()]

    def result(self):
        if not self.count:
            return {"samples": 0}
        tn, fp, fn, tp = self.confusion.tolist()
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        negative_f1 = 2 * tn / max(2 * tn + fp + fn, 1)
        positive_count, negative_count = int(self.hist_positive.sum()), int(self.hist_negative.sum())
        auc = None
        if positive_count and negative_count:
            below = self.hist_negative.cumsum() - self.hist_negative
            auc = float(np.dot(self.hist_positive, below + .5 * self.hist_negative) / (positive_count * negative_count))
        recalls = ([recall] if tp + fn else []) + ([tn / (tn + fp)] if tn + fp else [])
        return {"samples": self.count, "accuracy": (tn + tp) / self.count, "precision": precision,
                "recall": recall, "f1": f1, "macro_f1": (f1 + negative_f1) / 2,
                "balanced_accuracy": sum(recalls) / len(recalls),
                "overall_score": round(50 * (f1 + negative_f1), 2), "auc": auc,
                "auc_histogram_bins": self.bins, "brier_against_soft_targets": float(self.brier / self.count),
                "log_loss_against_soft_targets": float(self.log_loss / self.count),
                "mean_confidence": float(self.confidence_sum / self.count),
                "confidence_correctness_gap": float(sum(abs(row[1] - row[2]) for row in self.confidence_bins) / self.count),
                "confusion_matrix": dict(tn=tn, fp=fp, fn=fn, tp=tp)}


def evaluate_dataset(model, tokenizer, dataset, settings, indices=None):
    indices = range(len(dataset)) if indices is None else indices
    token_metrics, answer_metrics = Metrics(settings["threshold"]), Metrics(settings["threshold"])
    sources = defaultdict(lambda: {"token": Metrics(settings["threshold"]), "answer": Metrics(settings["threshold"])})
    predicted_tokens = truncated_questions = overflow_documents = 0
    for position, i in enumerate(indices, 1):
        row = dataset[i]
        result = predict_record(model, tokenizer, row["question"], row["answer"], max_length=settings["max_length"],
            stride=settings["stride"], max_question_tokens=settings.get("max_question_tokens"),
            batch_size=settings["windows_per_forward"], device=settings["device"], threshold=settings["threshold"])
        predicted_tokens += len(result["token_scores"])
        truncated_questions += int(result["question_truncated"])
        overflow_documents += int(result["num_windows"] > 1)
        gold = {}
        for window in encode_record(tokenizer, row, settings["max_length"], settings["stride"],
                                    settings.get("max_question_tokens")):
            gold.update((key, label) for key, label in zip(window["token_keys"], window["token_labels"]) if key is not None and label != -100)
        probabilities, targets, confidence, ordinal = [], [], [], Counter()
        for token in result["token_scores"]:
            base = token["start"], token["end"], token["token_id"]
            key = (*base, ordinal[base])
            ordinal[base] += 1
            if key in gold:
                probabilities.append(token["hallucination_score"])
                targets.append(gold[key])
                confidence.append(token["confidence"])
        token_metrics.update(probabilities, targets, confidence)
        source = sources[row.get("dataset", "unknown")]
        source["token"].update(probabilities, targets, confidence)
        answer_args = [result["answer_hallucination_score"]], [row["answer_label"]], [result["answer_confidence"]]
        answer_metrics.update(*answer_args)
        source["answer"].update(*answer_args)
        if position % 10 == 0 or position == len(indices):
            print(f"[TEST] {position}/{len(indices)}", flush=True)
    return {"documents": len(indices), "token": token_metrics.result(), "answer": answer_metrics.result(),
            "predicted_tokens": predicted_tokens, "unlabelled_tokens": predicted_tokens - token_metrics.count,
            "question_truncated_documents": truncated_questions, "overflow_documents": overflow_documents,
            "per_dataset": {key: {name: value.result() for name, value in values.items()} for key, values in sources.items()},
            "confidence_kind": "uncalibrated_entropy_and_head_agreement", "threshold": settings["threshold"]}


def run_evaluation(settings):
    target = Path(settings.get("report") or Path(settings["output_dir"]) / "evaluation.json")
    forbidden = {Path(settings["test_data"]).resolve(), Path(settings["train_data"]).resolve()}
    if target.resolve() in forbidden or target.resolve().is_relative_to(Path(settings["checkpoint"]).resolve()):
        raise ValueError("Test raporu veri/model dosyasının üzerine yazılamaz.")
    model, tokenizer, info = load_checkpoint(settings["checkpoint"], settings["device"])
    dataset = JsonlDataset(settings["test_data"], settings.get("max_test_samples"), "test")
    keys = set(info["training_keys"])
    if any("group:" + str(row["group"]) in keys or "question:" + row["question_key"] in keys for row in dataset.info):
        raise ValueError("Eğitim ile test soru/kaynak grupları örtüşüyor; değerlendirme durduruldu.")
    # Tokenization is checkpoint-bound; evaluation must use its training windows.
    for key in ("max_length", "stride"):
        settings[key] = info["settings"][key]
    settings["max_question_tokens"] = checkpoint_question_budget(info)
    report = evaluate_dataset(model, tokenizer, dataset, settings)
    report.update(checkpoint=str(Path(settings["checkpoint"]).resolve()), training_overlap_checked=True,
                  test_data=str(dataset.path), max_test_samples=settings.get("max_test_samples"))
    atomic_write_json(target, report)
    for name in ("token", "answer"):
        print(f"{name}: genel skor={report[name].get('overall_score', 'n/a')}/100 | "
              f"accuracy={report[name].get('accuracy', 'n/a')} | AUC~={report[name].get('auc')}")
    print(f"[RAPOR] {target.resolve()}", flush=True)
    return report


def use(settings):
    model, tokenizer, info = load_checkpoint(settings["checkpoint"], settings["device"])
    if settings.get("input_json"):
        row = json.loads(Path(settings["input_json"]).read_text(encoding="utf-8-sig"))
        question, answer = row["question"], row["answer"]
    elif settings.get("question") is not None and settings.get("answer") is not None:
        question, answer = settings["question"], settings["answer"]
    else:
        question, answer = input("Soru: "), input("Cevap: ")
    result = predict_record(model, tokenizer, question, answer, max_length=info["settings"]["max_length"],
        stride=info["settings"]["stride"], max_question_tokens=checkpoint_question_budget(info),
        batch_size=settings["windows_per_forward"], device=settings["device"], threshold=settings["threshold"])
    if settings.get("output_json"):
        atomic_write_json(settings["output_json"], result)
    payload = json.dumps(result, ensure_ascii=False, indent=2)
    try:
        payload.encode(getattr(sys.stdout, "encoding", None) or "utf-8")
    except UnicodeEncodeError:
        # Gemma-style token strings contain characters such as U+2581 that a
        # redirected Windows cp1254 stream cannot represent. Keep valid JSON.
        payload = json.dumps(result, ensure_ascii=True, indent=2)
    print(payload)
    return result


def parse_settings(argv=None):
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config")
    preliminary, _ = pre.parse_known_args(argv)
    defaults = dict(DEFAULTS)
    if preliminary.config:
        path = Path(preliminary.config).resolve()
        loaded = json.loads(path.read_text(encoding="utf-8-sig"))
        allowed = set(defaults) | PATH_FIELDS | {"max_train_samples", "max_test_samples", "question", "answer"}
        if not isinstance(loaded, dict) or set(loaded) - allowed:
            raise ValueError("Bilinmeyen encoder ayarı.")
        for key in PATH_FIELDS & loaded.keys():
            if not isinstance(loaded[key], str) or not loaded[key].strip():
                raise ValueError(f"{key} boş olmayan bir dosya yolu olmalı.")
            loaded[key] = str((path.parent / loaded[key]).resolve())
        defaults.update(loaded)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--mode", choices=("T", "E", "U"))
    for key in PATH_FIELDS | {"question", "answer"}:
        parser.add_argument("--" + key.replace("_", "-"))
    for key in ("epochs", "max_train_samples", "max_test_samples", "max_length", "max_question_tokens", "stride", "windows_per_forward", "document_batch_size", "gradient_accumulation", "seed", "cpu_threads"):
        parser.add_argument("--" + key.replace("_", "-"), type=int)
    for key in ("learning_rate", "head_learning_rate", "weight_decay", "dropout", "bootstrap_probability", "token_loss_weight", "answer_loss_weight", "validation_fraction", "threshold"):
        parser.add_argument("--" + key.replace("_", "-"), type=float)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--precision", choices=("auto", "fp32", "bf16", "fp16"))
    parser.add_argument("--freeze-encoder", action=argparse.BooleanOptionalAction)
    for key in ("fast_path", "token_cache", "prefetch", "fused_optimizer"):
        parser.add_argument("--" + key.replace("_", "-"), action=argparse.BooleanOptionalAction)
    parser.set_defaults(**defaults)
    settings = vars(parser.parse_args(argv))
    settings.pop("config", None)
    if settings["mode"] not in {"T", "E", "U"} or settings["device"] not in {"auto", "cpu", "cuda"}:
        raise ValueError("Geçersiz encoder çalışma modu veya aygıt.")
    for key in ("freeze_encoder", "fast_path", "token_cache", "prefetch", "fused_optimizer"):
        if type(settings[key]) is not bool:
            raise ValueError(f"{key} boolean olmalı.")
    if settings["precision"] not in ("auto", "fp32", "bf16", "fp16"):
        raise ValueError("precision auto/fp32/bf16/fp16 olmalı.")
    for key in ("max_length", "stride", "seed"):
        if type(settings[key]) is not int:
            raise ValueError(f"{key} tamsayı olmalı.")
    for key in ("epochs", "max_train_samples", "max_test_samples", "max_question_tokens", "windows_per_forward", "document_batch_size", "gradient_accumulation", "cpu_threads"):
        if settings.get(key) is not None and (type(settings[key]) is not int or settings[key] < 1):
            raise ValueError(f"{key} pozitif tamsayı olmalı.")
    if settings["max_length"] < 8 or settings["stride"] < 0:
        raise ValueError("Geçersiz pencere boyutu veya stride.")
    for key in ("learning_rate", "head_learning_rate", "weight_decay", "dropout", "bootstrap_probability",
                "token_loss_weight", "answer_loss_weight", "validation_fraction", "threshold"):
        if type(settings[key]) not in (int, float) or not math.isfinite(settings[key]):
            raise ValueError(f"{key} sonlu sayı olmalı.")
    for key in ("learning_rate", "head_learning_rate", "token_loss_weight", "answer_loss_weight"):
        if not math.isfinite(settings[key]) or settings[key] <= 0:
            raise ValueError(f"{key} pozitif ve sonlu olmalı.")
    if not 0 < settings["bootstrap_probability"] <= 1 or not 0 <= settings["threshold"] <= 1 or not 0 <= settings["validation_fraction"] < 1 or not 0 <= settings["dropout"] < 1:
        raise ValueError("Geçersiz olasılık/eşik ayarı.")
    if not math.isfinite(settings["weight_decay"]) or settings["weight_decay"] < 0:
        raise ValueError("weight_decay sonlu ve negatif olmayan sayı olmalı.")
    if settings["device"] == "auto":
        settings["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    if settings["device"] == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA bulunamadı; --device cpu kullanın.")
    settings["checkpoint"] = settings.get("checkpoint") or str(Path(settings["output_dir"]) / "model")
    return settings


def main(argv=None):
    settings = parse_settings(argv)
    random.seed(settings["seed"])
    np.random.seed(settings["seed"])
    torch.manual_seed(settings["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(settings["seed"])
    torch.set_num_threads(settings["cpu_threads"])
    return {"T": train, "E": run_evaluation, "U": use}[settings["mode"]](settings)


if __name__ == "__main__":
    main()
